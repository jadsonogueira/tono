"""tono — Canto → Cifra em tempo real.

FastAPI + WebSocket. Recebe frames PCM (Float32 16 kHz mono) do navegador,
detecta pitch/tom/campo/acorde e devolve JSON para a tela. DeepSeek refina
a cifra de forma assíncrona sem nunca travar a UI.
"""

import asyncio
import functools
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:  # noqa: BLE001
    pass

from .audio.buffer import RingBuffer
from .audio.pitch import PitchDetector, SR
from .audio.stabilize import Stabilizer
from .llm.deepseek_client import DeepSeekClient
from .theory import viterbi
from .theory.chord_heuristic import BarNote, best_chord, score_chord
from .theory.harmonic_field import Chord, build_expanded_field, build_field
from .theory.key import KeyDetector
from .theory.notes import note_name
from .theory.predictor import ChordPredictor, degree_of

PITCH_WINDOW = 3072      # amostras analisadas por passo (~192 ms)
BEATS_PER_BAR = 4
DEFAULT_BPM = 90
KEY_REEVAL_S = 1.0       # reavalia o tom a cada N segundos
# Nº de reavaliações consecutivas em que um tom candidato precisa vencer
# antes de o app efetivamente trocar de tom (campo + memória de progressão).
# Evita "piscar" de tom por ruído da correlação perto da 1ª detecção; a troca
# só é instantânea a primeiríssima vez (quando ainda não há tom nenhum).
KEY_SWITCH_CONFIRMATIONS = 2

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

app = FastAPI(title="tono")
deepseek = DeepSeekClient()

# Pool DEDICADO ao DeepSeek. Crítico: as chamadas ao LLM bloqueiam a thread por
# vários segundos. Se compartilhassem o pool padrão do asyncio (que é o mesmo
# usado por asyncio.to_thread na detecção de pitch), uma rajada de refinos
# deixaria o áudio na fila, o event loop pararia de responder ao ping do
# WebSocket e a conexão cairia com "keepalive ping timeout".
DS_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="deepseek")


@app.on_event("startup")
def _warmup():
    # aquece o detector de pitch (relevante p/ o backend pyin, que faz JIT)
    try:
        PitchDetector().warmup()
    except Exception:  # noqa: BLE001
        pass


@app.get("/health")
def health():
    return JSONResponse({"status": "ok", "deepseek": deepseek.enabled})


def asset_version() -> str:
    """Hash curto do conteúdo do frontend, recalculado a cada deploy."""
    h = hashlib.md5()
    for name in ("app.js", "worklet.js", "index.html"):
        p = FRONTEND_DIR / name
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()[:8]


@app.get("/", response_class=HTMLResponse)
def index():
    """Serve o index injetando ?v=<hash> nos assets.

    O Cloudflare à frente do app ignora Cache-Control e guarda .js por 4 h
    (max-age=14400), servindo JS velho contra backend novo — o que quebra a
    tela em silêncio. Versionar a URL força a borda a buscar o arquivo novo.
    """
    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    v = asset_version()
    html = html.replace('src="app.js"', f'src="app.js?v={v}"')
    html = html.replace("</head>", f'<script>window.__ASSET_V="{v}";</script></head>')
    return HTMLResponse(html, headers={"Cache-Control": "no-cache, must-revalidate"})


@app.middleware("http")
async def no_cache_frontend(request, call_next):
    """Impede o navegador de servir HTML/JS antigos após um novo deploy.

    Sem isso, um index.html em cache (sem os painéis novos) combinado com um
    app.js novo quebra a renderização em silêncio: getElementById devolve null.
    """
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.endswith((".html", ".js")):
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
    return response


class Session:
    """Estado por conexão: buffer, detectores e grade de compassos."""

    def __init__(self, ws: WebSocket, bpm: int = DEFAULT_BPM):
        self.ws = ws
        self.bpm = bpm
        self.buffer = RingBuffer(SR * 2)  # 2 s de áudio
        self.pitch = PitchDetector()
        self.stab = Stabilizer()
        self.key = KeyDetector()
        self.total_samples = 0

        self.field: List[Chord] = []
        self.field_expanded: List[Chord] = []  # diatônico + dominantes secundárias/emprestados
        self.field_key: Optional[str] = None
        self.last_key_eval = 0.0
        self.predictor = ChordPredictor()
        # Histerese de troca de tom: só troca depois de N reavaliações
        # seguidas concordando no mesmo tom (ver KEY_SWITCH_CONFIRMATIONS).
        self._key_candidate: Optional[str] = None
        self._key_candidate_streak: int = 0

        # Parâmetros ajustáveis ao vivo pela UI (ver apply_config).
        self.beats_per_bar = BEATS_PER_BAR
        self.top_k = 3
        # Segundos acumulados de canto antes do 1º palpite de tom. Era 5.0
        # (padrão do KeyDetector) e fazia o app levar 10-15 s para reagir,
        # porque só conta tempo com voz de fato detectada.
        self.key_min_weight = 2.5
        self.deepseek_on = deepseek.enabled   # toggle do usuário (só se houver chave)
        self.deepseek_model = "flash"         # "flash" | "pro"

        self.bar_notes: Dict[int, List[BarNote]] = {}
        self.finalized_bars: set[int] = set()
        self.last_sent_pc: Optional[int] = None
        self.prev_chord: Optional[Chord] = None  # acorde do compasso anterior

        # Suavização por Viterbi: janela deslizante de compassos diatônicos
        # ainda "em aberto" (aguardando confirmação por contexto futuro).
        self.viterbi_window = 4
        self._emission_history: Dict[int, List[float]] = {}
        self._sent_degree: Dict[int, int] = {}
        self._llm_refined_bars: set[int] = set()

        # Conexão encerrada: impede tarefas atrasadas de escreverem no socket.
        self.closed = False
        # Uma chamada de LLM por vez. O refino é uma segunda opinião — enfileirar
        # vários só acumula respostas velhas e congestiona.
        self._ds_inflight = 0

    def apply_config(self, cfg: dict) -> None:
        """Aplica configurações vindas da UI (mensagem WS de texto).

        Todos os campos são opcionais; valores fora de faixa são ignorados.
        """
        if "bpm" in cfg:
            try:
                self.bpm = max(40, min(220, int(cfg["bpm"])))
            except (ValueError, TypeError):
                pass
        if "beatsPerBar" in cfg:
            try:
                self.beats_per_bar = max(2, min(12, int(cfg["beatsPerBar"])))
            except (ValueError, TypeError):
                pass
        if "lambda" in cfg:
            try:
                self.predictor.lam = max(0.0, min(6.0, float(cfg["lambda"])))
            except (ValueError, TypeError):
                pass
        if "beta" in cfg:
            try:
                self.predictor.beta = max(0.0, min(4.0, float(cfg["beta"])))
            except (ValueError, TypeError):
                pass
        if "topK" in cfg:
            try:
                self.top_k = max(1, min(5, int(cfg["topK"])))
            except (ValueError, TypeError):
                pass
        if "keyMinWeight" in cfg:
            try:
                self.key_min_weight = max(0.5, min(10.0, float(cfg["keyMinWeight"])))
            except (ValueError, TypeError):
                pass
        if "keyDecay" in cfg:
            try:
                self.key.decay = max(0.0, min(0.1, float(cfg["keyDecay"])))
            except (ValueError, TypeError):
                pass
        if "keyProfile" in cfg and cfg["keyProfile"] in ("krumhansl", "temperley"):
            self.key.set_profile(cfg["keyProfile"])
        if "phraseLen" in cfg:
            try:
                self.predictor.phrase_len = max(0, min(16, int(cfg["phraseLen"])))
            except (ValueError, TypeError):
                pass
        if "viterbiWindow" in cfg:
            try:
                self.viterbi_window = max(2, min(8, int(cfg["viterbiWindow"])))
            except (ValueError, TypeError):
                pass
        if "deepseekOn" in cfg:
            # só liga de fato se o servidor tiver chave
            self.deepseek_on = bool(cfg["deepseekOn"]) and deepseek.enabled
        if "deepseekModel" in cfg and cfg["deepseekModel"] in ("flash", "pro"):
            self.deepseek_model = cfg["deepseekModel"]

    @property
    def bar_dur(self) -> float:
        return self.beats_per_bar * (60.0 / self.bpm)

    @property
    def beat_dur(self) -> float:
        return 60.0 / self.bpm

    @property
    def now(self) -> float:
        return self.total_samples / SR

    async def send(self, msg: dict) -> None:
        if self.closed:
            return
        try:
            await self.ws.send_text(json.dumps(msg, ensure_ascii=False))
        except RuntimeError:
            # socket já fechado (tarefa de refino que chegou atrasada)
            self.closed = True

    # -- pipeline -------------------------------------------------------------

    async def process_frame(self, samples: np.ndarray) -> None:
        self.buffer.push(samples)
        self.total_samples += len(samples)
        t = self.now

        window = self.buffer.latest(PITCH_WINDOW)
        result = await asyncio.to_thread(self.pitch.detect, window)

        hz = result.hz if result else None
        prob = result.voiced_prob if result else 0.0

        # nota ao vivo (só quando a pitch-class muda, p/ não spammar)
        if self.stab.current_pitch_class is not None or hz is not None:
            events = self.stab.update(hz, prob, t)
        else:
            events = self.stab.update(hz, prob, t)

        live_pc = self.stab.current_pitch_class
        if live_pc is not None and live_pc != self.last_sent_pc:
            self.last_sent_pc = live_pc
            await self.send({
                "type": "note",
                "pitch_class": live_pc,
                "name": note_name(live_pc, pt=True),
                "confidence": round(prob, 3),
            })

        for ev in events:
            self._register_note(ev)

        await self._maybe_update_key(t)
        await self._maybe_finalize_bars(t)

    def _register_note(self, ev) -> None:
        self.key.add(ev.pitch_class, weight=ev.duration)
        bar = int(ev.start / self.bar_dur)
        offset = ev.start - bar * self.bar_dur
        # Beat forte: primeiro tempo do compasso ou metade do compasso
        beat_idx = int(offset / self.beat_dur)
        strong = beat_idx == 0 or (
            self.beats_per_bar >= 4 and beat_idx == self.beats_per_bar // 2
        )
        self.bar_notes.setdefault(bar, []).append(
            BarNote(pitch_class=ev.pitch_class, duration=ev.duration, strong_beat=strong)
        )

    async def _maybe_update_key(self, t: float) -> None:
        if t - self.last_key_eval < KEY_REEVAL_S:
            return
        self.last_key_eval = t
        est = self.key.estimate(min_weight=self.key_min_weight)
        if est is None:
            return
        await self.send(est.to_dict())

        key_id = f"{est.tonic}-{est.mode}"
        if key_id == self.field_key:
            self._key_candidate = None
            self._key_candidate_streak = 0
            return

        # Histerese: exige confirmação em reavaliações seguidas antes de
        # trocar (menos a 1ª detecção, que deve reagir rápido). Sem isso, uma
        # correlação que oscila perto do 2º colocado troca o campo harmônico
        # e reseta a memória de progressão a cada segundo.
        if key_id == self._key_candidate:
            self._key_candidate_streak += 1
        else:
            self._key_candidate = key_id
            self._key_candidate_streak = 1

        first_detection = self.field_key is None
        if not first_detection and self._key_candidate_streak < KEY_SWITCH_CONFIRMATIONS:
            return

        self.field_key = key_id
        self._key_candidate = None
        self._key_candidate_streak = 0
        self.field = build_field(est.tonic_pc, est.mode)
        self.field_expanded = build_expanded_field(est.tonic_pc, est.mode)
        print(f"[tono] tom detectado: {est.tonic} {est.mode} "
              f"(confiança {est.confidence:.0%}) em t={t:.1f}s", flush=True)
        # graus romanos mudam de sentido ao modular: zera a memória de transição
        self.predictor.reset(est.mode)
        await self.send({
            "type": "field",
            "tonic": est.tonic,
            "mode": est.mode,
            "chords": [c.to_dict() for c in self.field],
        })

    async def _maybe_finalize_bars(self, t: float) -> None:
        # Sem campo ainda? Não marca nada como finalizado — assim que o tom
        # for detectado, os compassos já cantados são resolvidos retroativamente.
        if not self.field:
            return
        current_bar = int(t / self.bar_dur)
        pending = [b for b in sorted(self.bar_notes.keys())
                   if b < current_bar and b not in self.finalized_bars]
        # Quando o tom demora a ser detectado, vários compassos fecham de uma
        # vez. Só o ÚLTIMO merece ir ao LLM — mandar a rajada inteira congestiona
        # e devolve respostas já obsoletas.
        for bar in pending:
            self.finalized_bars.add(bar)
            await self._finalize_bar(bar, live=(bar == pending[-1]))

    async def _finalize_bar(self, bar: int, live: bool = True) -> None:
        if not self.field:
            return
        notes = self.bar_notes.get(bar, [])
        # Usa campo expandido e bônus de progressão para melhor precisão
        chord_field = self.field_expanded if self.field_expanded else self.field
        bonus = self.predictor.progression_bonus(self.field, target_bar=bar)
        guess = best_chord(
            chord_field, notes,
            prev_chord=self.prev_chord,
            progression_bonus=bonus,
        )
        if guess is None:
            return
        await self.send(guess.to_dict(bar))

        # Aprende a transição (usa o grau no campo diatônico, não expandido).
        # Acordes não-diatônicos (dominante secundária, empréstimo modal) não
        # têm grau no campo de 7 — não são aprendidos como Markov diatônico.
        diatonic_deg = degree_of(self.field, guess.chord)
        if diatonic_deg is not None:
            self.predictor.observe(diatonic_deg)
        self.prev_chord = guess.chord
        await self._predict_next(bar, live=live)

        # refino assíncrono (não bloqueia)
        if live and self._ds_ready():
            asyncio.create_task(self._refine_bar(bar, notes, guess))

        # Suavização por Viterbi: só para compassos com decisão diatônica
        # (dominantes secundárias/empréstimos ficam fora do HMM de 7 estados).
        if diatonic_deg is not None:
            self._emission_history[bar] = [score_chord(c, notes) for c in self.field]
            self._sent_degree[bar] = diatonic_deg
            await self._maybe_smooth_window()

    async def _maybe_smooth_window(self) -> None:
        """Roda Viterbi sobre a janela de compassos diatônicos pendentes e,
        se o resultado discordar do compasso mais antigo da janela, envia uma
        correção — mesma mecânica de "provisório -> corrigido" já usada pelo
        refino do DeepSeek, só que local e sem custo de rede.

        Simplificação deliberada: a correção só atualiza o que é exibido; não
        reescreve a contagem de Markov do preditor (que reflete a cadeia
        gulosa original). Corrigir isso exigiria "desaprender" e reaprender
        transições — deixado para uma iteração futura.
        """
        bars = sorted(self._emission_history.keys())
        if len(bars) < self.viterbi_window:
            return
        window = bars[-self.viterbi_window:]
        oldest_bar = window[0]

        if oldest_bar not in self._llm_refined_bars:
            emissions = [self._emission_history[b] for b in window]
            trans = self.predictor.transition_matrix()
            path = viterbi.decode(emissions, trans)
            corrected_degree = path[0]
            if corrected_degree != self._sent_degree.get(oldest_bar):
                c = self.field[corrected_degree]
                self._sent_degree[oldest_bar] = corrected_degree
                await self.send({
                    "type": "chord",
                    "bar": oldest_bar,
                    "cifra": c.symbol,
                    "cifra7": c.symbol7,
                    "roman": c.roman,
                    "funcao": c.function,
                    "sensacao": c.feel,
                    "provisional": False,
                    "justificativa": "suavizado por contexto (Viterbi)",
                })

        del self._emission_history[oldest_bar]

    def _ds_ready(self) -> bool:
        """DeepSeek ligado, conexão viva e sem chamada em voo."""
        return self.deepseek_on and not self.closed and self._ds_inflight == 0

    async def _ds_call(self, fn, payload: dict):
        """Roda uma chamada do DeepSeek no pool isolado, contando o in-flight.

        Nunca usa asyncio.to_thread: o pool padrão é o mesmo da detecção de
        pitch, e bloqueá-lo derruba o áudio (e o WebSocket junto).
        """
        heavy = self.deepseek_model == "pro"
        loop = asyncio.get_running_loop()
        self._ds_inflight += 1
        try:
            return await loop.run_in_executor(
                DS_EXECUTOR, functools.partial(fn, payload, heavy)
            )
        finally:
            self._ds_inflight -= 1

    async def _predict_next(self, finalized_bar: int, live: bool = True) -> None:
        """Prevê o acorde do compasso seguinte ao que acabou de fechar."""
        target = finalized_bar + 1
        # notas já cantadas no compasso-alvo (parciais) afinam a previsão
        partial = self.bar_notes.get(target, [])
        # última nota do compasso que acabou de fechar: pista de tendência
        # tonal (sensível/4ª) para quando ainda não há notas do compasso-alvo
        prev_bar_notes = self.bar_notes.get(finalized_bar)
        last_pc = prev_bar_notes[-1].pitch_class if prev_bar_notes else None
        tonic_pc = self.field[0].root_pc if self.field else None
        preds = self.predictor.predict(self.field, partial_notes=partial, top_k=self.top_k,
                                        target_bar=target, last_pc=last_pc, tonic_pc=tonic_pc)
        if not preds:
            return
        await self.send({
            "type": "predict",
            "bar": target,
            "top": [p.to_dict() for p in preds],
        })
        print(f"[tono] compasso {target}: previsto {preds[0].chord.symbol} "
              f"({preds[0].prob:.0%})", flush=True)
        if live and self._ds_ready():
            asyncio.create_task(self._refine_prediction(target, preds))

    async def _refine_bar(self, bar: int, notes: List[BarNote], guess) -> None:
        payload = {
            "tom": self.field_key,
            "campo": [c.symbol7 for c in self.field],
            "compassos": [{
                "indice": bar,
                "notas": [
                    {"pc": n.pitch_class, "dur": round(n.duration, 3), "forte": n.strong_beat}
                    for n in notes
                ],
                "provisorio": guess.chord.symbol,
            }],
        }
        result = await self._ds_call(deepseek.refine, payload)
        if not result:
            return
        for item in result:
            if item.get("indice") != bar:
                continue
            self._llm_refined_bars.add(bar)
            await self.send({
                "type": "chord",
                "bar": bar,
                "cifra": item.get("cifra", guess.chord.symbol),
                "roman": guess.chord.roman,
                "provisional": False,
                "justificativa": item.get("justificativa"),
            })

    async def _refine_prediction(self, target_bar: int, preds) -> None:
        """DeepSeek reavalia a previsão local, admitindo dominantes
        secundárias/empréstimo modal e olhando 1 compasso à frente."""
        history = self._recent_roman(6)
        if not history:
            return
        payload = {
            "tom": self.field_key,
            "campo": [c.symbol7 for c in self.field],
            "progressao": history,
            "palpite_local": [p.chord.symbol for p in preds],
        }
        result = await self._ds_call(deepseek.predict_next, payload)
        if not result:
            return
        # O LLM devolve cifra/roman, mas não a função harmônica: completa a
        # partir do campo para a tela ficar consistente com a previsão local.
        by_roman = {c.roman: c for c in self.field}
        items = result.get("proximos", [])
        for it in items:
            c = by_roman.get(it.get("roman"))
            if c:
                it.setdefault("funcao", c.function)
                it.setdefault("sensacao", c.feel)
        await self.send({
            "type": "predict",
            "bar": target_bar,
            "top": items,
            "source": "deepseek",
            "justificativa": result.get("justificativa"),
        })

    def _recent_roman(self, n: int) -> List[str]:
        """Últimos n compassos já finalizados como algarismos romanos."""
        bars = sorted(b for b in self.finalized_bars)
        out: List[str] = []
        for b in bars[-n:]:
            notes = self.bar_notes.get(b, [])
            g = best_chord(self.field, notes) if self.field else None
            if g:
                out.append(g.chord.roman)
        return out


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    session = Session(ws)
    await session.send({
        "type": "status",
        "message": "conectado",
        "deepseek": deepseek.enabled,
    })
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                samples = np.frombuffer(msg["bytes"], dtype=np.float32)
                if samples.size:
                    await session.process_frame(samples)
            elif msg.get("text") is not None:
                try:
                    cfg = json.loads(msg["text"])
                    if cfg.get("type") == "config":
                        session.apply_config(cfg)
                except (json.JSONDecodeError, ValueError, TypeError):
                    pass
    except WebSocketDisconnect:
        pass
    finally:
        # refinos ainda em voo não devem tentar escrever no socket morto
        session.closed = True


# Frontend estático (index.html na raiz). Montado por último p/ não capturar /ws.
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "3055"))
    uvicorn.run(app, host="0.0.0.0", port=port)
