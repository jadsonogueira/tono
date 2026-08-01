"""Integração da Session: finalizar compassos deve emitir mensagens 'predict'.

Exercita o caminho real observe -> _predict_next -> send, sem áudio nem rede
(o estágio pitch->notas é pré-existente e ortogonal a esta feature).
"""

import asyncio
import json

from backend.main import Session
from backend.theory.chord_heuristic import BarNote
from backend.theory.harmonic_field import build_field, build_expanded_field


class FakeWS:
    def __init__(self):
        self.sent = []

    async def send_text(self, text):
        self.sent.append(json.loads(text))


# Notas (pitch-classes) que caracterizam cada acorde de Dó maior.
CHORD_NOTES = {
    "C":  [0, 4, 7],    # I
    "G":  [7, 11, 2],   # V
    "Am": [9, 0, 4],    # vi
    "F":  [5, 9, 0],    # IV
}


def notes_for(sym):
    return [BarNote(pitch_class=pc, duration=0.6, strong_beat=(i == 0))
            for i, pc in enumerate(CHORD_NOTES[sym])]


async def run():
    ws = FakeWS()
    s = Session(ws)
    # Fixa o tom (pulando o estágio de áudio/detecção): Dó maior.
    s.field = build_field(0, "maior")
    s.field_expanded = build_expanded_field(0, "maior")
    s.field_key = "C-maior"
    s.predictor.reset("maior")

    loop = ["C", "G", "Am", "F"] * 3   # 12 compassos do loop pop clássico
    for bar, sym in enumerate(loop):
        s.bar_notes[bar] = notes_for(sym)
    # Também deixa notas parciais do compasso seguinte ao último, p/ afinar previsão.
    s.bar_notes[len(loop)] = notes_for("C")

    for bar in range(len(loop)):
        s.finalized_bars.add(bar)
        await s._finalize_bar(bar)

    predicts = [m for m in ws.sent if m["type"] == "predict"]
    chords = [m for m in ws.sent if m["type"] == "chord"]

    assert chords, "deveria emitir cifras dos compassos"
    assert predicts, "deveria emitir previsões do próximo acorde"

    # Estrutura da mensagem predict.
    p = predicts[-1]
    assert "bar" in p and "top" in p and p["top"], f"predict malformado: {p}"
    top = p["top"][0]
    for k in ("cifra", "roman", "prob", "source"):
        assert k in top, f"faltou {k} em {top}"
    assert 0.0 <= top["prob"] <= 1.0

    # Depois de aprender o loop C-G-Am-F, ao fechar um F (IV) a previsão do
    # próximo deve ser C (volta do loop). Pega o último predict cujo alvo
    # segue um compasso F.
    f_bars = [b for b, sym in enumerate(loop) if sym == "F"]
    # previsão emitida ao finalizar um F prevê o compasso f_bar+1
    last_pred_after_F = None
    for m in predicts:
        if m["bar"] - 1 in f_bars:
            last_pred_after_F = m
    assert last_pred_after_F, "esperava previsão após um compasso F"
    pred_top = last_pred_after_F["top"][0]["cifra"]
    print(f"  previsões emitidas: {len(predicts)}")
    print(f"  após F (loop aprendido), topo previsto = {pred_top}")
    assert pred_top == "C", f"esperava C após F no loop, veio {pred_top}"

    # Probabilidades ordenadas decrescentes.
    probs = [t["prob"] for t in p["top"]]
    assert probs == sorted(probs, reverse=True), f"top não ordenado: {probs}"

    print(f"  mensagens totais: {len(ws.sent)} (chord={len(chords)}, predict={len(predicts)})")
    print("PASS integração Session -> predict")


if __name__ == "__main__":
    asyncio.run(run())
