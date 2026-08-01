"""Previsão do próximo acorde a partir de função harmônica + memória da música.

O campo harmônico diz *quais* acordes existem no tom; ele não diz qual vem a
seguir. Quem prevê o próximo acorde é a **função harmônica** (tendências de
resolução: V→I, IV→V, ii→V…) combinada com o que *esta* música já fez.

Três sinais são combinados:

1. Prior de transição (tabela determinística por modo) — o "instinto tonal".
2. Markov online — conta as transições de grau observadas nesta sessão e deixa
   o loop real da música (ex.: I–V–vi–IV) dominar o prior depois de 1–2 voltas.
3. Encaixe melódico — se já ouvimos as primeiras notas do compasso-alvo,
   reordena os candidatos por quão bem a melodia emergente cabe em cada acorde.

Tudo é determinístico e roda local (baixa latência); o DeepSeek só refina.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from .chord_heuristic import BarNote, score_chord
from .harmonic_field import Chord

# Priors de transição entre graus (linha = grau atual, coluna = próximo grau).
# Ordem dos graus: 0..6.
#   maior: I  ii  iii IV  V   vi  vii°
#   menor: i  ii° III iv  V   VI  vii° (harmônica)
# Pesos calibrados com estatísticas reais de música popular e clássica.
# A diagonal (repetir o acorde) recebe peso moderado.
# V→I é a transição mais forte; I→IV e I→V também muito comuns.
MAJOR_TRANSITIONS = [
    #  I    ii   iii  IV   V    vi   vii°
    [1.5, 1.5, 1.0, 3.5, 3.0, 2.0, 0.3],  # I  -> IV/V/vi
    [0.5, 1.0, 0.3, 1.5, 4.0, 0.5, 1.0],  # ii -> V (dominante preparada)
    [0.5, 0.5, 1.0, 2.5, 1.0, 3.0, 0.3],  # iii -> vi / IV
    [3.0, 2.0, 0.5, 1.5, 3.5, 1.5, 0.5],  # IV -> V / I
    [4.5, 0.5, 0.3, 1.0, 1.5, 2.5, 0.3],  # V  -> I (vi = deceptiva)
    [1.0, 3.0, 1.0, 3.0, 2.0, 1.5, 0.3],  # vi -> ii / IV / V
    [4.0, 0.2, 0.3, 0.5, 0.5, 0.5, 0.5],  # vii°-> I
]

# Menor harmônica: o V é dominante e resolve fortemente em i.
# Transições são diferentes das da menor natural.
HARMONIC_MINOR_TRANSITIONS = [
    #  i    ii°  III  iv   V    VI   vii°
    [1.5, 1.0, 1.5, 2.5, 3.0, 2.0, 1.0],  # i   -> iv/V/VI
    [0.8, 1.0, 0.5, 1.0, 4.0, 1.0, 1.5],  # ii° -> V
    [1.5, 0.5, 1.5, 1.0, 1.0, 3.5, 2.0],  # III -> VI / VII
    [3.0, 1.0, 0.5, 1.5, 3.5, 1.0, 0.8],  # iv  -> V / i
    [4.0, 0.3, 0.5, 0.8, 1.5, 1.5, 1.0],  # V   -> i (muito forte)
    [1.5, 2.0, 1.5, 2.5, 2.0, 1.5, 1.5],  # VI  -> ii°/iv/V
    [3.5, 0.3, 1.5, 0.5, 0.5, 0.5, 1.0],  # vii°-> i
]

# Quanto peso a memória da música ganha por transição observada, relativo ao
# prior. LAMBDA=2 => depois de ~2 ocorrências o loop real domina o instinto.
DEFAULT_LAMBDA = 2.0
# Força do reordenamento melódico (0 = ignora melodia; maior = confia mais nela).
DEFAULT_BETA = 1.5
# Peso de bigramas (0 = só Markov 1ª ordem; maior = considera pares).
DEFAULT_GAMMA = 0.5
# Comprimento de frase padrão em compassos (pop/rock tende a frases de 4 ou 8
# compassos). Usado só para reforçar a cadência V/vii°->I no início de uma
# frase nova — uma aproximação simples, não detecção real de frase.
DEFAULT_PHRASE_LEN = 4
# Multiplicador aplicado à tônica quando o compasso-alvo inicia uma frase
# nova e o acorde anterior tem função Dominante — cadências (V->I, vii°->I)
# são muito mais previsíveis em fronteiras de frase do que no meio dela.
DEFAULT_CADENCE_BOOST = 1.6
# Graus com função "Dominante" nas tabelas acima (V e vii°/VII) — mesmos
# índices em maior e em menor harmônica.
_DOMINANT_DEGREES = {4, 6}
# Força do viés de resolução melódica (0 = desliga).
DEFAULT_DELTA = 0.4
# Tendências clássicas de resolução por grau da escala (intervalo em
# semitons acima da tônica -> intervalo do alvo de resolução), uma por modo.
# A sensível (7ª maior) puxa para a tônica; a 4ª tende a "cair" na 3ª do
# modo. É o mesmo princípio cognitivo por trás do modelo de
# implicação-realização de Narmour (pequenos intervalos implicam
# continuação previsível) aplicado ao caso mais estudado da teoria tonal:
# tons de tendência (sensível e 4ª/subdominante).
_RESOLUTION_TARGETS = {
    "maior": {11: 0, 5: 4},
    "menor": {11: 0, 5: 3},
}


@dataclass
class Prediction:
    chord: Chord
    degree: int
    prob: float          # 0..1, normalizada entre os candidatos
    source: str          # "local" | "deepseek"

    def to_dict(self) -> dict:
        return {
            "cifra": self.chord.symbol,
            "cifra7": self.chord.symbol7,
            "roman": self.chord.roman,
            "funcao": self.chord.function,
            "sensacao": self.chord.feel,
            "prob": round(self.prob, 3),
            "source": self.source,
        }


def degree_of(field: Sequence[Chord], chord: Chord) -> Optional[int]:
    """Índice do grau de `chord` dentro do campo (por identidade e depois valor).

    Retorna None se `chord` não é nenhum dos acordes do campo diatônico (ex.:
    dominante secundária ou acorde emprestado) — importante para quem chama
    não aprender/mapear esse acorde como se fosse um grau diatônico qualquer.
    """
    for i, c in enumerate(field):
        if c is chord:
            return i
    for i, c in enumerate(field):
        if c.root_pc == chord.root_pc and c.quality == chord.quality:
            return i
    return None


class ChordPredictor:
    """Prevê o próximo acorde do campo. Reinicie (`reset`) ao mudar de tom."""

    def __init__(self, mode: str = "maior",
                 lam: float = DEFAULT_LAMBDA, beta: float = DEFAULT_BETA,
                 gamma: float = DEFAULT_GAMMA, phrase_len: int = DEFAULT_PHRASE_LEN,
                 cadence_boost: float = DEFAULT_CADENCE_BOOST,
                 delta: float = DEFAULT_DELTA):
        self.mode = mode
        self.lam = lam       # velocidade de aprendizado do loop
        self.beta = beta     # influência da melodia emergente
        self.gamma = gamma   # peso dos bigramas (2ª ordem)
        self.phrase_len = phrase_len
        self.cadence_boost = cadence_boost
        self.delta = delta   # força do viés de resolução melódica (sensível/4ª)
        # counts[from][to] — transições de grau vistas nesta música.
        self.counts = [[0.0] * 7 for _ in range(7)]
        # bigramas: counts of (prev_prev, prev) -> next
        self.bigrams: Dict[int, Dict[int, List[float]]] = {}
        self.last_degree: Optional[int] = None
        self.prev_degree: Optional[int] = None  # para bigramas

    def reset(self, mode: str) -> None:
        self.mode = mode
        self.counts = [[0.0] * 7 for _ in range(7)]
        self.bigrams = {}
        self.last_degree = None
        self.prev_degree = None

    def observe(self, degree: int) -> None:
        """Registra o grau do acorde que acabou de ser confirmado."""
        if self.last_degree is not None:
            self.counts[self.last_degree][degree] += 1.0
            # bigrama: (prev, last) -> degree
            if self.prev_degree is not None:
                key = (self.prev_degree, self.last_degree)
                if key not in self.bigrams:
                    self.bigrams[key] = [0.0] * 7
                if degree < len(self.bigrams[key]):
                    self.bigrams[key][degree] += 1.0
        self.prev_degree = self.last_degree
        self.last_degree = degree

    def _prior_row(self, degree: int) -> List[float]:
        table = HARMONIC_MINOR_TRANSITIONS if self.mode == "menor" else MAJOR_TRANSITIONS
        return list(table[degree])

    def transition_matrix(self) -> List[List[float]]:
        """Matriz 7x7 completa (prior + memória aprendida), para decodificação
        Viterbi sobre uma janela de compassos (ver `theory/viterbi.py`)."""
        table = HARMONIC_MINOR_TRANSITIONS if self.mode == "menor" else MAJOR_TRANSITIONS
        return [
            [table[i][j] + self.lam * self.counts[i][j] for j in range(7)]
            for i in range(7)
        ]

    def _boost_cadence(self, base: List[float], target_bar: Optional[int]) -> List[float]:
        """Reforça a resolução para a tônica (grau 0) quando o compasso-alvo
        inicia uma frase nova e vem de um acorde de função Dominante.

        Cadências (V->I, vii°->I) são muito mais previsíveis em fronteiras de
        frase do que no meio dela — é a lógica de "preparação de cadência"
        já citada no prompt do DeepSeek, aqui aplicada também na camada local.
        """
        if (target_bar is not None and self.phrase_len > 0
                and target_bar % self.phrase_len == 0
                and self.last_degree in _DOMINANT_DEGREES):
            base = list(base)
            base[0] *= self.cadence_boost
        return base

    def progression_bonus(
        self, field: Sequence[Chord], target_bar: Optional[int] = None,
    ) -> Dict[int, float]:
        """Bônus de consistência harmônica por grau (0..N-1) para a heurística.

        Retorna um dict degree -> peso (0..1), para ser usado como bônus no
        best_chord. Quanto mais provável a transição, maior o bônus.
        `target_bar`, se informado, ativa o reforço de cadência de frase.
        """
        if self.last_degree is None or len(field) < 7:
            return {}

        prior = self._prior_row(self.last_degree)
        learned = self.counts[self.last_degree]
        # Só considera os 7 diatônicos para o bônus
        base = [prior[d] + self.lam * learned[d] for d in range(7)]
        base = self._boost_cadence(base, target_bar)

        mx = max(base) if base else 1.0
        if mx <= 0:
            return {}

        return {d: min(1.0, base[d] / mx) for d in range(7) if base[d] > 0}

    def _resolution_target_pc(self, tonic_pc: Optional[int], last_pc: Optional[int]) -> Optional[int]:
        """Pitch-class que a última nota cantada "puxa" por tendência tonal
        (sensível->tônica, 4ª->3ª), ou None se `last_pc` não é um tom de
        tendência ou os dados não estão disponíveis."""
        if tonic_pc is None or last_pc is None:
            return None
        interval = (last_pc - tonic_pc) % 12
        table = _RESOLUTION_TARGETS["menor" if self.mode == "menor" else "maior"]
        target_interval = table.get(interval)
        if target_interval is None:
            return None
        return (tonic_pc + target_interval) % 12

    def predict(
        self,
        field: Sequence[Chord],
        partial_notes: Optional[Sequence[BarNote]] = None,
        top_k: int = 3,
        target_bar: Optional[int] = None,
        last_pc: Optional[int] = None,
        tonic_pc: Optional[int] = None,
    ) -> List[Prediction]:
        """Retorna os `top_k` próximos acordes mais prováveis, ordenados.

        Sem acorde anterior observado, não há transição para prever: devolve [].
        `partial_notes` são as notas já cantadas no compasso-alvo (opcional).
        `target_bar`, se informado, ativa o reforço de cadência de frase.
        `last_pc`/`tonic_pc`, se informados, ativam o viés de resolução
        melódica (sensível->tônica, 4ª->3ª) sobre os acordes que contêm o
        tom de resolução esperado — útil quando ainda não há notas do
        compasso-alvo (`partial_notes` vazio), pois usa a última nota já
        cantada como pista da expectativa melódica.
        """
        if self.last_degree is None or len(field) < 7:
            return []

        prior = self._prior_row(self.last_degree)
        learned = self.counts[self.last_degree]
        base = [prior[d] + self.lam * learned[d] for d in range(7)]
        base = self._boost_cadence(base, target_bar)

        # Bigramas (2ª ordem): pondera com transições do par anterior
        if self.gamma > 0 and self.prev_degree is not None:
            bg_key = (self.prev_degree, self.last_degree)
            if bg_key in self.bigrams:
                bg = self.bigrams[bg_key]
                bg_mx = max(bg) if bg else 1.0
                if bg_mx > 0:
                    for d in range(7):
                        base[d] += self.gamma * self.lam * bg[d] / bg_mx

        # Reordenamento pela melodia emergente do compasso-alvo.
        if partial_notes:
            mel = [max(0.0, score_chord(field[d], partial_notes)) for d in range(7)]
            mx = max(mel)
            if mx > 0:
                base = [base[d] * (1.0 + self.beta * mel[d] / mx) for d in range(7)]

        # Viés de resolução melódica: reforça acordes que contêm o tom para
        # onde a última nota cantada tende a resolver.
        if self.delta > 0:
            target_pc = self._resolution_target_pc(tonic_pc, last_pc)
            if target_pc is not None:
                for d in range(7):
                    if any(t % 12 == target_pc for t in field[d].tones):
                        base[d] *= (1.0 + self.delta)

        total = sum(base) or 1.0
        preds = [
            Prediction(chord=field[d], degree=d, prob=base[d] / total, source="local")
            for d in range(7)
        ]
        preds.sort(key=lambda p: p.prob, reverse=True)
        return preds[:top_k]
