"""Heurística rápida de acorde por compasso (nível de baixa latência).

Dadas as notas cantadas em um compasso e o campo harmônico do tom,
pontua cada acorde do campo e escolhe o mais provável.

Melhorias:
- Pontua sétimas como notas do acorde
- Aceita bônus de consistência de progressão (vindo do preditor)
- Suporta campo expandido com dominantes secundárias
- Threshold adaptativo baseado em densidade de notas
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from .harmonic_field import Chord


@dataclass
class BarNote:
    pitch_class: int
    duration: float      # duração relativa (s)
    strong_beat: bool    # caiu no tempo forte do compasso?


@dataclass
class ChordGuess:
    chord: Chord
    score: float
    provisional: bool

    def to_dict(self, bar: int) -> dict:
        return {
            "type": "chord",
            "bar": bar,
            "cifra": self.chord.symbol,
            "cifra7": self.chord.symbol7,
            "roman": self.chord.roman,
            "funcao": self.chord.function,
            "sensacao": self.chord.feel,
            "score": round(self.score, 3),
            "provisional": self.provisional,
        }


# Pesos por posição da nota no acorde:
# A tríade (fundamental, 3ª, 5ª) tem os pesos mais altos.
# A 7ª é um tom de acorde com peso intermediário.
# Extensões (9ª, 11ª, 13ª) têm peso menor mas positivo.
# Notas fora do acorde recebem penalidade leve.
# Índices nos tones: 0=fund, 1=3ª, 2=5ª, 3=7ª
_TONE_WEIGHTS = [3.0, 2.0, 1.5, 1.0]


def _tone_index(pc: int, tones: List[int]) -> int:
    """Retorna o índice em _TONE_WEIGHTS se pc for nota do acorde, ou -1."""
    for i, t in enumerate(tones):
        if pc % 12 == t % 12:
            return min(i, len(_TONE_WEIGHTS) - 1)
    return -1


def _signed_step(a: int, b: int) -> int:
    """Menor distância direcionada de a até b em semitons, no círculo de 12
    pitch-classes (intervalo em -6..5)."""
    return (b - a + 6) % 12 - 6


def _classify_nonchord(notes: Sequence["BarNote"], i: int) -> str:
    """Classifica a nota fora do acorde em `notes[i]` como nota de passagem
    ou bordadura, usando só os vizinhos dentro do mesmo compasso (única
    informação disponível em tempo real).

    - Passagem: aproximada e abandonada por grau conjunto na mesma direção.
    - Bordadura: aproximada e abandonada por grau conjunto, voltando perto
      da nota anterior (movimento de ida-e-volta).
    Sem os dois vizinhos (borda do compasso), não classifica.
    """
    if i <= 0 or i >= len(notes) - 1:
        return ""
    prev_pc = notes[i - 1].pitch_class
    pc = notes[i].pitch_class
    next_pc = notes[i + 1].pitch_class
    step_in = _signed_step(prev_pc, pc)
    step_out = _signed_step(pc, next_pc)
    if abs(step_in) not in (1, 2) or abs(step_out) not in (1, 2):
        return ""
    if (step_in > 0) == (step_out > 0):
        return "passing"
    if abs(_signed_step(prev_pc, next_pc)) <= 1:
        return "neighbor"
    return ""


def _extension_weight(pc: int, root_pc: int, quality: str) -> float:
    """Peso para extensões comuns (9ª, 11ª, 13ª) que não são tríade/7ª.

    Intervalos relativos à fundamental:
    2 semitons = 9ª, 5 = 11ª, 6 = #11, 8 = b13, 9 = 13ª.
    Intervalos que conflitam com a 3ª/quinta do acorde (3, 4, 7 semitons)
    são penalizados como notas fora do acorde.
    """
    interval = (pc - root_pc) % 12
    # extensões comuns que não conflitam com a tríade
    extensions = {
        2: 0.5,   # 9ª
        5: 0.3,   # 11ª (4ª justa)
        6: 0.3,   # #11 (trítono, comum em maj7#11)
        8: 0.3,   # b13
        9: 0.5,   # 13ª
    }
    return extensions.get(interval, 0.0)


def score_chord(chord: Chord, notes: Sequence[BarNote]) -> float:
    """Soma o peso das notas cantadas que pertencem ao acorde.

    Fundamental e terça valem mais; tempo forte e nota longa também.
    A 7ª é pontuada como tom de acorde (peso intermediário).
    Extensões (9ª, 11ª, 13ª) recebem peso menor mas positivo.
    Notas fora do acorde que se encaixam no padrão clássico de nota de
    passagem/bordadura (aproximada e abandonada por grau conjunto) quase não
    penalizam — são esperadas pela melodia, não pelo acorde (teoria de
    non-chord tones; ver Wikipedia "Nonchord tone" e a literatura de redução
    melódica estatística). O resto continua penalizado normalmente.
    """
    tones = chord.tones
    root_pc = chord.root_pc

    total = 0.0
    for i, n in enumerate(notes):
        # peso base: duração, dobrado no tempo forte
        w = n.duration * (2.0 if n.strong_beat else 1.0)
        pc = n.pitch_class % 12

        idx = _tone_index(pc, tones)
        if idx >= 0:
            total += w * _TONE_WEIGHTS[idx]
            continue

        ext_w = _extension_weight(pc, root_pc, chord.quality)
        if ext_w > 0:
            total += w * ext_w
            continue

        kind = _classify_nonchord(notes, i)
        if kind:
            # passagem/bordadura: desconto pequeno (maior se em tempo forte,
            # onde a nota é mais "exposta" e menos gratuita harmonicamente).
            total -= w * (0.15 if n.strong_beat else 0.05)
        else:
            # nota completamente fora do acorde, sem explicação melódica
            total -= w * 0.3
    return total


def _diag_weight(chord: Chord, prev_chord: Optional[Chord],
                 field: Sequence[Chord]) -> float:
    """Peso de auto-transição: repetir o mesmo acorde do compasso anterior."""
    if prev_chord is None:
        return 0.0
    if chord.root_pc == prev_chord.root_pc and chord.quality == prev_chord.quality:
        return 0.5
    return 0.0


def best_chord(
    field: List[Chord],
    notes: Sequence[BarNote],
    low_score_threshold: float = 1.0,
    progression_bonus: Optional[Dict[int, float]] = None,
    prev_chord: Optional[Chord] = None,
) -> Optional[ChordGuess]:
    """Escolhe o acorde de maior pontuação no compasso.

    Args:
        field: campo harmônico (diatônico ou expandido)
        notes: notas cantadas no compasso
        low_score_threshold: abaixo disso marca como provisório
        progression_bonus: bônus por grau (0..len(field)-1) vindo do preditor,
                           para favorecer acordes esperados na progressão
        prev_chord: acorde do compasso anterior, para bônus de repetição
    """
    if not notes:
        return None

    # Bônus de progressão: valores de 0..1 mapeados para escala de score
    prog = progression_bonus or {}

    scored = []
    for i, c in enumerate(field):
        s = score_chord(c, notes)
        # bônus do preditor (combina probabilidade de transição com fit melódico)
        if i in prog:
            s += prog[i] * 0.5
        # bônus de repetição do acorde anterior (mantém estabilidade)
        s += _diag_weight(c, prev_chord, field)
        # acordes não-diatônicos partem com leve desvantagem (penalidade pequena)
        if not c.diatonic:
            s *= 0.85
        scored.append((s, c))

    scored.sort(key=lambda x: x[0], reverse=True)
    best_score, best = scored[0]

    if best_score <= 0:
        return None

    # Threshold adaptativo: com poucas notas, aceitamos scores mais baixos
    total_dur = sum(n.duration for n in notes)
    adaptive_threshold = low_score_threshold * min(1.0, total_dur / 1.5)

    provisional = best_score < adaptive_threshold
    if len(scored) > 1:
        gap_ratio = (best_score - scored[1][0]) / max(best_score, 1e-6)
        if gap_ratio < 0.15:
            provisional = True

    return ChordGuess(chord=best, score=best_score, provisional=provisional)
