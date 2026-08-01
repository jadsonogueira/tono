"""Detecção de tom (tonalidade) por Krumhansl-Schmuckler acumulado.

Mantém um histograma das 12 pitch-classes ponderado por duração e
correlaciona com os perfis maior/menor nas 12 transposições.
"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .notes import NOTE_NAMES

# Perfis de Krumhansl-Kessler.
MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
)
MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
)


@dataclass
class KeyEstimate:
    tonic_pc: int
    tonic: str
    mode: str          # "maior" | "menor"
    confidence: float  # 0..1

    def to_dict(self) -> dict:
        return {
            "type": "key",
            "tonic": self.tonic,
            "tonic_pc": self.tonic_pc,
            "mode": self.mode,
            "confidence": round(self.confidence, 3),
        }


class KeyDetector:
    """Acumula peso por pitch-class e estima o tom sob demanda."""

    def __init__(self, decay: float = 0.0):
        # decay opcional (0 = memória total) para permitir modulação.
        self.hist = np.zeros(12, dtype=float)
        self.decay = decay
        self.total_weight = 0.0

    def add(self, pitch_class: int, weight: float = 1.0) -> None:
        if self.decay > 0:
            self.hist *= (1.0 - self.decay)
        self.hist[pitch_class % 12] += weight
        self.total_weight += weight

    def _correlate(self, profile: np.ndarray, shift: int) -> float:
        rotated = np.roll(profile, shift)
        h = self.hist
        if h.std() == 0 or rotated.std() == 0:
            return 0.0
        return float(np.corrcoef(h, rotated)[0, 1])

    def estimate(self, min_weight: float = 5.0) -> Optional[KeyEstimate]:
        """Retorna o tom mais provável, ou None se ainda há pouco material."""
        if self.total_weight < min_weight:
            return None

        best = None  # (corr, tonic_pc, mode)
        scores: List[float] = []
        for tonic in range(12):
            cmaj = self._correlate(MAJOR_PROFILE, tonic)
            cmin = self._correlate(MINOR_PROFILE, tonic)
            scores.append(cmaj)
            scores.append(cmin)
            for corr, mode in ((cmaj, "maior"), (cmin, "menor")):
                if best is None or corr > best[0]:
                    best = (corr, tonic, mode)

        if best is None:
            return None

        corr, tonic_pc, mode = best
        # Confiança: distância entre o melhor e o segundo melhor, normalizada.
        scores_sorted = sorted(scores, reverse=True)
        gap = scores_sorted[0] - scores_sorted[1] if len(scores_sorted) > 1 else 0.0
        confidence = float(max(0.0, min(1.0, 0.5 * corr + 5.0 * gap)))

        return KeyEstimate(
            tonic_pc=tonic_pc,
            tonic=NOTE_NAMES[tonic_pc],
            mode=mode,
            confidence=confidence,
        )
