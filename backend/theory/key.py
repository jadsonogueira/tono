"""Detecção de tom (tonalidade) por Krumhansl-Schmuckler acumulado.

Mantém um histograma das 12 pitch-classes ponderado por duração e
correlaciona com os perfis maior/menor nas 12 transposições.
"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .notes import NOTE_NAMES

# Perfis de Krumhansl-Kessler (Krumhansl & Kessler, 1982; via Krumhansl,
# "Cognitive Foundations of Musical Pitch", 1990).
MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
)
MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
)

# Perfis revisados por Temperley (1999), "What's Key for Key? The
# Krumhansl-Schmuckler Key-Finding Algorithm Reconsidered", Music Perception
# 17(1) — conhecidos como perfis "Kostka-Payne", replicados em bibliotecas de
# MIR (ex. music21.analysis.discrete.TemperleyKostkaPayne). Dão a maior e a
# menor a mesma média (o perfil K-K original tem viés estrutural a favor do
# modo menor) e destacam mais a sensível. Usados como padrão aqui porque a
# literatura reporta melhor acurácia de key-finding em música tonal real.
TEMPERLEY_MAJOR_PROFILE = np.array(
    [5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0]
)
TEMPERLEY_MINOR_PROFILE = np.array(
    [5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 1.5, 4.0]
)

PROFILES = {
    "krumhansl": (MAJOR_PROFILE, MINOR_PROFILE),
    "temperley": (TEMPERLEY_MAJOR_PROFILE, TEMPERLEY_MINOR_PROFILE),
}
DEFAULT_PROFILE = "temperley"

# Temperatura do posterior softmax sobre as 24 correlações (12 tônicas x 2
# modos). Maior = distribuição mais "dura" (confiança sobe mais rápido com a
# diferença entre o 1º e o 2º colocado).
CONFIDENCE_TEMPERATURE = 8.0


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

    def __init__(self, decay: float = 0.0, profile: str = DEFAULT_PROFILE):
        # decay opcional (0 = memória total) para permitir modulação.
        self.hist = np.zeros(12, dtype=float)
        self.decay = decay
        self.total_weight = 0.0
        self.profile_name = profile if profile in PROFILES else DEFAULT_PROFILE
        self.major_profile, self.minor_profile = PROFILES[self.profile_name]

    def set_profile(self, name: str) -> None:
        if name in PROFILES:
            self.profile_name = name
            self.major_profile, self.minor_profile = PROFILES[name]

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
            cmaj = self._correlate(self.major_profile, tonic)
            cmin = self._correlate(self.minor_profile, tonic)
            scores.append(cmaj)
            scores.append(cmin)
            for corr, mode in ((cmaj, "maior"), (cmin, "menor")):
                if best is None or corr > best[0]:
                    best = (corr, tonic, mode)

        if best is None:
            return None

        _corr, tonic_pc, mode = best
        # Confiança: posterior softmax (temperatura fixa) sobre as 24
        # correlações — mais principiado que uma combinação linear ad hoc de
        # correlação + gap, e ainda barato de calcular.
        arr = np.array(scores, dtype=float)
        logits = CONFIDENCE_TEMPERATURE * arr
        logits -= logits.max()
        weights = np.exp(logits)
        posterior = weights / weights.sum()
        confidence = float(posterior.max())

        return KeyEstimate(
            tonic_pc=tonic_pc,
            tonic=NOTE_NAMES[tonic_pc],
            mode=mode,
            confidence=confidence,
        )
