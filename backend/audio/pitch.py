"""Detecção de pitch (f0 + confiança) para voz solo monofônica.

Dois backends:
- "yin"  (default): YIN/autocorrelação em numpy. ~1-3 ms por janela — rápido
  o bastante para o loop de tempo real (frames a cada ~128 ms).
- "pyin" (opcional, TONO_PITCH=pyin): librosa.pyin, mais preciso porém lento
  (~170 ms/janela + JIT), adequado só para análise offline.

O brief pede latência de 200 ms-1 s; por isso o YIN é o padrão.
"""

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

SR = 16000
FMIN = 65.0     # ~C2
FMAX = 1200.0   # ~D6
FRAME_LENGTH = 2048
HOP_LENGTH = 512
VOICED_THRESHOLD = 0.5

# YIN
YIN_W = 1200                    # janela de integração (amostras)
YIN_TAU_MIN = int(SR / FMAX)    # ~13
YIN_TAU_MAX = int(SR / FMIN)    # ~246
YIN_THRESHOLD = 0.15            # limiar de "sonoridade" do CMND
YIN_RMS_GATE = 0.004            # abaixo disso: silêncio


@dataclass
class PitchResult:
    hz: float
    voiced_prob: float


class _YinDetector:
    """YIN (de Cheveigné & Kawahara, 2002) vetorizado em numpy."""

    def detect(self, window: np.ndarray) -> Optional[PitchResult]:
        need = YIN_W + YIN_TAU_MAX
        if window is None or len(window) < need:
            return None
        x = window[-need:].astype(np.float64)
        frame = x[:YIN_W]

        # porta de silêncio
        rms = float(np.sqrt(np.mean(frame * frame)))
        if rms < YIN_RMS_GATE:
            return None

        # função diferença d(tau)
        taus = np.arange(YIN_TAU_MIN, YIN_TAU_MAX + 1)
        d = np.empty(len(taus))
        for i, tau in enumerate(taus):
            diff = frame - x[tau:tau + YIN_W]
            d[i] = np.dot(diff, diff)

        # CMND — diferença média cumulativa normalizada
        cumsum = np.cumsum(d)
        cmnd = np.ones_like(d)
        nonzero = cumsum > 0
        idx = np.arange(1, len(d) + 1)
        cmnd[nonzero] = d[nonzero] * idx[nonzero] / cumsum[nonzero]

        # primeiro mínimo abaixo do limiar; senão o mínimo global
        below = np.where(cmnd < YIN_THRESHOLD)[0]
        if len(below):
            i = below[0]
            # desce até o mínimo local do vale
            while i + 1 < len(cmnd) and cmnd[i + 1] < cmnd[i]:
                i += 1
        else:
            i = int(np.argmin(cmnd))

        # Correção de erro de oitava para baixo: o CMND costuma ter um
        # mínimo quase tão bom no dobro da frequência (metade do período),
        # e o YIN às vezes prende no período maior (oitava abaixo) por ele
        # cruzar o limiar primeiro. Prefere o candidato mais agudo quando os
        # dois mínimos são comparáveis — mesma ideia do pYIN (Mauch & Dixon,
        # 2014), que mantém vários candidatos de período em vez de um só.
        half_period = taus[i] / 2.0
        if half_period >= YIN_TAU_MIN:
            j = int(round(half_period)) - YIN_TAU_MIN
            if 0 <= j < len(cmnd) and cmnd[j] <= cmnd[i] * 1.1:
                i = j

        if cmnd[i] > 0.6:  # nenhum período confiável
            return None

        # interpolação parabólica p/ sub-amostra
        tau = taus[i]
        if 0 < i < len(cmnd) - 1:
            a, b, c = cmnd[i - 1], cmnd[i], cmnd[i + 1]
            denom = (a + c - 2 * b)
            if denom != 0:
                tau = tau + 0.5 * (a - c) / denom

        if tau <= 0:
            return None
        hz = SR / tau
        if hz < FMIN or hz > FMAX:
            return None
        voiced_prob = float(max(0.0, min(1.0, 1.0 - cmnd[i])))
        if voiced_prob < VOICED_THRESHOLD:
            return None
        return PitchResult(hz=hz, voiced_prob=voiced_prob)

    def warmup(self) -> None:
        self.detect(np.zeros(YIN_W + YIN_TAU_MAX, dtype=np.float32))


class _PyinDetector:
    """Backend librosa.pyin (preciso, porém lento). Uso offline/experimental."""

    def __init__(self):
        self._pyin = None

    def _ensure(self):
        if self._pyin is None:
            import librosa
            self._pyin = librosa.pyin

    def detect(self, window: np.ndarray) -> Optional[PitchResult]:
        if window is None or len(window) < FRAME_LENGTH:
            return None
        self._ensure()
        f0, _, voiced_prob = self._pyin(
            window.astype(np.float32), fmin=FMIN, fmax=FMAX, sr=SR,
            frame_length=FRAME_LENGTH, hop_length=HOP_LENGTH, center=True,
        )
        for i in range(len(f0) - 1, -1, -1):
            hz = f0[i]
            prob = float(voiced_prob[i]) if voiced_prob is not None else 0.0
            if hz is not None and not np.isnan(hz) and prob >= VOICED_THRESHOLD:
                return PitchResult(hz=float(hz), voiced_prob=prob)
        return None

    def warmup(self) -> None:
        self._ensure()
        self.detect(np.zeros(FRAME_LENGTH * 2, dtype=np.float32))


class PitchDetector:
    """Fachada que escolhe o backend via env TONO_PITCH (yin|pyin)."""

    def __init__(self):
        backend = os.environ.get("TONO_PITCH", "yin").lower()
        self._impl = _PyinDetector() if backend == "pyin" else _YinDetector()

    def detect(self, window: np.ndarray) -> Optional[PitchResult]:
        return self._impl.detect(window)

    def warmup(self) -> None:
        self._impl.warmup()
