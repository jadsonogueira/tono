"""Estabilização de pitch: Hz -> nota MIDI limpa e eventos de nota.

É o passo que impede a cifra de "piscar": mediana móvel sobre o MIDI,
arredondamento tardio ao semitom e descarte de notas muito curtas.
"""

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple

import numpy as np

from ..theory.notes import hz_to_midi, midi_to_pitch_class

MEDIAN_WINDOW = 7      # frames para a mediana (mata vibrato/transição)
MIN_NOTE_DUR = 0.08    # s; ignora ornamentos mais curtos que isso


@dataclass
class NoteEvent:
    pitch_class: int
    midi: int
    start: float       # s desde o início do stream
    duration: float    # s
    confidence: float


class Stabilizer:
    """Recebe (hz, prob, t) por frame e emite NoteEvents finalizados."""

    def __init__(self):
        self._midi_hist: Deque[float] = deque(maxlen=MEDIAN_WINDOW)
        self._cur_pc: Optional[int] = None
        self._cur_start: float = 0.0
        self._cur_midi: int = 0
        self._conf_acc: float = 0.0
        self._conf_n: int = 0
        self._last_t: float = 0.0

    @property
    def current_pitch_class(self) -> Optional[int]:
        return self._cur_pc

    def update(self, hz: Optional[float], prob: float, t: float) -> List[NoteEvent]:
        """Processa um frame. Retorna 0+ notas finalizadas."""
        events: List[NoteEvent] = []
        self._last_t = t

        if hz is None:
            # silêncio: fecha a nota atual, se houver
            ev = self._finalize(t)
            if ev:
                events.append(ev)
            self._midi_hist.clear()
            return events

        self._midi_hist.append(hz_to_midi(hz))
        median_midi = float(np.median(self._midi_hist))
        pc = midi_to_pitch_class(median_midi)
        midi_round = int(round(median_midi))

        if self._cur_pc is None:
            self._start(pc, midi_round, t, prob)
        elif pc != self._cur_pc:
            ev = self._finalize(t)
            if ev:
                events.append(ev)
            self._start(pc, midi_round, t, prob)
        else:
            self._conf_acc += prob
            self._conf_n += 1
            self._cur_midi = midi_round

        return events

    def flush(self) -> List[NoteEvent]:
        ev = self._finalize(self._last_t)
        return [ev] if ev else []

    # -- internos -------------------------------------------------------------

    def _start(self, pc: int, midi: int, t: float, prob: float) -> None:
        self._cur_pc = pc
        self._cur_midi = midi
        self._cur_start = t
        self._conf_acc = prob
        self._conf_n = 1

    def _finalize(self, t: float) -> Optional[NoteEvent]:
        if self._cur_pc is None:
            return None
        dur = t - self._cur_start
        pc = self._cur_pc
        midi = self._cur_midi
        conf = self._conf_acc / max(1, self._conf_n)
        self._cur_pc = None
        if dur < MIN_NOTE_DUR:
            return None
        return NoteEvent(
            pitch_class=pc, midi=midi, start=self._cur_start,
            duration=dur, confidence=conf,
        )
