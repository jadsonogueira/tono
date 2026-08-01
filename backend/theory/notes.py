"""Constantes de nomenclatura musical compartilhadas."""

# Nomes das 12 pitch-classes (usamos sustenidos por padrão).
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Nomes em português para exibição da nota cantada.
NOTE_NAMES_PT = ["Dó", "Dó#", "Ré", "Ré#", "Mi", "Fá", "Fá#", "Sol", "Sol#", "Lá", "Lá#", "Si"]


def hz_to_midi(hz: float) -> float:
    """Frequência (Hz) -> nota MIDI contínua."""
    import math
    return 69.0 + 12.0 * math.log2(hz / 440.0)


def midi_to_pitch_class(midi: float) -> int:
    """Nota MIDI -> pitch-class 0..11."""
    return int(round(midi)) % 12


def note_name(pc: int, pt: bool = False) -> str:
    names = NOTE_NAMES_PT if pt else NOTE_NAMES
    return names[pc % 12]
