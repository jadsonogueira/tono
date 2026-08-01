"""Testes da heurística de acorde: pontuação de tons e de notas de passagem/
bordadura (rodam sem dependências externas)."""

from backend.theory.chord_heuristic import BarNote, score_chord
from backend.theory.harmonic_field import build_field


def _field():
    return {c.symbol: c for c in build_field(0, "maior")}


def test_passing_tone_barely_penalizes():
    # Em Dó maior sobre o acorde C (C-E-G): D é nota de passagem entre C e E
    # (grau conjunto, mesma direção) — não deveria penalizar quase nada.
    c = _field()["C"]
    notes = [
        BarNote(pitch_class=0, duration=0.5, strong_beat=True),   # C (tom do acorde)
        BarNote(pitch_class=2, duration=0.2, strong_beat=False),  # D (passagem)
        BarNote(pitch_class=4, duration=0.5, strong_beat=False),  # E (tom do acorde)
    ]
    score_with_passing = score_chord(c, notes)

    # Mesmo D, mas sem contexto de passagem (troca a nota seguinte por um
    # salto, então D deixa de se qualificar como passagem/bordadura).
    notes_leap = [
        BarNote(pitch_class=0, duration=0.5, strong_beat=True),
        BarNote(pitch_class=2, duration=0.2, strong_beat=False),  # D (agora "solto")
        BarNote(pitch_class=9, duration=0.5, strong_beat=False),  # A, salto — não é tom do acorde
    ]
    score_without_context = score_chord(c, notes_leap)

    assert score_with_passing > score_without_context, (
        f"passagem classificada deveria penalizar menos: "
        f"{score_with_passing} vs {score_without_context}"
    )


def test_neighbor_tone_barely_penalizes():
    # F# (bordadura cromática) entre G e G, em torno do acorde G (G-B-D).
    g = _field()["G"]
    notes = [
        BarNote(pitch_class=7, duration=0.4, strong_beat=True),   # G (tom do acorde)
        BarNote(pitch_class=6, duration=0.15, strong_beat=False),  # F# (bordadura)
        BarNote(pitch_class=7, duration=0.4, strong_beat=False),  # G (tom do acorde)
    ]
    score = score_chord(g, notes)
    # Só os tons do acorde (sem a bordadura) para referência de quanto a
    # bordadura "custou".
    notes_no_neighbor = [
        BarNote(pitch_class=7, duration=0.4, strong_beat=True),
        BarNote(pitch_class=7, duration=0.4, strong_beat=False),
    ]
    score_clean = score_chord(g, notes_no_neighbor)
    cost = score_clean - score
    # custo pequeno (bordadura fraca, peso 0.05 * duração) — bem menor que a
    # penalidade cheia de nota fora do acorde sem contexto (0.3 * duração).
    assert 0 < cost < 0.15 * 0.4, f"custo da bordadura maior do que esperado: {cost}"


def test_unrelated_note_full_penalty():
    # Nota fora do acorde, sem relação de grau conjunto com os vizinhos e
    # sem ser extensão comum (9/11/#11/b13/13): penalidade cheia (-0.3 * peso).
    # C# (pc=1) sobre C: intervalo 1 semitom, não é tom do acorde nem extensão.
    c = _field()["C"]
    notes = [BarNote(pitch_class=1, duration=1.0, strong_beat=True)]
    assert score_chord(c, notes) == -0.3 * 1.0 * 2.0


if __name__ == "__main__":
    import traceback
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    ok = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS {fn.__name__}")
            ok += 1
        except AssertionError as e:
            print(f"  FAIL {fn.__name__}: {e}")
        except Exception:
            print(f"  ERRO {fn.__name__}")
            traceback.print_exc()
    print(f"\n{ok}/{len(fns)} testes passaram")
