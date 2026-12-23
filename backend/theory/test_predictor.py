"""Testes do preditor de próximo acorde (rodam sem dependências externas)."""

from backend.theory.harmonic_field import build_field
from backend.theory.chord_heuristic import BarNote
from backend.theory.predictor import ChordPredictor, degree_of


def test_dominant_resolves_to_tonic_major():
    # Em Dó maior, depois do V (G) o mais provável é o I (C).
    field = build_field(0, "maior")  # C maior
    p = ChordPredictor("maior")
    p.observe(4)  # V (grau 5 = índice 4)
    preds = p.predict(field, top_k=3)
    assert preds, "deveria prever algo após o V"
    assert preds[0].chord.symbol == "C", f"esperava C, veio {preds[0].chord.symbol}"


def test_ii_leads_to_V():
    field = build_field(0, "maior")
    p = ChordPredictor("maior")
    p.observe(1)  # ii (Dm)
    preds = p.predict(field, top_k=3)
    assert preds[0].chord.symbol == "G", f"esperava G (V), veio {preds[0].chord.symbol}"


def test_learns_song_loop():
    # Loop I–V–vi–IV: depois de aprender, prevê o próximo do loop.
    field = build_field(0, "maior")  # C  G  Am  F
    p = ChordPredictor("maior")
    loop = [0, 4, 5, 3]  # I V vi IV
    # duas voltas para a memória dominar o prior
    for _ in range(3):
        for d in loop:
            p.observe(d)
    # acabou de tocar IV (índice 3) -> o loop manda voltar pro I (C)
    p.observe(3)
    preds = p.predict(field, top_k=3)
    assert preds[0].chord.symbol == "C", (
        f"após aprender o loop, esperava C depois do IV, veio {preds[0].chord.symbol}"
    )


def test_melody_reorders_candidates():
    # Depois do I em Dó maior, prior favorece IV/V; mas se a melodia do
    # compasso-alvo insiste na nota A (Lá, pc=9), o vi (Am) deve subir.
    field = build_field(0, "maior")
    p = ChordPredictor("maior")
    p.observe(0)  # I
    notes = [BarNote(pitch_class=9, duration=1.0, strong_beat=True),
             BarNote(pitch_class=0, duration=0.5, strong_beat=False),  # C
             BarNote(pitch_class=4, duration=0.5, strong_beat=False)]  # E -> Am = A C E
    preds = p.predict(field, partial_notes=notes, top_k=6)
    syms = [x.chord.symbol for x in preds]
    assert "Am" in syms[:2], f"melodia de Am deveria estar no topo, veio {syms}"


def test_no_prediction_without_history():
    field = build_field(0, "maior")
    p = ChordPredictor("maior")
    assert p.predict(field) == [], "sem acorde anterior não há transição a prever"


def test_reset_clears_memory():
    field = build_field(0, "maior")
    p = ChordPredictor("maior")
    p.observe(4)
    p.reset("menor")
    assert p.last_degree is None
    assert p.predict(field) == []


def test_resolution_bias_leading_tone_favors_tonic():
    # Depois do ii, o prior já favorece o V; mas se a última nota cantada foi
    # a sensível (B, pc=11, em Dó maior) o acorde que a resolve (I, que
    # contém C) deve ganhar reforço extra por tendência tonal.
    field = build_field(0, "maior")
    p = ChordPredictor("maior")
    p.observe(1)  # ii
    without_bias = p.predict(field, top_k=7, last_pc=None, tonic_pc=None)
    with_bias = p.predict(field, top_k=7, last_pc=11, tonic_pc=0)
    prob_c_without = next(x.prob for x in without_bias if x.chord.symbol == "C")
    prob_c_with = next(x.prob for x in with_bias if x.chord.symbol == "C")
    assert prob_c_with > prob_c_without, (
        f"sensível deveria reforçar o I: sem viés={prob_c_without:.3f} "
        f"com viés={prob_c_with:.3f}"
    )


def test_cadence_boost_at_phrase_start():
    # Depois do V, sem target_bar (ou fora de fronteira de frase) a tônica já
    # é a mais provável (prior forte). Em fronteira de frase (bar % 4 == 0) o
    # reforço de cadência deve aumentar ainda mais a vantagem da tônica.
    field = build_field(0, "maior")
    p = ChordPredictor("maior")
    p.observe(4)  # V
    preds_normal = p.predict(field, top_k=7, target_bar=3)   # não é início de frase
    preds_cadence = p.predict(field, top_k=7, target_bar=4)  # início de frase (4 % 4 == 0)
    prob_normal = next(x.prob for x in preds_normal if x.chord.symbol == "C")
    prob_cadence = next(x.prob for x in preds_cadence if x.chord.symbol == "C")
    assert prob_cadence > prob_normal, (
        f"cadência em fronteira de frase deveria reforçar o I: "
        f"normal={prob_normal:.3f} cadência={prob_cadence:.3f}"
    )


def test_degree_of_roundtrip():
    field = build_field(7, "maior")  # Sol maior
    for i, c in enumerate(field):
        assert degree_of(field, c) == i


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
