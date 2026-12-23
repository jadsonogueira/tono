"""Testes da suavização por Viterbi (rodam sem dependências externas além do numpy)."""

from backend.theory.harmonic_field import build_field
from backend.theory.predictor import ChordPredictor
from backend.theory.viterbi import decode


def test_context_overrides_ambiguous_frame():
    # Emissão do compasso do meio favorece (por pouco) o estado errado; a
    # transição forte 0->1->2 deve corrigir isso — é o ganho central sobre a
    # decisão gulosa compasso a compasso (best_chord olha só p/ trás).
    trans = [[0.1, 3.0, 0.1], [0.1, 0.1, 3.0], [0.1, 0.1, 0.1]]
    emissions = [[5.0, 1.0, 1.0], [1.0, 1.0, 1.3], [1.0, 1.0, 5.0]]

    greedy = [max(range(3), key=lambda s: emissions[t][s]) for t in range(3)]
    assert greedy == [0, 2, 2], f"pré-condição do teste mudou: greedy={greedy}"

    path = decode(emissions, trans)
    assert path == [0, 1, 2], f"esperava [0,1,2], veio {path}"


def test_decode_empty():
    assert decode([], [[1.0]]) == []


def test_decode_single_step_is_argmax():
    emissions = [[0.2, 0.9, 0.1]]
    trans = [[1.0, 1.0, 1.0]] * 3
    assert decode(emissions, trans) == [1]


def test_transition_matrix_matches_predictor_shape():
    # Sanidade: a matriz usada pelo suavizador tem o mesmo formato (7x7) do
    # campo diatônico, e V->I continua sendo a transição mais forte.
    field = build_field(0, "maior")
    p = ChordPredictor("maior")
    p.observe(4)  # V
    p.observe(0)  # V -> I
    m = p.transition_matrix()
    assert len(m) == 7 and all(len(row) == 7 for row in m)
    row_v = m[4]
    assert row_v[0] == max(row_v), f"V->I deveria ser a transição mais forte, veio {row_v}"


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
