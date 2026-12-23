"""Campo harmônico determinístico a partir de tônica + modo.

Gera os 7 acordes diatônicos, com tríade, cifra de sétima diatônica,
função (grau em algarismo romano) e as pitch-classes que compõem o acorde.
Inclui suporte a menor harmônica e dominantes secundárias para melhor
precisão em música real.
"""

from dataclasses import dataclass, field, replace
from typing import List, Optional

from .notes import NOTE_NAMES


@dataclass
class Chord:
    root_pc: int          # pitch-class da fundamental (0..11)
    quality: str          # "maj" | "min" | "dim" | "dom"
    symbol: str           # cifra tríade, ex.: "C", "Dm", "Bdim"
    symbol7: str          # cifra com 7ª diatônica, ex.: "Cmaj7", "Dm7", "G7"
    roman: str            # grau, ex.: "I", "ii", "V"
    function: str = ""    # "Tônica" | "Subdominante" | "Dominante"
    feel: str = ""        # sensação psicológica, em uma linha
    tones: List[int] = field(default_factory=list)  # pcs das notas do acorde (tríade + 7ª)
    diatonic: bool = True  # pertence ao campo diatônico ou é expandido?
    target_degree: Optional[int] = None  # para dominantes secundárias: grau-alvo (0-6)

    def to_dict(self) -> dict:
        return {
            "root": NOTE_NAMES[self.root_pc],
            "quality": self.quality,
            "symbol": self.symbol,
            "symbol7": self.symbol7,
            "roman": self.roman,
            "function": self.function,
            "feel": self.feel,
            "tones": self.tones,
        }


# Intervalos (em semitons) de cada grau a partir da tônica.
MAJOR_SCALE = [0, 2, 4, 5, 7, 9, 11]
MINOR_SCALE = [0, 2, 3, 5, 7, 8, 10]           # menor natural
HARMONIC_MINOR_SCALE = [0, 2, 3, 5, 7, 8, 11]  # menor harmônica (7ª maior)

# Qualidade de cada grau e sufixo de cifra (tríade / com 7ª).
MAJOR_QUALITIES = [
    ("maj", "", "maj7"),   # I
    ("min", "m", "m7"),    # ii
    ("min", "m", "m7"),    # iii
    ("maj", "", "maj7"),   # IV
    ("dom", "", "7"),      # V
    ("min", "m", "m7"),    # vi
    ("dim", "dim", "m7b5"),  # vii°
]
MAJOR_ROMANS = ["I", "ii", "iii", "IV", "V", "vi", "vii°"]

MINOR_QUALITIES = [
    ("min", "m", "m7"),      # i
    ("dim", "dim", "m7b5"),  # ii°
    ("maj", "", "maj7"),     # III
    ("min", "m", "m7"),      # iv
    ("min", "m", "m7"),      # v
    ("maj", "", "maj7"),     # VI
    ("dom", "", "7"),        # VII
]
MINOR_ROMANS = ["i", "ii°", "III", "iv", "v", "VI", "VII"]

# Menor harmônica: V vira dominante, vii° vira dim (já é dim).
HARMONIC_MINOR_QUALITIES = [
    ("min", "m", "m7"),      # i
    ("dim", "dim", "m7b5"),  # ii°
    ("maj", "", "maj7"),     # III
    ("min", "m", "m7"),      # iv
    ("dom", "", "7"),        # V  (dominante — correto!)
    ("maj", "", "maj7"),     # VI
    ("dom", "dim", "dim7"),  # vii° (diminuto com 7ª diminuta)
]
HARMONIC_MINOR_ROMANS = ["i", "ii°", "III", "iv", "V", "VI", "vii°"]

# Função harmônica de cada grau + a sensação que ele provoca.
MAJOR_FUNCTIONS = [
    ("Tônica", "repouso, casa, fim da música"),                 # I
    ("Subdominante", "transição suave"),                        # ii
    ("Tônica", "flutuante, meio melancólico"),                  # iii
    ("Subdominante", "afastamento, início de jornada"),         # IV
    ("Dominante", "tensão máxima — pede voltar ao I"),          # V
    ("Tônica", "o irmão triste do I"),                          # vi
    ("Dominante", "muito tenso, raro no pop"),                  # vii°
]
MINOR_FUNCTIONS = [
    ("Tônica", "repouso, casa"),                                # i
    ("Subdominante", "tenso, instável"),                        # ii°
    ("Tônica", "alívio — o relativo maior"),                    # III
    ("Subdominante", "afastamento"),                            # iv
    ("Dominante", "tensão suave — pede o i"),                   # v
    ("Subdominante", "afastamento suave"),                      # VI
    ("Dominante", "puxa para o III ou para o i"),               # VII
]
HARMONIC_MINOR_FUNCTIONS = [
    ("Tônica", "repouso, casa"),                                # i
    ("Subdominante", "tenso, instável"),                        # ii°
    ("Tônica", "alívio — o relativo maior"),                    # III
    ("Subdominante", "afastamento"),                            # iv
    ("Dominante", "tensão máxima — pede voltar ao i"),          # V
    ("Subdominante", "afastamento suave"),                      # VI
    ("Dominante", "dramático, clássico"),                       # vii°
]

# Semitons da tríade por qualidade (relativos à fundamental do acorde).
TRIAD_INTERVALS = {
    "maj": [0, 4, 7],
    "min": [0, 3, 7],
    "dim": [0, 3, 6],
    "dom": [0, 4, 7],
}

# Sétima diatônica por qualidade (intervalo em semitons da fundamental).
SEVENTH_INTERVALS = {
    "maj": 11,   # 7ª maior
    "min": 10,   # 7ª menor
    "dim": 10,   # 7ª menor (m7b5)
    "dom": 10,   # 7ª menor
}


def build_field(tonic_pc: int, mode: str, 
                harmonic_minor: bool = True) -> List[Chord]:
    """Retorna os 7 acordes diatônicos do tom (tonic_pc, mode).

    mode: "maior" | "menor"
    Para menor, usa escala harmônica por padrão (V dominante no lugar de v menor).
    """
    if mode == "menor":
        if harmonic_minor:
            scale = HARMONIC_MINOR_SCALE
            qualities = HARMONIC_MINOR_QUALITIES
            romans = HARMONIC_MINOR_ROMANS
            functions = HARMONIC_MINOR_FUNCTIONS
        else:
            scale = MINOR_SCALE
            qualities = MINOR_QUALITIES
            romans = MINOR_ROMANS
            functions = MINOR_FUNCTIONS
    else:
        scale = MAJOR_SCALE
        qualities = MAJOR_QUALITIES
        romans = MAJOR_ROMANS
        functions = MAJOR_FUNCTIONS

    chords: List[Chord] = []
    for degree in range(7):
        root_pc = (tonic_pc + scale[degree]) % 12
        quality, suffix, suffix7 = qualities[degree]
        root_name = NOTE_NAMES[root_pc]

        # tríade + 7ª
        triad = [(root_pc + i) % 12 for i in TRIAD_INTERVALS[quality]]
        seventh_int = SEVENTH_INTERVALS.get(quality)
        if seventh_int is not None:
            triad.append((root_pc + seventh_int) % 12)

        func, feel = functions[degree]
        chords.append(
            Chord(
                root_pc=root_pc,
                quality=quality,
                symbol=f"{root_name}{suffix}",
                symbol7=f"{root_name}{suffix7}",
                roman=romans[degree],
                function=func,
                feel=feel,
                tones=triad,
                diatonic=True,
                target_degree=degree,
            )
        )
    return chords


def build_secondary_dominants(tonic_pc: int, field: List[Chord]) -> List[Chord]:
    """Gera dominantes secundárias comuns para o campo harmônico.

    Dominantes secundárias são acordes V/x que resolvem em um acorde diatônico x.
    Exs: V/V (II7), V/vi (III7), V/ii (VI7), V/IV (I7).
    """
    if not field or len(field) < 7:
        return []

    secs: List[Chord] = []
    scale_degrees = MAJOR_SCALE if field[0].quality == "maj" else HARMONIC_MINOR_SCALE
    romans = MAJOR_ROMANS if field[0].quality == "maj" else HARMONIC_MINOR_ROMANS

    # graus diatônicos que podem ser alvo de dominante secundária (exclui I e vii°)
    targets = [1, 2, 3, 4, 5]  # ii, iii, IV, V, vi (ou equivalentes em menor)

    for target_deg in targets:
        if target_deg >= len(field):
            continue
        target = field[target_deg]
        # A fundamental da dominante secundária é a 5ª justa acima do alvo
        dom_root = (target.root_pc + 7) % 12
        dom_name = NOTE_NAMES[dom_root]
        dom_third = (dom_root + 4) % 12     # 3ª maior
        dom_fifth = (dom_root + 7) % 12     # 5ª justa
        dom_seventh = (dom_root + 10) % 12  # 7ª menor

        # evita duplicar acorde que já existe no campo
        already = any(c.root_pc == dom_root and c.quality == "dom" for c in field)
        if already:
            continue

        secs.append(
            Chord(
                root_pc=dom_root,
                quality="dom",
                symbol=dom_name,
                symbol7=f"{dom_name}7",
                roman=f"V/{romans[target_deg]}",
                function="Dominante",
                feel=f"tensão que pede o {romans[target_deg]}",
                tones=[dom_root, dom_third, dom_fifth, dom_seventh],
                diatonic=False,
                target_degree=target_deg,
            )
        )

    return secs


def build_borrowed_chords(tonic_pc: int, mode: str) -> List[Chord]:
    """Acordes emprestados do modo paralelo (empréstimo modal), comuns em
    pop/rock: bIII, bVI e bVII de um tom maior.

    Em corpus de harmonia de rock, bVII é o acorde mais comum depois de IV e
    V (de Clercq & Temperley, "A Corpus Analysis of Rock Harmony", Popular
    Music 30(1), 2011) — um caso que o campo diatônico puro não cobre.
    Esses acordes são, literalmente, os graus III/VI/VII do menor natural
    (eólio) na mesma tônica, então reaproveitamos `build_field` no modo
    paralelo em vez de recalcular tríades à mão.
    Só cobre o caso maior (o mais documentado no corpus); em tom menor os
    empréstimos mais comuns (ex. IV maior/"Dorian borrowing") ficam para uma
    iteração futura.
    """
    if mode != "maior":
        return []
    parallel_minor = build_field(tonic_pc, "menor", harmonic_minor=False)
    wanted = {2: ("bIII", "empréstimo modal (eólio) — cor de rock/pop"),
              5: ("bVI", "empréstimo modal (eólio) — cor de rock/pop"),
              6: ("bVII", "empréstimo modal (mixolídio) — cor de rock/pop")}
    out: List[Chord] = []
    for degree, (roman, feel) in wanted.items():
        c = parallel_minor[degree]
        out.append(replace(c, roman=roman, function="Subdominante", feel=feel,
                            diatonic=False, target_degree=None))
    return out


def build_expanded_field(tonic_pc: int, mode: str,
                         harmonic_minor: bool = True) -> List[Chord]:
    """Campo harmônico expandido: diatônico + dominantes secundárias + empréstimos modais."""
    field = build_field(tonic_pc, mode, harmonic_minor=harmonic_minor)
    secs = build_secondary_dominants(tonic_pc, field)
    borrowed = build_borrowed_chords(tonic_pc, mode)
    return field + secs + borrowed
