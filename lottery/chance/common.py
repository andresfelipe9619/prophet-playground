"""Games, signs and the exact null for the Colombian digit games.

Single source of truth for what a game is, the same role `lottery/models/common.py`
plays for Baloto. Everything else in `lottery/chance/` imports from here.

**Digits are ordered, so there is no sorted-data trap.** A Baloto draw is a set
and is often published sorted; a chance number is a string whose position
carries meaning ("las dos últimas"), and each position is its own uniform 0-9
draw. That makes the per-position test the natural one here rather than a
diagnostic, though the pooled test is still reported beside it.

**The number is always four digits; a fifth one is La Quinta.** Chontico draws
an extra ball beside its four-digit number, and Lotteryguru prints the two glued
together ("53688" is 5368 with Quinta 8). Reading that as a five-digit number
invents a game nobody plays, with a null of 1 in 100,000 instead of 1 in 10,000.
"""

from __future__ import annotations

import unicodedata

# family -> (label, its draws of the day as {suffix: label}). One machine per
# draw, so "Caribeña Día" and "Caribeña Noche" are two games.
_DAY, _NIGHT, _AFTERNOON, _MORNING = "Día", "Noche", "Tarde", "Mañana"
_CHANCE_FAMILIES = {
    "chontico": ("Chontico", {"dia": _DAY, "noche": _NIGHT, "noche_jueves": "Noche Jueves"}),
    "caribena": ("Caribeña", {"dia": _DAY, "noche": _NIGHT}),
    "sinuano": ("Sinuano", {"dia": _DAY, "noche": _NIGHT}),
    "dorado": ("Dorado", {"manana": _MORNING, "tarde": _AFTERNOON, "noche": _NIGHT}),
    "cafeterito": ("Cafeterito", {"tarde": _AFTERNOON, "noche": _NIGHT}),
    "antioquenita": ("Antioqueñita", {"dia": _DAY, "tarde": _AFTERNOON}),
    "paisita": ("Paisita", {"dia": _DAY, "noche": _NIGHT}),
    "fantastica": ("Fantástica", {"dia": _DAY, "noche": _NIGHT}),
    "motilon": ("Motilón", {"tarde": _AFTERNOON, "noche": _NIGHT}),
    "culona": ("Culona", {"dia": _DAY, "noche": _NIGHT}),
    "paisita_3": ("Paisita 3", {}),
    "pijao_oro": ("Pijao de Oro", {}),
    "saman": ("Samán de la Suerte", {}),
}
_LOTTERIES = {
    "valle": "Valle", "cauca": "Cauca", "manizales": "Manizales", "quindio": "Quindío", "risaralda": "Risaralda",
    "medellin": "Medellín", "bogota": "Bogotá", "boyaca": "Boyacá", "cundinamarca": "Cundinamarca",
    "cruz_roja": "Cruz Roja", "santander": "Santander", "huila": "Huila", "meta": "Meta", "tolima": "Tolima",
}


def _game(kind, family, label):
    return {"kind": kind, "family": family, "label": label, "has_sign": kind == "astro",
            "has_quinta": kind == "chance", "has_serie": kind == "loteria"}


# Each game: its kind, its family (the page it is published on), and what is
# drawn beside the four-digit number — a zodiac sign (Súper Astro), La Quinta
# where the source publishes it (chance), or a series (the lotteries).
GAMES = {
    "astro_sol": _game("astro", "astro", "Súper Astro Sol"),
    "astro_luna": _game("astro", "astro", "Súper Astro Luna"),
}
for _family, (_label, _draws) in _CHANCE_FAMILIES.items():
    for _suffix, _draw in _draws.items():
        GAMES[f"{_family}_{_suffix}"] = _game("chance", _family, f"{_label} {_draw}")
    if not _draws:
        GAMES[_family] = _game("chance", _family, _label)
for _key, _name in _LOTTERIES.items():
    GAMES[f"loteria_{_key}"] = _game("loteria", f"loteria_{_key}", f"Lotería {_name}")

FAMILIES = sorted({spec["family"] for spec in GAMES.values()})

DIGITS = 10
N_DIGITS = 4

# Canonical spelling, in zodiac order. Sources disagree on accents and one of
# them serves the accented letter mis-encoded ("Cncer", "Escorpin"), so every
# sign goes through `normalise_sign` and an unknown spelling raises.
SIGNS = (
    "Aries", "Tauro", "Geminis", "Cancer", "Leo", "Virgo",
    "Libra", "Escorpion", "Sagitario", "Capricornio", "Acuario", "Piscis",
)
N_SIGNS = len(SIGNS)

# Mis-encoded spellings seen in the wild, mapped to the canonical sign. A
# mojibake that *drops* the accented letter cannot be recovered by stripping
# accents, so it is listed rather than guessed.
_SIGN_ALIASES = {
    "cncer": "Cancer",
    "gminis": "Geminis",
    "escorpin": "Escorpion",
    "escorpio": "Escorpion",
    # The operator's own typo, on superastro.com.co.
    "acurio": "Acuario",
}


class ChanceFormatError(ValueError):
    """A row that does not fit the digit-game contract."""


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).strip().lower()


_CANONICAL = {_fold(sign): sign for sign in SIGNS}


def normalise_sign(text: str) -> str:
    """'Géminis' / 'GEMINIS' / 'Gminis' -> 'Geminis'. Raises on anything else.

    Raising is the point: a silently unmatched sign becomes a thirteenth
    category, and a uniformity test over thirteen cells reports the
    mis-spelling as non-randomness.
    """
    folded = _fold(str(text))
    if folded in _CANONICAL:
        return _CANONICAL[folded]
    if folded in _SIGN_ALIASES:
        return _SIGN_ALIASES[folded]
    raise ChanceFormatError(f"Unknown zodiac sign {text!r}. Known: {list(SIGNS)}")


def game_spec(game: str) -> dict:
    if game not in GAMES:
        raise ChanceFormatError(f"Unknown game {game!r}. Known: {sorted(GAMES)}")
    return GAMES[game]


def games_in_family(family: str) -> list[str]:
    if family not in FAMILIES:
        raise ChanceFormatError(f"Unknown family {family!r}. Known: {FAMILIES}")
    return [game for game, spec in GAMES.items() if spec["family"] == family]


# --- The exact null -------------------------------------------------------------

def positional_match_moments(n_digits: int) -> tuple[float, float]:
    """Mean and variance of how many positions a ticket matches, under chance.

    Each position matches with probability 1/10, independently, so the count
    is Binomial(n_digits, 0.1). This is the backtest's primary score: it uses
    every digit of every draw, so it has far more power than the exact-number
    hit rate, which at 1 in 10,000 is almost always zero.
    """
    p = 1 / DIGITS
    return n_digits * p, n_digits * p * (1 - p)
