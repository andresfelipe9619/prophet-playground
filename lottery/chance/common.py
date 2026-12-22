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

# Each game: its family (which source and contract it shares), and what is drawn
# beside the four-digit number — a zodiac sign, or La Quinta where the source
# publishes it (Chontico, from mid-2025).
GAMES = {
    "astro_sol": {"family": "astro", "has_sign": True, "has_quinta": False, "label": "Súper Astro Sol"},
    "astro_luna": {"family": "astro", "has_sign": True, "has_quinta": False, "label": "Súper Astro Luna"},
    "chontico_dia": {"family": "chontico", "has_sign": False, "has_quinta": True, "label": "Chontico Día"},
    "chontico_noche": {"family": "chontico", "has_sign": False, "has_quinta": True, "label": "Chontico Noche"},
    "chontico_noche_jueves": {"family": "chontico", "has_sign": False, "has_quinta": True,
                              "label": "Chontico Noche Jueves"},
}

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
