"""What a ticket is worth: exact, from probabilities and the published pay tables.

No history is involved. Every number is equally likely, so nothing about
*which* number is played moves these figures — but *how* it is played does,
and that is the one lever a player has:

- with all digits different, the chance modes return 40% to 50% of the net
  stake, and the headline one (four digits in order) is not the best of them;
- "combinado" pays a fixed multiple however many orderings the number has, so
  a repeated digit silently halves (or worse) what the same bet returns.

**Two deductions sit on top of the pay table.** 19% VAT is inside the price,
so a 500-peso ticket stakes 420; and prizes over 48 UVT are withheld at 20%,
so a bigger stake can return less per peso than a small one.

Sources, checked 2026-12-22. The tables are defaults, not truths: operators
change them, so every function takes the table as an argument.

- Chance: Decreto 1350 de 2003, art. 3 (compiled in Decreto 1068 de 2015,
  art. 2.7.2.2.1). The decree sets a *minimum* structure; a concession may pay
  more.
- Súper Astro: Coljuegos, Acuerdo 09 de 2024, art. 3.5.1, and the operator's own
  simulator, superastro.com.co/simulador.php.
- VAT and withholding: the same simulator, and DIAN oficio 16191 de 2018 for
  the VAT being inside what the player pays.
"""

from __future__ import annotations

from collections import Counter
from math import factorial

import pandas as pd

from lottery.chance.common import DIGITS, N_DIGITS, N_SIGNS, game_spec

VAT = 0.19
WITHHOLDING = 0.20
UVT_2026 = 52_374
WITHHOLDING_THRESHOLD = 48 * UVT_2026

# mode -> (Spanish label, digits played, any order?, pesos per peso staked)
CHANCE_MODES = {
    "directo_4": ("4 cifras en orden", 4, False, 4500),
    "combinado_4": ("4 cifras en cualquier orden", 4, True, 208),
    "directo_3": ("3 últimas en orden", 3, False, 400),
    "combinado_3": ("3 últimas en cualquier orden", 3, True, 83),
    "pata": ("2 últimas (pata)", 2, False, 50),
    "una": ("Última cifra (uña)", 1, False, 5),
}

# digits matched (with the sign) -> pesos per peso staked
ASTRO_TIERS = {4: 42_000, 3: 1_000, 2: 100}


def orderings(number: str) -> int:
    """How many distinct results a "cualquier orden" bet on `number` covers."""
    count = factorial(len(number))
    for repeats in Counter(number).values():
        count //= factorial(repeats)
    return count


def net_stake(paid: float) -> int:
    """The stake left after VAT, rounded to the peso as the operator does (500 -> 420)."""
    return round(paid / (1 + VAT))


def net_prize(prize: float, threshold: float = WITHHOLDING_THRESHOLD) -> float:
    return prize * (1 - WITHHOLDING) if prize > threshold else prize


def chance_outcomes(number: str, mode: str, table=None) -> list[tuple[float, float]]:
    """[(probability, multiple)] for one chance bet on `number`."""
    _, length, any_order, multiple = (table or CHANCE_MODES)[mode]
    if len(number) != length or not number.isdigit():
        raise ValueError(f"{mode} is played with {length} digit(s), got {number!r}.")
    winning = orderings(number) if any_order else 1
    return [(winning / DIGITS ** length, multiple)]


def astro_outcomes(table=None) -> list[tuple[float, float]]:
    """[(probability, multiple)] per tier of one Súper Astro ticket.

    The tiers are the last 4, 3 and 2 digits plus the sign, and the rules make
    them exclusive (only the highest is paid), so each probability excludes the
    tier above. They add up to the 50% return the rules state.
    """
    table = table or ASTRO_TIERS
    outcomes = []
    for matched, multiple in sorted(table.items(), reverse=True):
        p = DIGITS ** -matched / N_SIGNS
        if matched < N_DIGITS:
            p *= 1 - 1 / DIGITS
        outcomes.append((p, multiple))
    return outcomes


def expected_return(outcomes, paid: float = 1000) -> dict:
    """What `paid` pesos return on average, before and after tax."""
    stake = net_stake(paid)
    gross = sum(p * multiple * stake for p, multiple in outcomes)
    net = sum(p * net_prize(multiple * stake) for p, multiple in outcomes)
    return {"p_win": sum(p for p, _ in outcomes), "top_prize": max(m for _, m in outcomes) * stake,
            "return_on_stake": sum(p * m for p, m in outcomes),
            "gross_return": gross / paid, "net_return": net / paid}


def return_table(game: str, number: str, paid: float = 1000, chance_table=None, astro_table=None) -> pd.DataFrame:
    """Every way to play `number` in `game`, best net return first."""
    if len(number) != N_DIGITS or not number.isdigit():
        raise ValueError(f"A number has {N_DIGITS} digits, got {number!r}.")
    rows = []
    if game_spec(game)["has_sign"]:
        rows.append({"mode": "4 cifras + signo", "played": number,
                     **expected_return(astro_outcomes(astro_table), paid)})
    else:
        for mode, (label, length, _, _) in (chance_table or CHANCE_MODES).items():
            played = number[-length:]
            rows.append({"mode": label, "played": played,
                         **expected_return(chance_outcomes(played, mode, chance_table), paid)})
    return pd.DataFrame(rows).sort_values("net_return", ascending=False, ignore_index=True)
