"""Seeded synthetic digit-game histories, in the raw contract.

Used by the tests and by the dashboard when no store is present (and the
dashboard says so). `bias` plants a known defect — one digit over-represented
at one position — so the tests can check that the detectors detect something,
the same role `lottery/analysis/sensitivity.py` plays for Baloto.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from lottery.chance.common import DIGITS, N_DIGITS, SIGNS, game_spec


def synthetic_raw(game: str = "astro_luna", n_draws: int = 1500, seed: int = 0,
                  bias: tuple[int, int, float] | None = None, start: str = "2020-01-01",
                  first_sorteo: int = 1000) -> pd.DataFrame:
    """`n_draws` daily draws of one game as raw rows.

    `bias=(position, digit, relative)` makes `digit` appear at `position` with
    probability (1 + relative) / 10, the other digits sharing the rest.
    """
    spec = game_spec(game)
    rng = np.random.default_rng(seed)
    digits = rng.integers(0, DIGITS, size=(n_draws, N_DIGITS))
    if bias is not None:
        position, digit, relative = bias
        p = np.full(DIGITS, (1 - (1 + relative) / DIGITS) / (DIGITS - 1))
        p[digit] = (1 + relative) / DIGITS
        digits[:, position] = rng.choice(DIGITS, size=n_draws, p=p)
    quinta = ([str(q) for q in rng.integers(0, DIGITS, size=n_draws)] if spec["has_quinta"]
              else [""] * n_draws)
    first = date.fromisoformat(start)
    signs = rng.integers(0, len(SIGNS), size=n_draws)
    return pd.DataFrame({
        "Date": [(first + timedelta(days=i)).isoformat() for i in range(n_draws)],
        "Game": game,
        "Sorteo": [str(first_sorteo + i) for i in range(n_draws)],
        "Number": ["".join(map(str, row)) + q for row, q in zip(digits, quinta, strict=True)],
        "Sign": [SIGNS[s] for s in signs] if spec["has_sign"] else "",
        "Source": "synthetic",
    })


def synthetic_store_frame(n_draws: int = 1500, seed: int = 0) -> pd.DataFrame:
    """Both Super Astro games and Chontico Día, for the dashboard fallback."""
    games = ["astro_sol", "astro_luna", "chontico_dia"]
    frames = [synthetic_raw(game, n_draws, seed + i, first_sorteo=1000 * (i + 1))
              for i, game in enumerate(games)]
    return pd.concat(frames, ignore_index=True)
