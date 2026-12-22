"""Is each digit machine uniform — and what could this much data have seen?

The legitimate question in a digit game is not "which number comes next" but
"is any machine biased". Each game has its own equipment, so each is tested on
its own; every position is a uniform draw over 0-9 and the sign (Super Astro)
a uniform draw over twelve. La Quinta is its own ball, tested on its own.

**The pooled test is the verdict, per-position tests are diagnostics** —
the same rule as Baloto, for a different reason: here the positions are
genuinely separate draws (no sorted-data trap), but testing four positions,
the sign and the pooled digits for every game is many tests at once, and the
correction (Bonferroni over every test in the table) is applied and named.

**A null result travels with its resolution.** `uniformity_report` prints, for
each game, the smallest deviation of one digit's frequency the pooled test
would detect with 80% power — so "uniform" is never read as "provably fair".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2, chisquare, norm

from lottery.chance.common import DIGITS, GAMES, SIGNS
from lottery.chance.processor import digit_matrix

DEFAULT_ALPHA = 0.05
DEFAULT_POWER = 0.8


def _chi2_row(game, test, counts):
    counts = np.asarray(counts, dtype=float)
    stat, p = chisquare(counts)
    return {"Game": game, "test": test, "n": int(counts.sum()), "cells": len(counts),
            "chi2": float(stat), "p_value": float(p),
            "max_rel_deviation": float(np.max(np.abs(counts / counts.mean() - 1))) if counts.sum() else np.nan}


def uniformity_tests(frame: pd.DataFrame, alpha: float = DEFAULT_ALPHA) -> pd.DataFrame:
    """Chi-square tests per game: pooled digits (verdict), each position, the sign, La Quinta.

    Returns one row per test with `p_value`, the naive verdict at `alpha` and
    the Bonferroni-corrected one over **every row of the table**, since that is
    how many chances at a false alarm the reader is shown.
    """
    rows = []
    for game in sorted(frame["Game"].unique()):
        digits = digit_matrix(frame, game)
        pooled = np.bincount(digits.ravel(), minlength=DIGITS)
        rows.append({**_chi2_row(game, "pooled_digits", pooled), "role": "verdict"})
        for position in range(digits.shape[1]):
            counts = np.bincount(digits[:, position], minlength=DIGITS)
            rows.append({**_chi2_row(game, f"position_{position + 1}", counts), "role": "diagnostic"})
        quinta = frame.loc[(frame["Game"] == game) & (frame["Quinta"] != ""), "Quinta"].astype(int)
        if len(quinta):
            counts = np.bincount(quinta, minlength=DIGITS)
            rows.append({**_chi2_row(game, "quinta", counts), "role": "verdict"})
        if GAMES[game]["has_sign"]:
            signs = frame.loc[frame["Game"] == game, "Sign"]
            counts = signs.value_counts().reindex(SIGNS, fill_value=0).to_numpy()
            rows.append({**_chi2_row(game, "sign", counts), "role": "verdict"})
    table = pd.DataFrame(rows)
    threshold = alpha / max(len(table), 1)
    # "Non-uniform" is the finding a fair machine should *not* produce, so these
    # flags are bad news when True — the opposite of a beats-chance column.
    table["non_uniform"] = table["p_value"] < alpha
    table["bonferroni_threshold"] = threshold
    table["non_uniform_corrected"] = table["p_value"] < threshold
    return table


def uniformity_overview(frame: pd.DataFrame, alpha: float = DEFAULT_ALPHA) -> pd.DataFrame:
    """One row per game: its pooled digits against uniform, corrected over the games.

    The table to read when asking "is any machine off?" about all of them at
    once. Looking at forty games and picking the worst one is forty tests, so
    the threshold is alpha over the number of games.
    """
    rows = []
    for game in sorted(frame["Game"].unique()):
        digits = digit_matrix(frame, game)
        row = _chi2_row(game, "pooled_digits", np.bincount(digits.ravel(), minlength=DIGITS))
        rows.append({**row, "n_draws": len(digits), "detectable_deviation": detectable_deviation(row["n"], DIGITS)})
    table = pd.DataFrame(rows)
    table["bonferroni_threshold"] = alpha / len(table)
    table["non_uniform"] = table["p_value"] < alpha
    table["non_uniform_corrected"] = table["p_value"] < table["bonferroni_threshold"]
    return table


def detectable_deviation(n_observations: int, cells: int, alpha: float = DEFAULT_ALPHA,
                         power: float = DEFAULT_POWER) -> float:
    """Smallest relative over-representation of one cell a chi-square test detects.

    One cell at probability (1+d)/k, the rest sharing the remainder equally.
    Solved on the noncentral chi-square, so it is the exact resolution of the
    test the report runs, not a rule of thumb.
    """
    from scipy.optimize import brentq
    from scipy.stats import ncx2

    if n_observations <= 0:
        return np.nan
    df = cells - 1
    critical = chi2.ppf(1 - alpha, df)

    def achieved(d):
        p0 = 1 / cells
        p_hot = p0 * (1 + d)
        p_rest = (1 - p_hot) / (cells - 1)
        lam = n_observations * ((p_hot - p0) ** 2 / p0 + (cells - 1) * (p_rest - p0) ** 2 / p0)
        return 1 - ncx2.cdf(critical, df, lam) - power

    upper = cells - 1.0  # d at which the hot cell has probability 1
    if achieved(upper - 1e-9) < 0:
        return np.nan
    return float(brentq(achieved, 1e-9, upper - 1e-9))


def uniformity_report(frame: pd.DataFrame, alpha: float = DEFAULT_ALPHA) -> pd.DataFrame:
    """`uniformity_tests` with each verdict row's detectable deviation attached."""
    table = uniformity_tests(frame, alpha)
    table["detectable_deviation"] = [
        detectable_deviation(n, cells, alpha) for n, cells in zip(table["n"], table["cells"], strict=True)]
    return table


def exact_hit_mde(n_tickets: int, n_digits: int = 4, alpha: float = DEFAULT_ALPHA,
                  power: float = DEFAULT_POWER) -> float:
    """Relative edge in the full-number hit rate that `n_tickets` could detect.

    Bernoulli at 10^-n_digits per ticket. Included because it is the number a
    player cares about, and its answer — thousands of percent at any realistic
    sample — is the reason the backtest scores positional matches instead.
    """
    p = DIGITS ** -n_digits
    z = norm.ppf(1 - alpha) + norm.ppf(power)
    return float(z * np.sqrt(p * (1 - p) / n_tickets) / p) if n_tickets else np.nan

