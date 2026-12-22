"""Walk-forward evaluation of digit-picking strategies against exact chance.

Each held-out draw is predicted from the draws strictly before it, by every
strategy at once, and scored the same way:

- **positional matches** — how many of the n digit positions the pick got
  right. Under chance this is Binomial(n, 0.1), every digit of every draw
  counts, and it is the verdict.
- exact number, last three, last two, last digit, and (Super Astro) the sign —
  the prize categories, reported because they are what a player sees, and far
  too rare to say anything at these sample sizes (`analysis.exact_hit_mde`).

The strategies are the ones people actually play: the most frequent digit per
position ("los que más salen"), the least frequent ("los que deben salir"),
repeating the last number, and a uniform random pick as the control. Several
strategies against the same draws means `n_comparisons` is their count and
`beats_chance_corrected` is the column to read. With i.i.d. machines none of
them should clear it, and `random` is the measured false-positive floor.

A result carries a `core/manifest.py` manifest in `attrs`, like every other
evaluation entry point.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

from core.manifest import data_fingerprint, run_manifest
from core.significance import bonferroni_threshold, verdicts, z_test_against_null
from core.windows import window_bounds
from lottery.chance.common import DIGITS, GAMES, N_DIGITS, N_SIGNS, SIGNS, positional_match_moments
from lottery.chance.processor import digit_matrix

STRATEGIES = ("frequency", "cold", "repeat_last", "random")


def _picks(digits: np.ndarray, signs: np.ndarray | None, start: int, total: int, seed: int):
    """Every strategy's pick for draws start..total-1, from history strictly before each."""
    n_digits = digits.shape[1]
    onehot = np.eye(DIGITS, dtype=int)[digits]  # (draws, positions, 10)
    before = np.cumsum(onehot, axis=0) - onehot  # counts strictly before each draw
    rng = np.random.default_rng(seed)
    picks = {}
    held = slice(start, total)
    picks["frequency"] = before[held].argmax(axis=2)
    picks["cold"] = before[held].argmin(axis=2)
    picks["repeat_last"] = digits[start - 1:total - 1]
    picks["random"] = rng.integers(0, DIGITS, size=(total - start, n_digits))

    sign_picks = None
    if signs is not None:
        sign_onehot = np.eye(N_SIGNS, dtype=int)[signs]
        sign_before = np.cumsum(sign_onehot, axis=0) - sign_onehot
        sign_picks = {
            "frequency": sign_before[held].argmax(axis=1),
            "cold": sign_before[held].argmin(axis=1),
            "repeat_last": signs[start - 1:total - 1],
            "random": rng.integers(0, N_SIGNS, size=total - start),
        }
    return picks, sign_picks


def run_backtest(frame: pd.DataFrame, game: str, n_windows: int = 500, min_train: int = 100,
                 alpha: float = 0.05, seed: int = 0, strategies=STRATEGIES) -> pd.DataFrame:
    """One summary row per strategy for one game, with both verdicts."""
    digits = digit_matrix(frame, game)
    rows = frame[frame["Game"] == game].sort_values(["Date", "Sorteo"], kind="stable")
    has_sign = GAMES[game]["has_sign"]
    sign_index = {s: i for i, s in enumerate(SIGNS)}
    signs = np.array([sign_index[s] for s in rows["Sign"]]) if has_sign else None

    start, total = window_bounds(len(digits), n_windows, min_train)
    if start >= total:
        raise ValueError(f"{game}: {len(digits)} draws cannot give {n_windows} windows after {min_train}.")
    picks, sign_picks = _picks(digits, signs, start, total, seed)
    actual = digits[start:total]
    n_digits = digits.shape[1]
    mean, variance = positional_match_moments(n_digits)
    threshold = bonferroni_threshold(alpha, len(strategies))

    out = []
    for name in strategies:
        pick = picks[name]
        equal = pick == actual
        matches = equal.sum(axis=1)
        result = z_test_against_null(matches, mean, variance)
        row = {"Game": game, "strategy": name, "n_draws": len(actual),
               "mean_matches": result["observed_mean"], "chance_mean": result["null_mean"],
               "effect": result["effect"], "ci_low": result["ci_low"], "ci_high": result["ci_high"],
               "relative_effect": result["relative_effect"], "p_value_greater": result["p_value_greater"],
               **verdicts(result["p_value_greater"], alpha, threshold),
               "exact_hits": int(equal.all(axis=1).sum()),
               "exact_expected": len(actual) * DIGITS ** -n_digits}
        for tail in (3, 2, 1):
            row[f"last{tail}_hits"] = int(equal[:, -tail:].all(axis=1).sum())
            row[f"last{tail}_expected"] = len(actual) * DIGITS ** -tail
        if has_sign:
            row["sign_hits"] = int((sign_picks[name] == signs[start:total]).sum())
            row["sign_expected"] = len(actual) / N_SIGNS
        out.append(row)

    table = pd.DataFrame(out)
    table.attrs["manifest"] = run_manifest({
        "kind": "chance_backtest", "game": game, "n_windows": n_windows, "min_train": min_train,
        "seed": seed, "data_fingerprint": data_fingerprint(rows.reset_index(drop=True))})
    return table


def run_pooled(frame: pd.DataFrame, n_windows: int | None = None, min_train: int = 100, alpha: float = 0.05,
               seed: int = 0, strategies=STRATEGIES) -> pd.DataFrame:
    """Each strategy over every game at once: one row per strategy.

    Each pick still uses only its own game's past; what is pooled is the
    scoring. Different machines draw independently, so their matches add up as
    independent observations of the same null, and a strategy that worked
    anywhere systematically would show here long before it showed in one game.
    `detectable_effect` is the smallest edge (relative to chance) this many
    draws would catch 80% of the time at the corrected threshold.
    """
    matches: dict[str, list[np.ndarray]] = {name: [] for name in strategies}
    games = []
    for k, game in enumerate(sorted(frame["Game"].unique())):
        digits = digit_matrix(frame, game)
        windows = min(n_windows or len(digits), len(digits) - min_train)
        if windows <= 0:
            continue
        start, total = window_bounds(len(digits), windows, min_train)
        # A seed per game: one seed would give every game the same "random" tickets.
        picks, _ = _picks(digits, None, start, total, seed + k)
        for name in strategies:
            matches[name].append((picks[name] == digits[start:total]).sum(axis=1))
        games.append(game)
    if not games:
        raise ValueError("No game has enough draws for a backtest.")
    mean, variance = positional_match_moments(N_DIGITS)
    threshold = bonferroni_threshold(alpha, len(strategies))
    out = []
    for name in strategies:
        result = z_test_against_null(np.concatenate(matches[name]), mean, variance)
        n = result["n_observations"]
        reach = (norm.ppf(1 - threshold) + norm.ppf(0.8)) * np.sqrt(variance / n) / mean
        out.append({"strategy": name, "n_games": len(games), "n_draws": n, "mean_matches": result["observed_mean"],
                    "chance_mean": mean, "effect": result["effect"], "ci_low": result["ci_low"],
                    "ci_high": result["ci_high"], "relative_effect": result["relative_effect"],
                    "detectable_effect": float(reach), "p_value_greater": result["p_value_greater"],
                    **verdicts(result["p_value_greater"], alpha, threshold)})
    table = pd.DataFrame(out)
    table.attrs["manifest"] = run_manifest({
        "kind": "chance_backtest_pooled", "games": games, "n_windows": n_windows, "min_train": min_train,
        "seed": seed, "data_fingerprint": data_fingerprint(frame.reset_index(drop=True))})
    return table


def run_all(frame: pd.DataFrame, n_windows: int = 500, min_train: int = 100, **kwargs) -> pd.DataFrame:
    """`run_backtest` for every game in the frame that has enough draws.

    Each game is its own family of comparisons (different draws), so the
    correction is per game; the table says so in `bonferroni_threshold`.
    """
    tables = []
    for game in sorted(frame["Game"].unique()):
        n = int((frame["Game"] == game).sum())
        windows = min(n_windows, n - min_train)
        if windows <= 0:
            continue
        tables.append(run_backtest(frame, game, windows, min_train, **kwargs))
    if not tables:
        raise ValueError("No game has enough draws for a backtest.")
    result = pd.concat(tables, ignore_index=True)
    result.attrs["manifest"] = tables[-1].attrs["manifest"]
    return result


def main(argv=None) -> int:
    from lottery.chance.processor import preprocess_results, read_store
    from lottery.chance.scraper import DEFAULT_STORE

    parser = argparse.ArgumentParser(description="Digit-game strategies against exact chance.")
    parser.add_argument("--store", default=DEFAULT_STORE)
    parser.add_argument("--games", default=None, help="comma-separated; all by default")
    parser.add_argument("--n-windows", type=int, default=None, help="500 per game; every draw with --pooled")
    parser.add_argument("--min-train", type=int, default=100)
    parser.add_argument("--pooled", action="store_true", help="every game at once, one row per strategy")
    args = parser.parse_args(argv)

    raw = read_store(args.store)
    if args.games:
        raw = raw[raw["Game"].isin(args.games.split(","))]
    frame = preprocess_results(raw)
    if args.pooled:
        print(run_pooled(frame, args.n_windows, args.min_train).to_string(index=False))
        return 0
    table = run_all(frame, args.n_windows or 500, args.min_train)
    columns = ["Game", "strategy", "n_draws", "mean_matches", "chance_mean", "ci_low", "ci_high",
               "p_value_greater", "beats_chance", "beats_chance_corrected", "exact_hits", "exact_expected"]
    print(table[columns].to_string(index=False))
    print("\nRead beats_chance_corrected. Positional matches are Binomial(n, 0.1) under chance.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
