"""The digit-game data contract, and the checks that make a scrape trustworthy.

Raw rows (what a scraper writes and the store holds) are all text:

    Date    ISO yyyy-mm-dd
    Game    a key of `common.GAMES`, e.g. "astro_luna"
    Sorteo  the operator's draw number, or "" when the source does not publish it
    Number  the digits exactly as the source prints them, leading zeros kept
            ("0460"; "53688" for Chontico's 5368 with Quinta 8)
    Sign    the zodiac sign for Super Astro, "" for every other game
    Serie   the ticket series for a lottery, three digits; "" when the source
            omits it and for every other game
    Source  where the row came from ("superastro", "lotteryguru", "coljuegos",
            "loteria_valle", "datos_medellin")

Text, not ints, because "0460" read as an int is 460 and the leading digit is
gone — a number with three digits in a four-digit game, which every later
check would then have to rediscover.

`preprocess_results` is the single owner of the contract, the role
`lottery/utils/processor.py:preprocess_draws` has for Baloto. It raises on:

- an unknown game or sign, a non-digit number, a missing or unexpected sign;
- a number that is not four digits, or four plus La Quinta in a game that
  draws one;
- two rows for the same (Game, Date), except Coljuegos rows with different draw
  numbers, because that source publishes the date of the *report*;
- a draw number that does not increase with the date.

**La Quinta is split off here, not in the store.** The store keeps what was
published; the tidy frame carries a four-digit `Number` and a separate `Quinta`
("" where the source omitted it), so rows with and without it are one history.

**The draw number is the completeness check.** Super Astro numbers its draws
consecutively, so `sorteo_gaps` can say exactly which draws a scrape is
missing — something no row count can do, because a missing draw and a day
without a draw look identical in a date column.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from lottery.chance.common import N_DIGITS, ChanceFormatError, game_spec, normalise_sign

RAW_COLUMNS = ["Date", "Game", "Sorteo", "Number", "Sign", "Serie", "Source"]
STORE_TABLE = "chance_results"
STORE_SCHEMA_VERSION = "2"  # 2 added Serie
STORE_KEY = ("Game", "Date", "Sorteo")
# Coljuegos dates a draw by when it was *reported*, one to ten days late, so two
# of its rows can share a date. Its draw numbers are what orders them.
REPORT_DATED = "coljuegos"


def empty_raw() -> pd.DataFrame:
    return pd.DataFrame({column: pd.Series(dtype=object) for column in RAW_COLUMNS})


def to_raw(rows) -> pd.DataFrame:
    """Scraper rows (dicts) -> a raw frame with every column as text."""
    frame = pd.DataFrame(list(rows))
    if frame.empty:
        return empty_raw()
    frame = _with_serie(frame)
    missing = [c for c in RAW_COLUMNS if c not in frame.columns]
    if missing:
        raise ChanceFormatError(f"Rows are missing column(s) {missing}.")
    # `object`, not pandas' own string dtype: pandas 3 makes `astype(str)` return
    # the new `str` dtype and pandas 2 returns `object`, and the store refuses a
    # dtype change on append — so a store written under one pandas could not be
    # appended to under the other. Pinning `object` keeps the raw store portable.
    return frame[RAW_COLUMNS].fillna("").astype(str).astype(object)


def _with_serie(frame: pd.DataFrame) -> pd.DataFrame:
    """Only the lotteries have a series, so rows of the other games may omit it."""
    return frame if "Serie" in frame.columns else frame.assign(Serie="")


def preprocess_results(raw: pd.DataFrame) -> pd.DataFrame:
    """Validate raw rows and return the tidy frame every analysis reads.

    Output columns: Date (datetime64), Game, Sorteo (nullable Int64), Number
    (four digits), Quinta ("" when absent), Sign and Serie ("" when the game
    has none) and Source, sorted by Game, Date and Sorteo.
    """
    raw = _with_serie(raw)
    missing = [c for c in RAW_COLUMNS if c not in raw.columns]
    if missing:
        raise ChanceFormatError(f"Missing column(s) {missing}. Expected {RAW_COLUMNS}.")
    if raw.empty:
        raise ChanceFormatError("No rows. An empty frame is a failed scrape, not an empty history.")

    frame = raw[RAW_COLUMNS].fillna("").astype(str).apply(lambda s: s.str.strip())

    for game in frame["Game"].unique():
        game_spec(game)

    dates = pd.to_datetime(frame["Date"], format="%Y-%m-%d", errors="coerce")
    if dates.isna().any():
        bad = frame.loc[dates.isna(), "Date"].head(3).tolist()
        raise ChanceFormatError(f"Unreadable date(s) {bad}; the raw contract is ISO yyyy-mm-dd.")
    frame["Date"] = dates

    not_digits = ~frame["Number"].str.fullmatch(r"\d+")
    if not_digits.any():
        bad = frame.loc[not_digits, ["Game", "Date", "Number"]].head(3).to_dict("records")
        raise ChanceFormatError(f"Number(s) that are not a digit string: {bad}")
    frame = _split_quinta(frame)
    frame["Sign"] = [_check_sign(game, sign) for game, sign in zip(frame["Game"], frame["Sign"], strict=True)]
    _check_series(frame)

    occasion = frame["Sorteo"].where(frame["Source"] == REPORT_DATED, "")
    duplicated = frame.assign(_occasion=occasion).duplicated(["Game", "Date", "_occasion"], keep=False)
    if duplicated.any():
        bad = frame.loc[duplicated, ["Game", "Date", "Number"]].head(4).to_dict("records")
        raise ChanceFormatError(
            f"{int(duplicated.sum())} row(s) share a (Game, Date): {bad}. Two results for one draw "
            "means two sources disagree or one was scraped twice; neither may be averaged away.")

    sorteo = pd.to_numeric(frame["Sorteo"].where(frame["Sorteo"] != ""), errors="coerce")
    unreadable = sorteo.isna() & (frame["Sorteo"] != "")
    if unreadable.any():
        raise ChanceFormatError(
            f"Unreadable draw number(s) {frame.loc[unreadable, 'Sorteo'].head(3).tolist()}")
    frame["Sorteo"] = sorteo.astype("Int64")

    frame = frame.sort_values(["Game", "Date", "Sorteo"], kind="stable").reset_index(drop=True)
    _check_sorteo_order(frame)
    return frame[["Date", "Game", "Sorteo", "Number", "Quinta", "Sign", "Serie", "Source"]]


def _split_quinta(frame: pd.DataFrame) -> pd.DataFrame:
    length = frame["Number"].str.len()
    may_have_quinta = frame["Game"].map(lambda game: game_spec(game)["has_quinta"]).astype(bool)
    has_quinta = may_have_quinta & (length == N_DIGITS + 1)
    wrong = (length != N_DIGITS) & ~has_quinta
    if wrong.any():
        bad = frame.loc[wrong, ["Game", "Date", "Number"]].head(3).to_dict("records")
        raise ChanceFormatError(f"{int(wrong.sum())} number(s) that are not {N_DIGITS} digits: {bad}")
    published = frame["Number"]
    return frame.assign(Number=published.str[:N_DIGITS],
                        Quinta=published.str[N_DIGITS:].where(has_quinta, ""))


def _check_series(frame: pd.DataFrame) -> None:
    has_serie = frame["Game"].map(lambda game: game_spec(game)["has_serie"]).astype(bool)
    wrong = (frame["Serie"] != "") & ~(has_serie & frame["Serie"].str.fullmatch(r"\d{3}"))
    if wrong.any():
        bad = frame.loc[wrong, ["Game", "Date", "Serie"]].head(3).to_dict("records")
        raise ChanceFormatError(f"A series is three digits and only the lotteries have one: {bad}")


def _check_sign(game: str, sign: str) -> str:
    if game_spec(game)["has_sign"]:
        if not sign:
            raise ChanceFormatError(f"{game} draws a sign, and a row has none.")
        return normalise_sign(sign)
    if sign:
        raise ChanceFormatError(f"{game} draws no sign, and a row has {sign!r}.")
    return ""


def _check_sorteo_order(frame: pd.DataFrame) -> None:
    for game, rows in frame.groupby("Game"):
        numbered = rows["Sorteo"].dropna()
        if len(numbered) > 1 and not numbered.is_monotonic_increasing:
            raise ChanceFormatError(
                f"{game}: draw numbers do not increase with the date. A row has the wrong date, "
                "or two games' rows were mixed under one name.")
        if numbered.duplicated().any():
            raise ChanceFormatError(f"{game}: a draw number appears twice.")
        if game_spec(game)["kind"] == "astro":
            # One draw a day at most, so the number cannot outrun the calendar. Without
            # this a number typed too high is accepted and every later draw is refused.
            days = rows.loc[numbered.index, "Date"].diff().dt.days
            ahead = (numbered.astype(int).diff() > days).to_numpy()
            if ahead.any():
                row = rows.loc[numbered.index].iloc[int(np.flatnonzero(ahead)[0])]
                raise ChanceFormatError(f"{game}: draw number {row['Sorteo']} on {row['Date']:%Y-%m-%d} is further "
                                        "ahead of the previous one than the days between them allow.")


def sorteo_gaps(frame: pd.DataFrame) -> pd.DataFrame:
    """Per game: first and last draw number held, how many are missing, and which.

    Only meaningful for games whose source publishes the number; others are
    reported with `n_numbered = 0` rather than as complete.
    """
    rows = []
    for game, group in frame.groupby("Game"):
        numbered = group["Sorteo"].dropna().astype(int)
        if numbered.empty:
            rows.append({"Game": game, "n_rows": len(group), "n_numbered": 0, "first": None,
                         "last": None, "n_missing": None, "missing": []})
            continue
        first, last = int(numbered.min()), int(numbered.max())
        missing = sorted(set(range(first, last + 1)) - set(numbered))
        rows.append({"Game": game, "n_rows": len(group), "n_numbered": len(numbered), "first": first,
                     "last": last, "n_missing": len(missing), "missing": missing})
    return pd.DataFrame(rows)


def date_gaps(frame: pd.DataFrame, factor: float = 8.0) -> pd.DataFrame:
    """Per game, the stretches with no draw much longer than its usual spacing.

    The draw-number check is blind where a source publishes no number, and a
    history joined from two sources can have a hole between them: twelve
    lotteries have nothing between September 2023 and January 2025.
    """
    rows = []
    for game, group in frame.groupby("Game"):
        dates = group["Date"].sort_values().reset_index(drop=True)
        spacing = dates.diff().dt.days
        usual = max(spacing.median(), 1) if len(dates) > 1 else np.inf
        for i in np.flatnonzero(spacing > factor * usual):
            rows.append({"Game": game, "last_before": dates[i - 1], "first_after": dates[i], "days": int(spacing[i])})
    return pd.DataFrame(rows, columns=["Game", "last_before", "first_after", "days"])


def digit_matrix(frame: pd.DataFrame, game: str) -> np.ndarray:
    """(n_draws, 4) int array of one game's digits, oldest draw first."""
    rows = frame[frame["Game"] == game].sort_values(["Date", "Sorteo"], kind="stable")
    if rows.empty:
        raise ChanceFormatError(f"No rows for {game}.")
    return np.array([[int(c) for c in number] for number in rows["Number"]], dtype=int)


# --- Store ----------------------------------------------------------------------

def append_to_store(raw: pd.DataFrame, store_path: str) -> dict:
    """Validate, then append new rows to the SQLite store, keeping what is stored.

    Validation happens **before** the write, on the incoming rows together with
    what is already stored, so a scrape that would leave the store inconsistent
    (a draw number out of order) writes nothing.
    """
    from core.storage import append_frame, read_frame, table_exists

    raw = to_raw(raw.to_dict("records")) if not raw.empty else raw
    if raw.empty:
        raise ChanceFormatError("Nothing to store.")
    stored = read_frame(store_path, STORE_TABLE) if table_exists(store_path, STORE_TABLE) else empty_raw()
    combined = pd.concat([stored, raw], ignore_index=True).drop_duplicates(list(STORE_KEY), keep="first")
    preprocess_results(combined)
    return append_frame(raw, store_path, STORE_TABLE, STORE_SCHEMA_VERSION, key=list(STORE_KEY),
                        on_duplicate="skip")


def read_store(store_path: str) -> pd.DataFrame:
    from core.storage import read_frame

    return read_frame(store_path, STORE_TABLE, expected_version=STORE_SCHEMA_VERSION)
