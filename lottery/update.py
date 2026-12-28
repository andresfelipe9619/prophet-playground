"""Bring every lottery history up to date: fetch only the draws not stored yet.

    python -m lottery.update                       # Baloto, Súper Astro, the lotteries, chance
    python -m lottery.update --only baloto,astro   # some of them

Meant to be run daily, by hand or from cron. It extends histories that exist;
it does not start one (each scraper's own command does that, and the SKIP line
names it). Each source is one step, reported as OK, SKIP or FAIL, and the exit
code is 1 if any step failed: a source that breaks does not stop the others, and
does not pass for a quiet day either.

What keeps an update from damaging a history:

- **Nothing is stored until the new draws meet the stored ones.** Lotteryguru
  lists newest first, so storing half an update would leave a hole behind the
  newest draws, and the next run would start from them and never see it.
- **A stored draw is never changed.** If a source now shows another result for
  it, the step fails and names the draw, for a person to settle.
- **Silence is checked.** A page whose results stopped still parses. The last
  step fails when a game has gone much longer than usual without a draw.
"""

from __future__ import annotations

import argparse
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from lottery.chance import loterias
from lottery.chance import scraper as chance
from lottery.chance.common import GAMES, N_DIGITS
from lottery.models.common import DEFAULT_DATA_PATH

OK, SKIP, FAIL = "OK", "SKIP", "FAIL"
SOURCES = ("baloto", "astro", "loterias", "chance")

# The lotteries draw weekly; six days, because a holiday moves a draw to the next day.
LOTTERY_SPACING_DAYS = 6
# How long without a draw is suspicious: three times the usual spacing, and never
# under four days, because no game draws on some holidays.
STALE_FACTOR, STALE_MIN_DAYS = 3.0, 4
BALOTO_STALE_DAYS = 7
# Medellín's open data is published a couple of months behind the draws.
SLOW_SOURCES = {"loteria_medellin": 120}


@dataclass
class Step:
    name: str
    status: str
    detail: str
    added: int = 0


# --- Baloto -----------------------------------------------------------------------

def update_baloto(csv_path: str, today: date, session=None, store_path: str | None = None) -> Step:
    """Merge this year's results page (and last year's, across New Year) into the CSV.

    `store_path` is the optional SQLite copy (`scripts/store_sync.py`); it is
    refreshed only if it exists.
    """
    from lottery.utils import scraper
    from lottery.utils.processor import format_violations, import_csv, preprocess_draws

    if not os.path.exists(csv_path):
        return Step("Baloto", SKIP, f"no history at {csv_path}; start one with "
                                    "`python -m lottery.utils.scraper --years 2017-2026`")
    stored = pd.read_csv(csv_path)
    stored_day = pd.to_datetime(stored["Date"], dayfirst=True)
    # The same draw on two years' pages is one draw; two results for one date are not.
    published = scraper.scrape_years(range(stored_day.max().year, today.year + 1), session=session).drop_duplicates()
    if published["Date"].duplicated().any():
        raise scraper.ScrapeError("The Baloto page gives a date two results: "
                                  f"{published.loc[published['Date'].duplicated(), 'Date'].tolist()}")
    day = pd.to_datetime(published["Date"], dayfirst=True)

    held = dict(zip(stored_day, stored["Ball"], strict=True))
    differ = [f"{d:%Y-%m-%d} (stored {held[d]}, page {ball})"
              for d, ball in zip(day, published["Ball"], strict=True) if d in held and held[d] != ball]
    # Every date the file lacks, not only the later ones, so a hole is filled too.
    new = published[~day.isin(set(stored_day))]
    if len(new):
        _, balls = preprocess_draws(new, validate=False)
        impossible = format_violations(balls)
        if impossible.any():
            raise scraper.ScrapeError("Results today's Baloto cannot produce, so nothing was written: "
                                      f"{new.loc[impossible.to_numpy(), ['Date', 'Ball']].to_dict('records')}")
        scraper.merge_into(new, csv_path)
    if store_path and os.path.exists(store_path):
        import_csv(csv_path, store_path)

    latest = max(stored_day.max(), day.max()).date()
    detail = f"{len(new)} new, to {latest}"
    if differ:
        return Step("Baloto", FAIL, f"{detail}; the page disagrees with stored draws, kept as stored: "
                                    f"{'; '.join(differ)}", len(new))
    if (today - latest).days > BALOTO_STALE_DAYS:
        return Step("Baloto", FAIL, f"{detail}; no draw in {(today - latest).days} days, so the source has "
                                    "probably stopped", len(new))
    return Step("Baloto", OK, detail, len(new))


# --- the digit games ----------------------------------------------------------------

def _last_dates(store_path: str) -> dict[str, str]:
    """The newest stored date of each game (ISO text, which orders as dates do)."""
    from core.storage import table_exists
    from lottery.chance.processor import STORE_TABLE, read_store

    if not os.path.exists(store_path) or not table_exists(store_path, STORE_TABLE):
        return {}
    return read_store(store_path).groupby("Game")["Date"].max().to_dict()


def contradictions(frame: pd.DataFrame, store_path: str) -> list[str]:
    """Draws the source now shows with another result than the stored one.

    La Quinta or a series missing on one side is an omission, not another result:
    the source prints them for some draws and not for others.
    """
    found = []
    for row in chance.cross_check(frame, store_path).to_dict("records"):
        number, stored = row["Number"], row["Number_stored"]
        quinta, stored_quinta = number[N_DIGITS:], stored[N_DIGITS:]
        serie, stored_serie = row.get("Serie", ""), row.get("Serie_stored", "")
        if (number[:N_DIGITS] != stored[:N_DIGITS] or row["Sign"] != row["Sign_stored"]
                or (quinta and stored_quinta and quinta != stored_quinta)
                or (serie and stored_serie and serie != stored_serie)):
            found.append(f"{row['Game']} {row['Date']} (stored {stored} {stored_serie or row['Sign_stored']}, "
                         f"page {number} {serie or row['Sign']})".replace(" ,", ",").replace(" )", ")"))
    return found


def _store_new(name: str, rows: list[dict], store_path: str, problems: list[str] | None = None) -> Step:
    """Append the rows whose draw is not stored, and turn anything odd into a FAIL."""
    from lottery.chance.processor import append_to_store

    frame = pd.DataFrame(rows).drop_duplicates()
    problems = list(problems or [])
    differ = contradictions(frame, store_path)
    if differ:
        problems.append(f"disagrees with stored draws, kept as stored: {'; '.join(differ)}")
    new = chance._unmatched(frame, store_path).sort_values("Date")
    refused = chance._flush(new.to_dict("records"), [], store_path, append_to_store)
    problems += [f"not stored, {item['Date']}: {item['reason']}" for item in refused]
    added = len(new) - len(refused)
    detail = "; ".join([f"{added} new, to {frame['Date'].max()}", *problems])
    return Step(name, FAIL if problems else OK, detail, added)


def update_astro(store_path: str, last: dict[str, str], session=None, delay: float = 1.0) -> list[Step]:
    """Both games from the operator's own page: one request, the latest fifty draws of each.

    After a longer absence the days before those fifty are looked up one by one.
    """
    if not any(f"astro_{game}" in last for game in chance.SUPERASTRO_FIELDS):
        return [Step("Súper Astro", SKIP, "no history stored; start one with `python -m "
                                          "lottery.chance.scraper superastro --game luna --start 2010-12-01`")]
    session = chance._session(session)
    latest, unreadable = chance.parse_superastro_latest(chance.fetch_superastro_latest(session))
    steps = []
    for game, rows in latest.items():
        key = f"astro_{game}"
        if key not in last:
            steps.append(Step(GAMES[key]["label"], SKIP, "no history stored"))
            continue
        problems = [f"unreadable, {item['Date']}: {item['reason']}" for item in unreadable
                    if item["Game"] == key and item["Date"] > last[key]]
        oldest, earlier = min(row["Date"] for row in rows), 0
        if oldest > last[key]:
            start = date.fromisoformat(last[key]) + timedelta(days=1)
            end = date.fromisoformat(oldest) - timedelta(days=1)
            if start <= end:
                result = chance.scrape_superastro(game, start.isoformat(), end.isoformat(), store_path, delay=delay,
                                                  session=session)
                earlier = result["found"]
                problems += [f"not stored, {item['Date']}: {item['reason']}" for item in result["unparsed"]]
        step = _store_new(GAMES[key]["label"], rows, store_path, problems)
        steps.append(Step(step.name, step.status, step.detail + (f" (and {earlier} older)" if earlier else ""),
                          step.added + earlier))
    return steps


def update_official_lottery(game: str, fetch: Callable, store_path: str, last: dict[str, str], session=None) -> Step:
    """Valle or Medellín, whose own source answers in one request.

    The last stored draw is asked for again, so an empty answer is a fault and
    never "nothing new".
    """
    name = GAMES[game]["label"]
    if game not in last:
        return Step(name, SKIP, "no history stored; start one with `python -m lottery.chance.scraper loterias`")
    rows, refused = loterias.combine(fetch(chance._session(session), last[game]), [])
    problems = [f"left out, {row['Date']}: {row['reason']}" for row in refused.to_dict("records")
                if row["Date"] > last[game]]
    return _store_new(name, rows.to_dict("records"), store_path, problems)


def update_lotteryguru(family: str, store_path: str, last: dict[str, str], today: date, session=None,
                       pause: Callable[[], None] = lambda: None) -> Step:
    """Read pages from the newest until one reaches past the last stored day, then store them all.

    The last stored day is read again whole, because an evening draw may not
    have been out yet when its midday one was stored.
    """
    games = [game for game, spec in GAMES.items() if spec["family"] == family]
    name = GAMES[games[0]]["label"] if len(games) == 1 else GAMES[games[0]]["label"].rsplit(" ", 1)[0]
    stored = [last[game] for game in games if game in last]
    if not stored:
        return Step(name, SKIP, f"no history stored; start one with `python -m lottery.chance.scraper lotteryguru "
                                f"--family {family}`")
    since = max(stored)
    if GAMES[games[0]]["kind"] == "loteria" and (today - date.fromisoformat(since)).days < LOTTERY_SPACING_DAYS:
        return Step(name, SKIP, f"last draw {since}; the next weekly one is not due")

    rows, page, n_pages = [], 1, 1
    while page <= n_pages:
        pause()
        html = chance.fetch_lotteryguru_page(family, page, session=session)
        if page == 1:
            n_pages = chance.lotteryguru_last_page(html)
        rows += chance.parse_lotteryguru_page(html, family)
        if min(row["Date"] for row in rows) < since:
            return _store_new(name, rows, store_path)
        page += 1
    raise chance.ScrapeError(f"{family}: {n_pages} page(s) read without reaching {since}, the last stored day. "
                             "Nothing was stored.")


def _pauser(delay: float) -> Callable[[], None]:
    """Wait `delay` seconds before every request but the first, across families."""
    started = False

    def pause():
        nonlocal started
        if started:
            time.sleep(delay)
        started = True

    return pause


def update_chance_pages(families: list[str], store_path: str, last: dict[str, str], today: date, session=None,
                        delay: float = chance.LOTTERYGURU_DELAY) -> list[Step]:
    """Every Lotteryguru family, stopping for the day the moment the site says so."""
    steps, session, pause = [], chance._session(session), _pauser(delay)
    for i, family in enumerate(families):
        try:
            steps.append(update_lotteryguru(family, store_path, last, today, session, pause))
        except chance.RateLimited as exc:
            steps.append(Step(family, FAIL, str(exc)))
            if families[i + 1:]:
                steps.append(Step("Lotteryguru", SKIP, "not asked after the limit notice: "
                                                       f"{', '.join(families[i + 1:])}"))
            break
        except Exception as exc:  # one family's failure is its own, and becomes the exit code
            steps.append(Step(family, FAIL, f"{type(exc).__name__}: {exc}"))
    return steps


def stale_games(frame: pd.DataFrame, today: date) -> list[str]:
    """Games that have gone much longer than usual without a draw."""
    late = []
    for game, rows in frame.groupby("Game"):
        # Coljuegos dates are report dates, and a joined history has holes: the recent median ignores both.
        days = pd.to_datetime(rows["Date"]).sort_values()
        usual = days.tail(30).diff().dt.days.median() if len(days) > 1 else LOTTERY_SPACING_DAYS
        limit = SLOW_SOURCES.get(game, max(STALE_MIN_DAYS, STALE_FACTOR * usual))
        age = (today - days.iloc[-1].date()).days
        if age > limit:
            late.append(f"{GAMES[game]['label']} (last {days.iloc[-1]:%Y-%m-%d}, {age} days ago)")
    return late


def check_freshness(store_path: str, sources, today: date) -> Step:
    from lottery.chance.processor import read_store

    kinds = {"astro": "astro", "loteria": "loterias", "chance": "chance"}
    frame = read_store(store_path)
    frame = frame[[kinds[GAMES[game]["kind"]] in sources for game in frame["Game"]]]
    late = stale_games(frame, today)
    if late:
        return Step("freshness", FAIL, f"no recent draw for {'; '.join(late)}")
    return Step("freshness", OK, f"{frame['Game'].nunique()} game(s) with recent draws")


# --- the run ------------------------------------------------------------------------

def _guarded(name: str, function: Callable, *args, **kwargs) -> list[Step]:
    """Run one step; an exception is that step's FAIL, never the whole run's."""
    try:
        result = function(*args, **kwargs)
    except Exception as exc:  # reported, and turned into the exit code
        return [Step(name, FAIL, f"{type(exc).__name__}: {exc}")]
    return result if isinstance(result, list) else [result]


def run(sources=SOURCES, csv_path: str = DEFAULT_DATA_PATH, store_path: str = chance.DEFAULT_STORE,
        baloto_store: str | None = None, today: date | None = None, session=None,
        delay: float = chance.LOTTERYGURU_DELAY, log=print) -> list[Step]:
    """Update the requested sources in turn; every step is returned and logged as it finishes."""
    today = today or date.today()
    steps: list[Step] = []

    def report(new_steps):
        steps.extend(new_steps)
        for step in new_steps:
            log(f"{step.status:4}  {step.name}: {step.detail}")

    if "baloto" in sources:
        report(_guarded("Baloto", update_baloto, csv_path, today, session, baloto_store))
    digit_sources = [source for source in sources if source != "baloto"]
    if not digit_sources:
        return steps

    last = _last_dates(store_path)
    if "astro" in sources:
        report(_guarded("Súper Astro", update_astro, store_path, last, session))
    if "loterias" in sources:
        for game, fetch in (("loteria_valle", loterias.fetch_valle), ("loteria_medellin", loterias.fetch_medellin)):
            report(_guarded(GAMES[game]["label"], update_official_lottery, game, fetch, store_path, last, session))
    wanted = {kind for kind, source in (("chance", "chance"), ("loteria", "loterias")) if source in sources}
    families = list(dict.fromkeys(spec["family"] for spec in GAMES.values()
                                  if spec["kind"] in wanted and spec["family"] not in chance.OFFICIAL_FAMILIES))
    if families:
        report(update_chance_pages(families, store_path, last, today, session, delay))
    if last:
        report(_guarded("freshness", check_freshness, store_path, sources, today))
    return steps


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", default=",".join(SOURCES), help=f"comma-separated: {', '.join(SOURCES)}")
    parser.add_argument("--baloto-csv", default=DEFAULT_DATA_PATH)
    parser.add_argument("--baloto-store", default=os.path.join("exported_data", "draws.sqlite"),
                        help="SQLite copy of the Baloto CSV, refreshed only if it exists")
    parser.add_argument("--store", default=chance.DEFAULT_STORE, help="the digit games' store")
    args = parser.parse_args(argv)
    sources = [source.strip() for source in args.only.split(",")]
    unknown = sorted(set(sources) - set(SOURCES))
    if unknown:
        parser.error(f"unknown source(s) {unknown}; choose from {', '.join(SOURCES)}")

    steps = run(sources, args.baloto_csv, args.store, args.baloto_store)
    failed = [step.name for step in steps if step.status == FAIL]
    print(f"\n{sum(step.added for step in steps)} new draw(s)."
          + (f" {len(failed)} step(s) failed: {', '.join(failed)}." if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
