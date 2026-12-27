"""Scrape Súper Astro, chance and lottery results into the digit-game contract.

Two sources here, used for different things (the lotteries' official data is in
`loterias.py`):

- **superastro.com.co** (the operator). `historico.php` answers a POST of one
  date (`fecha_sol` / `fecha_luna`) with that day's draw and its official draw
  number, back to December 2010. It is the source of record: deep,
  numbered, and the numbers make gaps visible. One request per date, so a full
  history is ~12,000 requests and is resumable by design — every date asked is
  logged, found or not, and never asked again.
- **lotteryguru.com** (a third party). Paginated HTML from 2025-01-01, ten
  dates per page. The only source found for the chance draws, and for twelve
  lotteries since 2025; where an official source is read (`OFFICIAL_FAMILIES`)
  it is only compared. Its terms (clause 2.10) allow copying to *other websites* only
  with a do-follow backlink, so a published surface built on it must credit it.

Usage:
    python -m lottery.chance.scraper superastro --game luna --start 2004-01-01 --end 2026-12-21
    python -m lottery.chance.scraper lotteryguru --family chontico --pages 1-72
    python -m lottery.chance.scraper loterias
    python -m lottery.chance.scraper status

The parsers do no I/O and raise rather than skip, like `lottery/utils/scraper.py`:
a page that stops matching the markup must fail loudly, not write nothing.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from datetime import date, datetime, timedelta

import pandas as pd
from bs4 import BeautifulSoup

from lottery.chance.common import FAMILIES, GAMES, ChanceFormatError, normalise_sign

DEFAULT_STORE = "exported_data/chance.sqlite"
LOOKUP_TABLE = "chance_lookups"
LOOKUP_SCHEMA_VERSION = "1"

SUPERASTRO_URL = "https://superastro.com.co/historico.php"
SUPERASTRO_FIELDS = {"sol": "fecha_sol", "luna": "fecha_luna"}

# The site refused further pages after about 450 at one every 1.2 seconds.
LOTTERYGURU_DELAY = 6.0
# family -> the slug its Lotteryguru page uses, where it is not the family's own name.
_LOTTERYGURU_SLUGS = {
    "dorado": "el-dorado", "fantastica": "la-fantastica", "pijao_oro": "pijao-de-oro", "saman": "saman-de-la-suerte",
    "paisita_3": "paisita-3",
    **{f"loteria_{name}": f"loteria-de-{name}" for name in ("manizales", "risaralda", "medellin", "bogota", "boyaca",
                                                            "cundinamarca", "santander")},
    **{f"loteria_{name}": f"loteria-del-{name}" for name in ("valle", "cauca", "quindio", "huila", "meta", "tolima")},
    "loteria_cruz_roja": "loteria-de-la-cruz-roja",
}


def _lotteryguru_url(family: str) -> str:
    slug = _LOTTERYGURU_SLUGS.get(family, family)
    return f"https://lotteryguru.com/colombia-lottery-results/co-{slug}/co-{slug}-results-history"


LOTTERYGURU_URLS = {family: _lotteryguru_url(family) for family in FAMILIES}
# Families whose official source is read directly. Lotteryguru's copy is compared
# with it and never stored: stored first, it would make the store keep the row
# without a draw number.
OFFICIAL_FAMILIES = ("astro", "loteria_valle", "loteria_medellin")
# Lotteryguru's per-draw labels, mapped to this project's game keys.
LOTTERYGURU_LABELS = {
    family: {game.removeprefix(family).strip("_").replace("_", " "): game
             for game, spec in GAMES.items() if spec["family"] == family}
    for family in FAMILIES
}

# Draw numbers the operator mistyped, each settled by the draws on either side
# (that week runs 7400, "4701", 7402). Listed, not inferred: a number that is
# merely out of order is reported and left out.
SORTEO_CORRECTIONS = {
    ("astro_luna", "2024-05-25", "4701"): "7401",
    ("astro_luna", "2025-05-07", "7744"): "7748",
    ("astro_luna", "2026-01-09", "7994"): "7995",
    ("astro_luna", "2026-05-07", "8114"): "8113",
    ("astro_sol", "2019-10-07", "5303"): "3503",
    ("astro_sol", "2023-07-29", "4606"): "4604",
    ("astro_sol", "2024-08-03", "9404"): "4904",
    ("astro_sol", "2025-06-26", "5169"): "5170",
}
# A draw filed under the wrong month: 1245 is 2012-02-21, 1247 is 2012-02-23, and
# the operator shows nothing for the 22nd. 2012-01-22 was a Sunday; Sol has none.
DATE_CORRECTIONS = {("astro_sol", "2012-01-22", "1246"): "2012-02-22"}

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; research script)", "Accept-Language": "es-CO,es;q=0.9"}

ENGLISH_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}


class ScrapeError(RuntimeError):
    """A page could not be fetched, or did not look like a results page."""


def _fold_label(text: str) -> str:
    import unicodedata

    decomposed = unicodedata.normalize("NFKD", text)
    return " ".join("".join(c for c in decomposed if not unicodedata.combining(c)).lower().split())


# --- superastro.com.co ------------------------------------------------------------

_SUPERASTRO_ROW = re.compile(
    r"<td><div>(\d{4}-\d\d-\d\d)</div></td>\s*<td><div><b>(\d+)</b></div></td>\s*"
    r"<td>([^<]*)</td>\s*<td>(\d+)</td>")


def parse_superastro_table(html: str) -> list[dict]:
    """Every (date, number, sign, sorteo) row in a historico.php response, in page order."""
    rows = [{"Date": d, "Number": n, "Sign": s.strip(), "Sorteo": k}
            for d, n, s, k in _SUPERASTRO_ROW.findall(html)]
    if not rows:
        raise ScrapeError("No result rows in the superastro.com.co page; the markup has changed.")
    return rows


def parse_superastro_lookup(html: str, day: str, game: str) -> dict | None:
    """The row for `day` in the response to a date lookup, or None if no draw that day.

    The page answers a lookup by filtering the *queried* game's table to that
    date — one row, or an empty table when there was no draw — while the other
    game's table keeps its latest ~50 draws. So an empty queried table is an
    ordinary answer, but the other table being empty too means the markup
    changed, and a queried table holding any other date means the filter did
    not happen; both raise rather than read as "no draw".
    """
    if game not in SUPERASTRO_FIELDS:
        raise ValueError(f"game must be one of {list(SUPERASTRO_FIELDS)}")
    tables = _split_superastro_tables(html)
    other = "luna" if game == "sol" else "sol"
    if not tables[other]:
        raise ScrapeError("Both superastro tables are empty; the markup has changed.")
    table_rows = tables[game]
    if not table_rows:
        return None
    # The operator's table can hold the same draw twice, byte for byte (Luna,
    # 2012-05-06, sorteo 3041). Identical copies are one draw; copies that
    # differ in anything are two claims about one draw and still raise below.
    table_rows = [dict(t) for t in dict.fromkeys(tuple(sorted(r.items())) for r in table_rows)]
    if any(r["Date"] != day for r in table_rows):
        raise ScrapeError(
            f"The {game} table was not filtered to {day} (it holds {len(table_rows)} row(s), "
            f"e.g. {table_rows[0]['Date']}); the lookup form has changed.")
    if len(table_rows) > 1:
        raise ScrapeError(f"The operator lists {len(table_rows)} different {game} draws for {day}: {table_rows}")
    return _superastro_row(table_rows[0], game)


def _superastro_row(row: dict, game: str) -> dict:
    """One published row in the raw contract, with the listed corrections applied."""
    published = (f"astro_{game}", row["Date"], row["Sorteo"])
    return {"Date": DATE_CORRECTIONS.get(published, row["Date"]), "Game": f"astro_{game}",
            "Sorteo": SORTEO_CORRECTIONS.get(published, row["Sorteo"]),
            "Number": row["Number"], "Sign": normalise_sign(row["Sign"]), "Source": "superastro"}


def parse_superastro_latest(html: str) -> tuple[dict[str, list[dict]], list[dict]]:
    """({game: its latest ~50 draws}, [rows not readable]) from the page as it opens.

    One request answers for both games, which is all an update needs. A sign
    this module does not know costs its own row, not the page.
    """
    latest, unreadable = {}, []
    for game, published in _split_superastro_tables(html).items():
        if not published:
            raise ScrapeError(f"The {game} table is empty on the unfiltered page; the markup has changed.")
        rows = []
        for row in [dict(t) for t in dict.fromkeys(tuple(sorted(r.items())) for r in published)]:
            try:
                rows.append(_superastro_row(row, game))
            except ChanceFormatError as error:
                unreadable.append({"Game": f"astro_{game}", "Date": row["Date"], "reason": str(error)})
        latest[game] = rows
    return latest, unreadable


def fetch_superastro_latest(session=None, timeout=30) -> str:
    response = _session(session).get(SUPERASTRO_URL, headers=HEADERS, timeout=timeout)
    if response.status_code != 200:
        raise ScrapeError(f"{SUPERASTRO_URL}: HTTP {response.status_code}")
    response.encoding = "utf-8"
    return response.text


def _split_superastro_tables(html: str) -> dict[str, list[dict]]:
    soup = BeautifulSoup(html, "html.parser")
    panes = {"sol": soup.find(id="home"), "luna": soup.find(id="profile")}
    result = {}
    for game, pane in panes.items():
        if pane is None:
            raise ScrapeError(f"No {game} tab in the superastro.com.co page; the markup has changed.")
        if pane.find("tbody") is None:
            raise ScrapeError(f"The {game} tab has no results table; the markup has changed.")
        result[game] = [{"Date": d, "Number": n, "Sign": s.strip(), "Sorteo": k}
                        for d, n, s, k in _SUPERASTRO_ROW.findall(str(pane))]
    return result


def _session(session):
    """The caller's session, or a new requests one — imported only then, so the
    parsers and the scrape loop stay testable without the network library."""
    if session is not None:
        return session
    import requests

    return requests.Session()


def fetch_superastro_lookup(day: str, game: str, session=None, timeout=30, retries=3, backoff=3.0) -> str:
    session = _session(session)
    last_error = None
    for attempt in range(retries):
        try:
            response = session.post(SUPERASTRO_URL, data={SUPERASTRO_FIELDS[game]: day},
                                    headers=HEADERS, timeout=timeout)
            if response.status_code == 200:
                response.encoding = "utf-8"
                return response.text
            last_error = f"HTTP {response.status_code}"
        except OSError as error:  # requests' exceptions are OSErrors
            last_error = str(error)
        time.sleep(backoff * (attempt + 1))
    raise ScrapeError(f"Could not fetch {game} for {day}: {last_error}")


def scrape_superastro(game: str, start: str, end: str, store_path: str = DEFAULT_STORE,
                      delay: float = 1.0, batch: int = 50, session=None, log=print) -> dict:
    """Look up every date in [start, end] not already asked, appending as it goes.

    Resumable: each date asked is recorded in a lookup log whether or not it
    had a draw, so an interrupted run picks up where it stopped and a day
    without a draw is not asked twice.

    A day whose row does not fit the contract (in practice: a sign spelled in
    a way `common.normalise_sign` does not know, such as the operator's own
    "Acurio", or a draw number out of order) is **not** logged as asked, so the next run asks it again, and
    is returned in `unparsed` with the reason. The run carries on rather than
    stopping hours into a scrape, and the CLI exits non-zero if any remain —
    loud, but at the end instead of in the middle.
    """
    from lottery.chance.processor import append_to_store

    asked = _asked_dates(store_path, f"astro_{game}")
    days = [d for d in _date_range(start, end) if d not in asked]
    log(f"astro_{game}: {len(days)} date(s) to ask ({len(asked)} already asked).")
    found, pending_rows, pending_log, unparsed = 0, [], [], []
    for i, day in enumerate(days, start=1):
        html = fetch_superastro_lookup(day, game, session=session)
        try:
            row = parse_superastro_lookup(html, day, game)
        except ChanceFormatError as error:
            unparsed.append({"Date": day, "reason": str(error).split(". Known")[0]})
            log(f"  {day}: not stored, {unparsed[-1]['reason']}")
        else:
            pending_log.append({"Game": f"astro_{game}", "Date": day, "Found": "1" if row else "0"})
            if row:
                pending_rows.append(row)
                found += 1
        if len(pending_log) >= batch or i == len(days):
            refused = _flush(pending_rows, pending_log, store_path, append_to_store)
            unparsed.extend(refused)
            found -= len(refused)
            log(f"  {i}/{len(days)} asked, {found} draw(s) found, up to {day}")
            pending_rows, pending_log = [], []
        time.sleep(delay)
    if unparsed:
        log(f"astro_{game}: {len(unparsed)} day(s) not stored; fix the contract and re-run to ask them again:")
        for item in unparsed:
            log(f"  {item['Date']}: {item['reason']}")
    return {"asked": len(days), "found": found, "unparsed": unparsed}


def _flush(rows, lookups, store_path, append_to_store) -> list[dict]:
    """Store a batch and log its days; return the days whose row was refused.

    A batch the contract refuses is retried a day at a time, so one mistyped
    draw number costs that day and not the fifty around it.
    """
    from core.storage import append_frame

    refused = []
    try:
        if rows:
            append_to_store(pd.DataFrame(rows), store_path)
    except ChanceFormatError:
        for row in rows:
            try:
                append_to_store(pd.DataFrame([row]), store_path)
            except ChanceFormatError as error:
                refused.append({"Date": row["Date"], "reason": f"sorteo {row['Sorteo']}: {error}"})
    bad_days = {item["Date"] for item in refused}
    lookups = [entry for entry in lookups if entry["Date"] not in bad_days]
    if lookups:
        append_frame(pd.DataFrame(lookups).astype(str).astype(object), store_path, LOOKUP_TABLE, LOOKUP_SCHEMA_VERSION,
                     key=["Game", "Date"], on_duplicate="skip")
    return refused


def _asked_dates(store_path: str, game: str) -> set[str]:
    import os

    from core.storage import read_frame, table_exists

    if not os.path.exists(store_path) or not table_exists(store_path, LOOKUP_TABLE):
        return set()
    log = read_frame(store_path, LOOKUP_TABLE)
    return set(log.loc[log["Game"] == game, "Date"])


def _date_range(start: str, end: str) -> list[str]:
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    if last < first:
        raise ValueError("end is before start")
    return [(first + timedelta(days=i)).isoformat() for i in range((last - first).days + 1)]


# --- lotteryguru.com --------------------------------------------------------------

def _lotteryguru_draws(block, labels, day):
    """(label, digits box, extras box) for each draw in a date block.

    A game drawn once a day has no label, just the digits; one drawn several
    times has a label before each.
    """
    draw_labels = block.select("div.lg-label-withlines")
    if set(labels) == {""}:
        if draw_labels:
            raise ScrapeError(f"A single-draw game with labelled draws on {day}.")
        return [("", block.select_one("div.lg-center-flex"), block.select_one("div.lg-draw-additional"))]
    if not draw_labels:
        raise ScrapeError(f"A date block ({day}) with no draws.")
    draws = []
    for label in draw_labels:
        name = _fold_label(label.get_text())
        if name not in labels:
            raise ScrapeError(f"Unknown draw label {label.get_text().strip()!r} on {day}.")
        draws.append((name, label.find_next_sibling("div", class_="lg-center-flex"),
                      label.find_next_sibling("div", class_="lg-draw-additional")))
    return draws


def parse_lotteryguru_page(html: str, family: str) -> list[dict]:
    """Every draw on one Lotteryguru results-history page, as raw contract rows.

    The page is a list of date blocks (`div.lg-line`); inside one, each draw is
    a label (`div.lg-label-withlines`), the digits (`li.lg-number`) and, for
    Super Astro, the sign (`div.lg-draw-additional`). A label this module does
    not know, or a block with no draws, raises.
    """
    labels = LOTTERYGURU_LABELS[family]
    soup = BeautifulSoup(html, "html.parser")
    # The page also carries a hot/cold-numbers widget built from the same
    # `lg-line` class; those blocks are statistics, not draws.
    blocks = [b for b in soup.select("div.lg-line")
              if b.find_parent(class_="lg-lottery-hot-and-cold-numbers") is None]
    if not blocks:
        raise ScrapeError("No result blocks on the Lotteryguru page; the markup has changed.")
    rows = []
    for block in blocks:
        day = _lotteryguru_date(block)
        for name, numbers_box, extra_box in _lotteryguru_draws(block, labels, day):
            game = labels[name]
            if numbers_box is None:
                raise ScrapeError(f"No digits for {game} on {day}.")
            digits = [li.get_text().strip() for li in numbers_box.select("li.lg-number")]
            if not digits or not all(d.isdigit() and len(d) == 1 for d in digits):
                raise ScrapeError(f"Unreadable digits {digits} for {game} on {day}.")
            sign = serie = ""
            span = extra_box.find("span") if extra_box else None
            if GAMES[game]["has_sign"]:
                if span is None:
                    raise ScrapeError(f"No sign for {game} on {day}.")
                sign = normalise_sign(span.get_text())
            elif GAMES[game]["has_serie"] and span is not None:  # the page omits it now and then
                serie = span.get_text().strip().zfill(3)
            rows.append({"Date": day, "Game": game, "Sorteo": "", "Number": "".join(digits),
                         "Sign": sign, "Serie": serie, "Source": "lotteryguru"})
    return rows


def _lotteryguru_date(block) -> str:
    box = block.select_one("div.lg-date.has-text-right")
    if box is None:
        raise ScrapeError("A result block without a date.")
    text = " ".join(box.get_text().split())
    match = re.fullmatch(r"(\d{1,2}) ([A-Za-z]{3}) (\d{4})", text)
    if not match or match.group(2).lower() not in ENGLISH_MONTHS:
        raise ScrapeError(f"Unreadable date {text!r}.")
    day, month, year = match.groups()
    return date(int(year), ENGLISH_MONTHS[month.lower()], int(day)).isoformat()


class RateLimited(ScrapeError):
    """The site asked for fewer requests. Stop; do not retry around it."""


def lotteryguru_last_page(html: str) -> int:
    match = re.search(r'id="pageInfo"[^>]*lastPage="(\d+)"', html, flags=re.IGNORECASE)
    if not match:
        raise ScrapeError("No pagination info on the Lotteryguru page.")
    return int(match.group(1))


def fetch_lotteryguru_page(family: str, page: int, session=None, timeout=30) -> str:
    session = _session(session)
    url = LOTTERYGURU_URLS[family] + (f"?page={page}" if page > 1 else "")
    response = session.get(url, headers=HEADERS, timeout=timeout)
    # The notice has been seen as a plain page, so the text is checked and not only the status.
    if response.status_code == 429 or "exceeded the request rate limit" in response.text[:500]:
        raise RateLimited(f"Lotteryguru is limiting requests (page {page} of {family}). Wait before asking again, "
                          f"then resume with --pages {page}-N, or ask them for API access.")
    if response.status_code != 200:
        raise ScrapeError(f"{url}: HTTP {response.status_code}")
    response.encoding = "utf-8"
    return response.text


def scrape_lotteryguru(family: str, pages=None, store_path: str = DEFAULT_STORE, delay: float = LOTTERYGURU_DELAY,
                       session=None, log=print) -> dict:
    """Fetch pages (all of them by default) and store them, or only compare.

    Where the official source is read directly (`OFFICIAL_FAMILIES`), a third
    party's copy is a cross-check and is never written: rows that *disagree* are reported, because
    a third party contradicting the operator is a finding.

    If a page fails half way, for any reason, what was read is stored and the
    error is raised with the page to resume from, so the pages already served
    are not asked again. A failed page ends the run: nothing is retried.
    """
    first = fetch_lotteryguru_page(family, 1, session=session)
    pages = pages or range(1, lotteryguru_last_page(first) + 1)
    rows, failure = [], None
    for page in pages:
        if page != 1:
            time.sleep(delay)
        try:
            html = first if page == 1 else fetch_lotteryguru_page(family, page, session=session)
            rows.extend(parse_lotteryguru_page(html, family))
        except Exception as exc:  # kept only until the pages before it are stored
            exc.add_note(f"Stopped at page {page} of {family}; resume with --pages {page}-N.")
            failure = exc
            break
    if failure and not rows:
        raise failure
    result = _keep_lotteryguru(pd.DataFrame(rows).drop_duplicates(), family, store_path, log)
    if failure:
        raise failure
    return result


def _keep_lotteryguru(frame: pd.DataFrame, family: str, store_path: str, log) -> dict:
    """Compare with what is stored, then store what no official source covers."""
    from lottery.chance.processor import append_to_store

    disagreements = cross_check(frame, store_path)
    if not disagreements.empty:
        log(f"{len(disagreements)} row(s) disagree with the stored source; not stored:")
        log(disagreements.to_string(index=False))
        bad = set(zip(disagreements["Game"], disagreements["Date"], strict=True))
        frame = frame[[(g, d) not in bad for g, d in zip(frame["Game"], frame["Date"], strict=True)]]
    if family in OFFICIAL_FAMILIES:
        matched = len(frame) - len(_unmatched(frame, store_path))
        log(f"{family}: {matched} row(s) agree with the official source, {len(disagreements)} disagree, "
            f"{len(frame) - matched} not stored yet to compare. Cross-check only; nothing written.")
        return {"parsed": len(frame), "disagreements": len(disagreements), "matched": matched}
    info = append_to_store(frame, store_path)
    log(f"{family}: {len(frame)} row(s) read; store now {info.get('n_rows')} rows.")
    return {"parsed": len(frame), "disagreements": len(disagreements)}


def _unmatched(frame: pd.DataFrame, store_path: str) -> pd.DataFrame:
    """Rows whose (Game, Date) the store does not hold."""
    import os

    from core.storage import table_exists
    from lottery.chance.processor import STORE_TABLE, read_store

    if not os.path.exists(store_path) or not table_exists(store_path, STORE_TABLE):
        return frame
    stored = set(read_store(store_path)[["Game", "Date"]].itertuples(index=False, name=None))
    return frame[[key not in stored for key in zip(frame["Game"], frame["Date"], strict=True)]]


def cross_check(frame: pd.DataFrame, store_path: str) -> pd.DataFrame:
    """Rows whose (Game, Date) is stored with a different number or sign."""
    import os

    from core.storage import table_exists
    from lottery.chance.processor import STORE_TABLE, read_store

    if not os.path.exists(store_path) or not table_exists(store_path, STORE_TABLE):
        return frame.iloc[0:0]
    stored = read_store(store_path)
    merged = frame.merge(stored, on=["Game", "Date"], suffixes=("", "_stored"))
    published = [c for c in ("Number", "Sign", "Serie") if c in frame.columns]
    differs = (merged[published].to_numpy() != merged[[f"{c}_stored" for c in published]].to_numpy()).any(axis=1)
    return merged.loc[differs, ["Game", "Date", *published, "Source",
                                *[f"{c}_stored" for c in published], "Source_stored"]]


# --- CLI --------------------------------------------------------------------------

def _pages(spec: str) -> list[int]:
    if "-" in spec:
        a, b = spec.split("-", 1)
        return list(range(int(a), int(b) + 1))
    return [int(p) for p in spec.split(",")]


def status(store_path: str = DEFAULT_STORE) -> pd.DataFrame:
    """Per game: rows, date span, sources, and draw-number gaps."""
    from lottery.chance.processor import preprocess_results, read_store, sorteo_gaps

    raw = read_store(store_path)
    out = []
    for game, rows in raw.groupby("Game"):
        tidy = preprocess_results(rows)
        gaps = sorteo_gaps(tidy).iloc[0]
        out.append({"Game": game, "rows": len(tidy), "with_quinta": int((tidy["Quinta"] != "").sum()),
                    "from": tidy["Date"].min().date(), "to": tidy["Date"].max().date(),
                    "sources": ",".join(sorted(tidy["Source"].unique())),
                    "sorteo_first": gaps["first"], "sorteo_last": gaps["last"],
                    "sorteo_missing": gaps["n_missing"]})
    return pd.DataFrame(out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--store", default=DEFAULT_STORE)
    sub = parser.add_subparsers(dest="command", required=True)

    sa = sub.add_parser("superastro", help="official per-date lookup (deep, numbered)")
    sa.add_argument("--game", choices=list(SUPERASTRO_FIELDS), required=True)
    sa.add_argument("--start", required=True)
    sa.add_argument("--end", default=(datetime.now().date() - timedelta(days=1)).isoformat())
    sa.add_argument("--delay", type=float, default=1.0)

    lg = sub.add_parser("lotteryguru", help="third-party paginated history (from 2025)")
    lg.add_argument("--family", choices=sorted(LOTTERYGURU_URLS), required=True)
    lg.add_argument("--pages", default=None, help="e.g. 1-72; all pages by default")
    lg.add_argument("--dry-run", action="store_true", help="print parsed rows, write nothing")

    sub.add_parser("loterias", help="the lotteries' open data and official pages (from 2007 at the deepest)")

    sub.add_parser("status", help="what the store holds, with draw-number gaps")

    args = parser.parse_args(argv)
    if args.command == "superastro":
        result = scrape_superastro(args.game, args.start, args.end, args.store, delay=args.delay)
        return 1 if result["unparsed"] else 0
    elif args.command == "lotteryguru":
        pages = _pages(args.pages) if args.pages else None
        if args.dry_run:
            for page in pages or [1]:
                for row in parse_lotteryguru_page(fetch_lotteryguru_page(args.family, page), args.family):
                    print(row)
            return 0
        scrape_lotteryguru(args.family, pages, args.store)
    elif args.command == "loterias":
        from lottery.chance.loterias import import_lotteries

        import_lotteries(args.store)
    else:
        print(status(args.store).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
