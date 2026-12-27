"""The fourteen lotteries' top prize, from official open data.

A lottery's four-digit number is also what a chance ticket can be played on
("chance con la Lotería del Valle"), which is why these live beside the digit
games. Three sources, each a single request:

- **Lotería del Valle**, the table its own results page loads: every draw since
  June 2023, with draw number and real date.
- **Lotería de Medellín** on datos.gov.co (4w3i-wxax): every draw since 2007.
- **Coljuegos** on datos.gov.co (i3kx-3zps, CC BY-SA 4.0): the fourteen
  lotteries, January 2020 to September 2023.

**Coljuegos' date is when the result was reported, not when it was drawn.**
Against the two official sources its numbers and series agree on every shared
draw, and its dates run one to ten days late. So its rows are ordered by draw
number, may share a date, and are used only for draws no official source holds.

Coljuegos also stores numbers as numbers: "0596" arrives as "596", and is padded
back. Its secondary prizes ("secos") are not read: one prize of
Quindío's draw 2808 (May 2022) is entered 170 times, once per series, which is
enough to make a fair machine fail a uniformity test.

Extraordinary draws have their own numbering (1, 2, 3...) and machine schedule,
and are left out, by name.
"""

from __future__ import annotations

from bisect import bisect_right
from datetime import date

import pandas as pd

from lottery.chance.common import N_DIGITS
from lottery.chance.scraper import DEFAULT_STORE, HEADERS, ScrapeError, _session

VALLE_URL = "https://loteriadelvalle.com/resultado_v2/controladores/revisar_controlador.php"
OPEN_DATA_URL = "https://www.datos.gov.co/resource/{dataset}.json"
MEDELLIN_DATASET, COLJUEGOS_DATASET = "4w3i-wxax", "i3kx-3zps"
OPEN_DATA_LIMIT = 50_000

COLJUEGOS_NAMES = {
    "Loteria del Valle": "loteria_valle", "Loteria del Cauca": "loteria_cauca",
    "Loteria de Manizales": "loteria_manizales", "Loteria del Quindio": "loteria_quindio",
    "Loteria del Risaralda": "loteria_risaralda", "Loteria de Medellin": "loteria_medellin",
    "Loteria de Bogota": "loteria_bogota", "Loteria de Boyaca": "loteria_boyaca",
    "Loteria de Cundinamarca": "loteria_cundinamarca", "Loteria de la Cruz Roja": "loteria_cruz_roja",
    "Loteria Santander": "loteria_santander", "Loteria del Huila": "loteria_huila",
    "Loteria del Meta": "loteria_meta", "Loteria del Tolima": "loteria_tolima",
}
# Not one of the fourteen: joint and extraordinary draws, sold separately.
COLJUEGOS_IGNORED = ("Sorteo Extra de Colombia", "Sorteo Extraordinario - Asociado")
FIRST_ORDINARY_SORTEO = 1000


def parse_valle(records: list[dict]) -> list[dict]:
    if not records:
        raise ScrapeError("Lotería del Valle returned no draws; its results page has changed.")
    return [_row(r["fecha"][:10], "loteria_valle", r["sorteo"], r["mayor"]["resultado"], r["mayor"]["serie"],
                 "loteria_valle") for r in records]


def parse_medellin(records: list[dict]) -> list[dict]:
    if not records:
        raise ScrapeError("The Medellín dataset came back empty.")
    return [_row(r["fecha"][:10], "loteria_medellin", r["sorteo"], r["n_mero"], r["serie"], "datos_medellin")
            for r in records]


def parse_coljuegos(records: list[dict]) -> list[dict]:
    if not records:
        raise ScrapeError("The Coljuegos dataset came back empty.")
    rows = []
    for r in records:
        name = r["loter_a"]
        if name in COLJUEGOS_IGNORED:
            continue
        if name not in COLJUEGOS_NAMES:
            raise ScrapeError(f"Unknown lottery {name!r} in the Coljuegos dataset.")
        day, month, year = map(int, r["fecha_del_sorteo"].split("/"))
        rows.append(_row(date(year, month, day).isoformat(), COLJUEGOS_NAMES[name], r["n_mero_del_sorteo"],
                         r["numero_billete_ganador"], r["numero_serie_ganadora"], "coljuegos"))
    return rows


def _row(day, game, sorteo, number, serie, source) -> dict:
    return {"Date": day, "Game": game, "Sorteo": str(int(sorteo)), "Number": str(number).strip().zfill(N_DIGITS),
            "Sign": "", "Serie": str(serie).strip().zfill(3), "Source": source}


def combine(official: list[dict], reported: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(rows to store, rows refused with a reason), official sources first.

    A reported row is dropped silently only where an official source holds the
    same draw. Anything else left out is returned with its reason.
    """
    held = {(r["Game"], r["Sorteo"]) for r in official}
    rows = official + [r for r in reported if (r["Game"], r["Sorteo"]) not in held]
    kept, refused = [], []
    for row in rows:
        if int(row["Sorteo"]) < FIRST_ORDINARY_SORTEO:
            refused.append({**row, "reason": "extraordinary draw"})
        elif len(row["Number"]) != N_DIGITS:
            refused.append({**row, "reason": "not four digits"})
        else:
            kept.append(row)
    by_game: dict[str, list[dict]] = {}
    for row in kept:
        by_game.setdefault(row["Game"], []).append(row)
    ordered = []
    for group in by_game.values():
        group.sort(key=lambda r: int(r["Sorteo"]))
        in_order = _longest_in_date_order([r["Date"] for r in group])
        ordered += [r for i, r in enumerate(group) if i in in_order]
        refused += [{**r, "reason": "date out of order"} for i, r in enumerate(group) if i not in in_order]
    return pd.DataFrame(ordered), pd.DataFrame(refused)


def _longest_in_date_order(dates: list[str]) -> set[int]:
    """Indices of the longest non-decreasing run through `dates`: the fewest rows left out."""
    tails, tail_index, previous = [], [], []
    for i, day in enumerate(dates):
        k = bisect_right(tails, day)
        previous.append(tail_index[k - 1] if k else None)
        if k == len(tails):
            tails.append(day)
            tail_index.append(i)
        else:
            tails[k], tail_index[k] = day, i
    keep, i = set(), tail_index[-1] if tail_index else None
    while i is not None:
        keep.add(i)
        i = previous[i]
    return keep


def _json(response, url) -> list[dict]:
    if response.status_code != 200:
        raise ScrapeError(f"{url}: HTTP {response.status_code}")
    return response.json()


def fetch_open_data(dataset: str, session, **query) -> list[dict]:
    url = OPEN_DATA_URL.format(dataset=dataset)
    params = {"$limit": OPEN_DATA_LIMIT, **{f"${k}": v for k, v in query.items()}}
    records = _json(session.get(url, params=params, headers=HEADERS, timeout=90), url)
    if len(records) == OPEN_DATA_LIMIT:
        raise ScrapeError(f"{dataset} filled the {OPEN_DATA_LIMIT}-row limit, so some rows were not returned.")
    return records


def fetch_valle(session, since: str | None = None) -> list[dict]:
    """Every draw; the endpoint takes no date, so `since` changes nothing."""
    return parse_valle(_json(session.post(VALLE_URL, data={"datos": "tabla_normal"}, headers=HEADERS, timeout=90),
                             VALLE_URL))


def fetch_medellin(session, since: str | None = None) -> list[dict]:
    """Every draw, or those from the ISO date `since` on: a short answer where the full one can time out."""
    query = {"where": f"fecha >= '{since}'"} if since else {}
    return parse_medellin(fetch_open_data(MEDELLIN_DATASET, session, **query))


def import_lotteries(store_path: str = DEFAULT_STORE, session=None, log=print) -> dict:
    """Fetch the three sources and append what is not stored yet."""
    from lottery.chance.processor import append_to_store

    session = _session(session)
    official = fetch_valle(session) + fetch_medellin(session)
    reported = parse_coljuegos(fetch_open_data(COLJUEGOS_DATASET, session, where="tipo_de_premio='Mayor'"))
    disagreements = _disagreements(official, reported)
    if disagreements:
        log(f"{len(disagreements)} draw(s) where Coljuegos and the official source differ: {disagreements[:5]}")
    rows, refused = combine(official, reported)
    append_to_store(rows, store_path)
    log(f"lotteries: {len(rows)} draw(s) read, {len(refused)} left out.")
    if len(refused):
        log(refused[["Game", "Date", "Sorteo", "Number", "reason"]].to_string(index=False))
    return {"rows": len(rows), "refused": len(refused), "disagreements": len(disagreements)}


def _disagreements(official, reported) -> list[tuple]:
    truth = {(r["Game"], r["Sorteo"]): (r["Number"], r["Serie"]) for r in official}
    return [(r["Game"], r["Sorteo"], r["Number"], truth[(r["Game"], r["Sorteo"])][0]) for r in reported
            if (r["Game"], r["Sorteo"]) in truth and truth[(r["Game"], r["Sorteo"])] != (r["Number"], r["Serie"])]
