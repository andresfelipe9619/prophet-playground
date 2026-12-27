"""The daily update: only new draws, no hole left behind, no stored draw changed, no silent source.

Every page here is built in the markup the scrapers' own fixtures pin, and no
test touches the network: a session is a function from URL to page.
"""

from datetime import date, timedelta

import pandas as pd
import pytest

from lottery import update
from lottery.chance import loterias, scraper
from lottery.chance.processor import append_to_store, read_store
from lottery.utils import scraper as baloto_scraper
from tests.test_lottery_scraper import page as baloto_page
from tests.test_lottery_scraper import row as baloto_row

TODAY = date(2026, 12, 27)
quiet = {"log": lambda message: None}


class Session:
    """Answers each URL through `reply(url)`, which returns text, (status, text) or an exception."""

    def __init__(self, reply):
        self.reply, self.asked = reply, []

    def get(self, url, **kwargs):
        self.asked.append(url)
        answer = self.reply(url)
        if isinstance(answer, Exception):
            raise answer
        status, text = answer if isinstance(answer, tuple) else (200, answer)
        return type("R", (), {"status_code": status, "text": text})()

    def post(self, url, data=None, **kwargs):
        return self.get(f"{url}#{sorted((data or {}).items())}")


def lg_page(blocks, last_page):
    """A Lotteryguru page: [(iso day, [(label, number), ...]), ...]; label None for a single-draw game."""
    html = [f'<html><body><div id="pageInfo" lastpage="{last_page}"></div>']
    for iso, draws in blocks:
        day = date.fromisoformat(iso)
        html.append('<div class="lg-line"><div class="lg-date has-text-right">'
                    f"<strong>{day.day} {day:%b}</strong> {day.year}</div>")
        for label, number in draws:
            if label:
                html.append(f'<div class="lg-label lg-label-withlines">{label}</div>')
            digits = "".join(f'<li class="lg-number">{c}</li>' for c in number)
            html.append(f'<div class="lg-center-flex"><ul>{digits}</ul></div><div class="lg-draw-additional"></div>')
        html.append("</div>")
    return "".join(html) + "</body></html>"


def astro_page(sol, luna):
    def pane(name, rows):
        body = "".join(f"<tr><td><div>{d}</div></td><td><div><b>{n}</b></div></td><td>{s}</td><td>{k}</td></tr>"
                       for d, n, s, k in rows)
        return f'<div id="{name}"><table><tbody>{body}</tbody></table></div>'
    return f"<html><body>{pane('home', sol)}{pane('profile', luna)}</body></html>"


def stored(path, rows):
    append_to_store(pd.DataFrame([{"Sorteo": "", "Sign": "", "Source": "lotteryguru", **r} for r in rows]), path)


def numbers(path, game):
    rows = read_store(path)
    return rows[rows["Game"] == game].sort_values("Date").set_index("Date")["Number"].to_dict()


@pytest.fixture
def store(tmp_path):
    return str(tmp_path / "chance.sqlite")


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(update.time, "sleep", lambda seconds: None)


# --- Lotteryguru ------------------------------------------------------------------

def pijao(day, number="1234"):
    return {"Date": day, "Game": "pijao_oro", "Number": number}


def pijao_pages(url):
    """Three pages of two days each, newest first: 26-25, 24-23, 22-21 December."""
    n = int(url.split("page=")[1]) if "page=" in url else 1
    newest = date(2026, 12, 26) - timedelta(days=2 * (n - 1))
    return lg_page([((newest - timedelta(days=i)).isoformat(), [(None, f"{newest.day - i:04d}")]) for i in (0, 1)], 3)


def test_only_the_pages_up_to_the_last_stored_day_are_asked_for(store):
    stored(store, [pijao("2026-12-24", "0024")])
    session = Session(pijao_pages)
    step = update.update_lotteryguru("pijao_oro", store, update._last_dates(store), TODAY, session)
    assert (step.status, step.added, len(session.asked)) == (update.OK, 3, 2)
    assert list(numbers(store, "pijao_oro")) == ["2026-12-23", "2026-12-24", "2026-12-25", "2026-12-26"]


@pytest.mark.parametrize("failure", [(500, ""), (200, "<html></html>"), ConnectionError("reset")])
def test_an_update_cut_short_stores_nothing_because_the_hole_would_never_be_seen(store, failure):
    """Newest first: keeping page 1 alone would make 26 December the next run's starting point."""
    stored(store, [pijao("2026-12-21", "0021")])
    session = Session(lambda url: failure if "page=2" in url else pijao_pages(url))
    step, = update.update_chance_pages(["pijao_oro"], store, update._last_dates(store), TODAY, session, delay=0)
    assert step.status == update.FAIL
    assert list(numbers(store, "pijao_oro")) == ["2026-12-21"]

    recovered = update.update_lotteryguru("pijao_oro", store, update._last_dates(store), TODAY,
                                          Session(lambda url: pijao_pages(url) if "page=3" not in url else lg_page(
                                              [("2026-12-22", [(None, "0022")]), ("2026-12-21", [(None, "0021")]),
                                               ("2026-12-20", [(None, "0020")])], 3)))
    assert recovered.status == update.OK and len(numbers(store, "pijao_oro")) == 7


def test_a_history_the_pages_never_reach_is_refused(store):
    stored(store, [pijao("2026-11-01")])
    step, = update.update_chance_pages(["pijao_oro"], store, update._last_dates(store), TODAY,
                                       Session(pijao_pages), delay=0)
    assert step.status == update.FAIL and "without reaching 2026-11-01" in step.detail
    assert len(numbers(store, "pijao_oro")) == 1


def test_the_evening_draw_of_the_last_stored_day_is_picked_up(store):
    stored(store, [{"Date": "2026-12-26", "Game": "motilon_tarde", "Number": "1111"}])
    html = lg_page([("2026-12-26", [("Tarde", "1111"), ("Noche", "2222")]), ("2026-12-25", [("Tarde", "3333")])], 1)
    step = update.update_lotteryguru("motilon", store, update._last_dates(store), TODAY, Session(lambda url: html))
    assert step.status == update.OK and step.name == "Motilón"
    assert numbers(store, "motilon_noche") == {"2026-12-26": "2222"}


def test_the_limit_notice_ends_the_day_for_every_family(store):
    stored(store, [pijao("2026-12-24"), {"Date": "2026-12-24", "Game": "saman", "Number": "1234"}])
    session = Session(lambda url: "Sorry, you have exceeded the request rate limits!")
    steps = update.update_chance_pages(["pijao_oro", "saman"], store, update._last_dates(store), TODAY, session,
                                       delay=0)
    assert [s.status for s in steps] == [update.FAIL, update.SKIP] and "saman" in steps[1].detail
    assert len(session.asked) == 1


def test_a_changed_result_fails_and_the_stored_one_stays(store):
    stored(store, [pijao("2026-12-25", "9999"), pijao("2026-12-26", "0026")])
    step = update.update_lotteryguru("pijao_oro", store, update._last_dates(store), TODAY, Session(pijao_pages))
    assert step.status == update.FAIL and "pijao_oro 2026-12-25 (stored 9999, page 0025)" in step.detail
    assert numbers(store, "pijao_oro")["2026-12-25"] == "9999"


def test_a_quinta_printed_on_one_side_only_is_not_a_changed_result(store):
    stored(store, [pijao("2026-12-25", "00257"), pijao("2026-12-26", "0026")])
    assert update.contradictions(pd.DataFrame([pijao("2026-12-25", "0025") | {"Sign": "", "Source": "x"}]), store) == []
    other = update.contradictions(pd.DataFrame([pijao("2026-12-25", "00258") | {"Sign": "", "Source": "x"}]), store)
    assert len(other) == 1


def test_a_weekly_lottery_is_not_asked_before_its_next_draw(store):
    stored(store, [{"Date": "2026-12-24", "Game": "loteria_bogota", "Number": "1234", "Serie": "001"}])
    session = Session(pijao_pages)
    step = update.update_lotteryguru("loteria_bogota", store, update._last_dates(store), TODAY, session)
    assert step.status == update.SKIP and session.asked == []


def test_a_game_with_no_history_is_skipped_with_the_command_that_starts_one(store):
    step = update.update_lotteryguru("saman", store, {}, TODAY, Session(pijao_pages))
    assert step.status == update.SKIP and "--family saman" in step.detail


# --- Súper Astro and the official lotteries -----------------------------------------

def astro(game, day, sorteo, number="1234"):
    return {"Date": day, "Game": f"astro_{game}", "Number": number, "Sign": "Leo", "Sorteo": sorteo,
            "Source": "superastro"}


def test_one_request_updates_both_astro_games(store):
    stored(store, [astro("sol", "2026-12-24", "5612"), astro("luna", "2026-12-24", "8344")])
    session = Session(lambda url: astro_page(
        [("2026-12-26", "9927", "Acuario", "5613"), ("2026-12-24", "1234", "Leo", "5612")],
        [("2026-12-26", "2676", "Libra", "8346"), ("2026-12-25", "3932", "Acuario", "8345"),
         ("2026-12-24", "1234", "Leo", "8344")]))
    steps = update.update_astro(store, update._last_dates(store), session, delay=0)
    assert [(s.status, s.added) for s in steps] == [(update.OK, 1), (update.OK, 2)] and len(session.asked) == 1


def test_days_older_than_the_astro_page_are_looked_up_one_by_one(store):
    stored(store, [astro("luna", "2026-12-22", "8342")])
    newest = [("2026-12-26", "2676", "Libra", "8346"), ("2026-12-25", "3932", "Acuario", "8345")]
    older = {"2026-12-23": "8343", "2026-12-24": "8344"}
    sol = [("2026-12-26", "9927", "Acuario", "5613")]

    def reply(url):
        day = next((d for d in older if d in url), None)
        return astro_page(sol, [(day, "5555", "Aries", older[day])] if day else newest)

    session = Session(reply)
    steps = update.update_astro(store, update._last_dates(store), session, delay=0)
    luna = next(s for s in steps if "Luna" in s.name)
    assert luna.status == update.OK and luna.added == 4 and len(session.asked) == 3
    assert len(numbers(store, "astro_luna")) == 5


def test_an_unknown_sign_costs_its_own_row_and_fails_the_step(store):
    stored(store, [astro("sol", "2026-12-24", "5612"), astro("luna", "2026-12-24", "8344")])
    session = Session(lambda url: astro_page(
        [("2026-12-25", "9927", "Ofiuco", "5613"), ("2026-12-24", "1234", "Leo", "5612")],
        [("2026-12-25", "2676", "Libra", "8345"), ("2026-12-24", "1234", "Leo", "8344")]))
    sol, luna = update.update_astro(store, update._last_dates(store), session, delay=0)
    assert sol.status == update.FAIL and "2026-12-25" in sol.detail
    assert luna.status == update.OK and luna.added == 1


def test_an_empty_astro_table_on_the_open_page_is_a_changed_page():
    with pytest.raises(scraper.ScrapeError):
        scraper.parse_superastro_latest(astro_page([], [("2026-12-26", "2676", "Libra", "8346")]))


def test_an_official_lottery_asks_from_its_last_draw_and_an_empty_answer_is_a_fault(store):
    stored(store, [{"Date": "2026-10-02", "Game": "loteria_medellin", "Number": "8611", "Serie": "141",
                    "Sorteo": "4855", "Source": "datos_medellin"}])
    asked = []

    def fetch(session, since):
        asked.append(since)
        return loterias.parse_medellin([
            {"fecha": "2026-10-02T00:00", "sorteo": "4855", "n_mero": "8611", "serie": "141"},
            {"fecha": "2026-10-09T00:00", "sorteo": "4856", "n_mero": "169", "serie": "238"}])

    last = update._last_dates(store)
    step = update.update_official_lottery("loteria_medellin", fetch, store, last, Session(str))
    assert asked == ["2026-10-02"] and step.added == 1
    assert numbers(store, "loteria_medellin")["2026-10-09"] == "0169"
    with pytest.raises(scraper.ScrapeError):
        update.update_official_lottery("loteria_medellin", lambda s, since: loterias.parse_medellin([]), store, last,
                                       Session(str))


# --- Baloto -------------------------------------------------------------------------

@pytest.fixture
def baloto(tmp_path, monkeypatch):
    """A stored CSV with a hole on 23 December, and the page the site would serve."""
    path = tmp_path / "draws.csv"
    path.write_text("Date,Ball,Revancha\n19/12/2026,1-2-3-4-5-6,\n21/12/2026,6-10-13-26-39-6,16-23-25-26-27-12\n"
                    "24/12/2026,7-8-9-10-11-1,\n")
    served = {"rows": [baloto_row("26 dic 2026", [3, 8, 36, 37, 38, 6], [17, 25, 28, 39, 42, 3]),
                       baloto_row("23 dic 2026", [16, 20, 28, 29, 37, 3]),
                       baloto_row("21 dic 2026", [6, 10, 13, 26, 39, 6], [16, 23, 25, 26, 27, 12])]}
    monkeypatch.setattr(baloto_scraper, "fetch_year", lambda year, session=None: baloto_page(served["rows"]))
    return path, served


def update_baloto(path, today=TODAY, **kwargs):
    return update.update_baloto(str(path), today, session=object(), **kwargs)


def test_baloto_gains_what_it_lacks_and_no_stored_line_changes(baloto):
    path, _ = baloto
    before = path.read_text().splitlines()
    step = update_baloto(path)
    after = path.read_text().splitlines()
    assert step.status == update.OK and step.added == 2
    assert [line for line in after if line in before] == before
    assert after[-1].startswith("26/12/2026") and after[3].startswith("23/12/2026")
    assert update_baloto(path).added == 0 and path.read_text().splitlines() == after


def test_a_baloto_draw_the_page_contradicts_fails_and_stays(baloto):
    path, _ = baloto
    path.write_text(path.read_text().replace("6-10-13-26-39-6", "6-10-13-26-39-7"))
    step = update_baloto(path)
    assert step.status == update.FAIL and "2026-12-21" in step.detail
    assert "6-10-13-26-39-7" in path.read_text()


def test_an_impossible_baloto_result_writes_nothing(baloto):
    path, served = baloto
    served["rows"].insert(0, baloto_row("27 dic 2026", [3, 8, 36, 37, 45, 6]))
    before = path.read_text()
    with pytest.raises(baloto_scraper.ScrapeError):
        update_baloto(path)
    assert path.read_text() == before


def test_a_baloto_page_that_stopped_growing_fails(baloto):
    """Nine days on it is January: both years are asked, and the fixture answers both alike."""
    path, _ = baloto
    step = update_baloto(path, today=TODAY + timedelta(days=9))
    assert step.status == update.FAIL and "no draw in 10 days" in step.detail and step.added == 2


def test_two_results_for_one_baloto_date_write_nothing(baloto):
    path, served = baloto
    served["rows"].append(baloto_row("26 dic 2026", [1, 2, 3, 4, 5, 6]))
    before = path.read_text()
    with pytest.raises(baloto_scraper.ScrapeError, match="two results"):
        update_baloto(path)
    assert path.read_text() == before


def test_the_baloto_store_is_refreshed_only_if_it_exists(baloto, tmp_path):
    from lottery.utils.processor import import_csv, store_status

    path, _ = baloto
    copy = str(tmp_path / "draws.sqlite")
    update_baloto(path, store_path=copy)
    assert not (tmp_path / "draws.sqlite").exists()
    import_csv(str(path), copy)
    path.write_text("\n".join(path.read_text().splitlines()[:-1]) + "\n")
    update_baloto(path, store_path=copy)
    assert store_status(copy)["n_rows"] == 5


# --- the whole run --------------------------------------------------------------------

def test_a_game_that_went_quiet_is_named():
    days = pd.date_range("2026-10-01", "2026-12-20").strftime("%Y-%m-%d")
    frame = pd.DataFrame([{"Date": d, "Game": "saman"} for d in days]
                         + [{"Date": d, "Game": "pijao_oro"} for d in [*days, "2026-12-26"]]
                         + [{"Date": "2026-12-18", "Game": "loteria_huila"},
                            {"Date": "2026-12-11", "Game": "loteria_huila"}])
    late, = update.stale_games(frame, TODAY)
    assert late.startswith("Samán") and "2026-12-20" in late


def test_one_broken_source_does_not_stop_the_others_and_sets_the_exit_code(baloto, store, monkeypatch, capsys):
    path, _ = baloto
    stored(store, [pijao("2026-12-24", "0024"), astro("sol", "2026-12-26", "5613")])
    session = Session(lambda url: (500, "") if "superastro" in url else pijao_pages(url))
    monkeypatch.setattr(scraper, "_session", lambda given: session)
    monkeypatch.setattr(baloto_scraper, "scrape_years",
                        lambda years, session=None, real=baloto_scraper.scrape_years: real(years, 0, object()))
    monkeypatch.setattr(update, "date", type("Today", (date,), {"today": classmethod(lambda cls: TODAY)}))
    code = update.main(["--only", "baloto,astro,chance", "--baloto-csv", str(path), "--store", store,
                        "--baloto-store", "none.sqlite"])
    out = capsys.readouterr().out
    assert code == 1
    assert "OK    Baloto: 2 new" in out and "FAIL  Súper Astro" in out and "OK    Pijao de Oro: 3 new" in out
    assert update.main(["--only", "baloto", "--baloto-csv", str(path)]) == 0
    with pytest.raises(SystemExit):
        update.main(["--only", "tennis"])
