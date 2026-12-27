"""The lotteries: three official sources, one history, and every left-out row named."""

import os

import numpy as np
import pytest

from lottery.chance import analysis, backtest, loterias, scraper
from lottery.chance.common import GAMES, ChanceFormatError
from lottery.chance.processor import append_to_store, date_gaps, preprocess_results, read_store, to_raw
from lottery.chance.sample_data import synthetic_raw, synthetic_store_frame
from lottery.chance.scraper import ScrapeError

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "chance")


def fixture(name):
    with open(os.path.join(FIXTURES, name), encoding="utf-8") as handle:
        return handle.read()


def coljuegos(sorteo, day, number="596", serie="7", name="Loteria del Valle"):
    return {"loter_a": name, "n_mero_del_sorteo": str(sorteo), "fecha_del_sorteo": day,
            "numero_billete_ganador": number, "numero_serie_ganadora": serie, "tipo_de_premio": "Mayor"}


def valle(sorteo, day, number="0173", serie="072"):
    return {"sorteo": sorteo, "fecha": f"{day} 00:00:00", "mayor": {"resultado": number, "serie": serie}}


# --- games ----------------------------------------------------------------------

def test_every_family_has_a_page_and_labels_for_its_own_games():
    assert set(scraper.LOTTERYGURU_URLS) == {spec["family"] for spec in GAMES.values()}
    listed = [game for labels in scraper.LOTTERYGURU_LABELS.values() for game in labels.values()]
    assert sorted(listed) == sorted(GAMES)
    assert scraper.LOTTERYGURU_LABELS["dorado"] == {"manana": "dorado_manana", "tarde": "dorado_tarde",
                                                    "noche": "dorado_noche"}
    assert scraper.LOTTERYGURU_LABELS["pijao_oro"] == {"": "pijao_oro"}


# --- Lotteryguru pages with no draw label ---------------------------------------

def test_a_lottery_page_gives_number_and_series_and_tolerates_an_omitted_one():
    rows = scraper.parse_lotteryguru_page(fixture("lotteryguru_loteria_valle.html"), "loteria_valle")
    by_day = {row["Date"]: row for row in rows}
    assert by_day["2025-04-16"]["Number"] == "4631" and by_day["2025-04-16"]["Serie"] == ""
    assert all(len(row["Serie"]) == 3 for day, row in by_day.items() if day != "2025-04-16")
    assert len(preprocess_results(to_raw(rows))) == len(rows) == 2


def test_a_single_draw_game_is_read_without_a_label():
    rows = scraper.parse_lotteryguru_page(fixture("lotteryguru_pijao.html"), "pijao_oro")
    assert rows[0]["Game"] == "pijao_oro" and rows[0]["Number"] == "88381"
    with pytest.raises(ScrapeError):
        scraper.parse_lotteryguru_page(fixture("lotteryguru_chontico.html"), "pijao_oro")
    with pytest.raises(ScrapeError):
        scraper.parse_lotteryguru_page(fixture("lotteryguru_pijao.html"), "chontico")


def test_a_rate_limit_stops_the_scrape_and_keeps_what_was_read(tmp_path):
    asked = []

    class LimitedSession:
        def get(self, url, headers=None, timeout=None):
            asked.append(url)
            text = fixture("lotteryguru_pijao.html") if len(asked) == 1 else (
                "Sorry, you have exceeded the request rate limits!")
            return type("R", (), {"status_code": 200, "text": text})()

    store = str(tmp_path / "chance.sqlite")
    with pytest.raises(scraper.RateLimited, match="--pages 2-N"):
        scraper.scrape_lotteryguru("pijao_oro", [1, 2, 3], store, delay=0, session=LimitedSession(), log=lambda m: None)
    assert len(asked) == 2  # no third request after being told to stop
    assert len(read_store(store)) == 2


@pytest.mark.parametrize("failure", ["server error", "page past the end", "connection lost"])
def test_any_failure_half_way_keeps_the_pages_already_read(tmp_path, failure):
    """An HTTP 500 on page 69 of 73 once threw away the 68 pages before it."""
    good = fixture("lotteryguru_pijao.html")

    class FailingSession:
        def get(self, url, headers=None, timeout=None):
            if "page=2" not in url:
                return type("R", (), {"status_code": 200, "text": good})()
            if failure == "connection lost":
                raise ConnectionError("reset by peer")
            status = 500 if failure == "server error" else 200
            return type("R", (), {"status_code": status, "text": "<html></html>"})()

    store = str(tmp_path / "chance.sqlite")
    with pytest.raises((scraper.ScrapeError, ConnectionError)) as caught:
        scraper.scrape_lotteryguru("pijao_oro", [1, 2, 3], store, delay=0, session=FailingSession(),
                                   log=lambda m: None)
    assert any("--pages 2-N" in note for note in caught.value.__notes__)
    assert len(read_store(store)) == len(scraper.parse_lotteryguru_page(good, "pijao_oro"))


# --- official sources -----------------------------------------------------------

def test_coljuegos_numbers_get_their_leading_zeros_back():
    row, = loterias.parse_coljuegos([coljuegos(4600, "8/01/2022")])
    assert (row["Date"], row["Number"], row["Serie"]) == ("2022-01-08", "0596", "007")


def test_an_unknown_lottery_or_an_empty_answer_raises():
    with pytest.raises(ScrapeError):
        loterias.parse_coljuegos([coljuegos(4600, "8/01/2022", name="Loteria Nueva")])
    for parse in (loterias.parse_coljuegos, loterias.parse_valle, loterias.parse_medellin):
        with pytest.raises(ScrapeError):
            parse([])


def test_the_official_source_wins_and_every_other_omission_has_a_reason():
    official = loterias.parse_valle([valle(4695, "2023-06-07", "6079"), valle(3, "2026-11-07")])
    reported = loterias.parse_coljuegos([
        coljuegos(4695, "9/06/2023", "6079"),   # the same draw, reported later
        coljuegos(4692, "18/05/2023"), coljuegos(4693, "18/05/2023"),  # two draws reported together
        coljuegos(4691, "30/05/2023"),          # out of order: leaving it out costs the fewest rows
        coljuegos(4690, "4/05/2023"),
        coljuegos(4689, "27/04/2023", "40159"),
    ])
    rows, refused = loterias.combine(official, reported)
    assert rows["Sorteo"].tolist() == ["4690", "4692", "4693", "4695"]
    assert rows.set_index("Sorteo").loc["4695", "Source"] == "loteria_valle"
    assert dict(zip(refused["Sorteo"], refused["reason"], strict=True)) == {
        "3": "extraordinary draw", "4691": "date out of order", "4689": "not four digits"}


def test_only_report_dated_rows_may_share_a_date():
    rows, _ = loterias.combine([], loterias.parse_coljuegos([coljuegos(4692, "18/05/2023"),
                                                             coljuegos(4693, "18/05/2023", "12")]))
    tidy = preprocess_results(rows)
    assert tidy["Number"].tolist() == ["0596", "0012"]  # by draw number
    with pytest.raises(ChanceFormatError, match="share a"):
        preprocess_results(rows.assign(Source="lotteryguru"))


def test_a_hole_between_two_sources_is_reported():
    early = synthetic_raw("loteria_cauca", 30, start="2023-08-01")
    late = synthetic_raw("loteria_cauca", 30, start="2025-01-04", first_sorteo=5000)
    gaps = date_gaps(preprocess_results(to_raw([*early.to_dict("records"), *late.to_dict("records")])))
    assert len(gaps) == 1 and str(gaps.loc[0, "last_before"].date()) == "2023-08-30"
    assert date_gaps(preprocess_results(early)).empty


def test_a_series_belongs_to_a_lottery():
    with pytest.raises(ChanceFormatError, match="series"):
        preprocess_results(synthetic_raw("chontico_dia", 5).assign(Serie="123"))


class FakeResponse:
    status_code = 200

    def __init__(self, records):
        self.records = records

    def json(self):
        return self.records


class FakeSession:
    def post(self, url, **_):
        return FakeResponse([valle(4695, "2023-06-07", "6079"), valle(4696, "2023-06-14", "3294")])

    def get(self, url, params, **_):
        if loterias.MEDELLIN_DATASET in url:
            return FakeResponse([{"fecha": "2007-01-05T00:00:00.000", "sorteo": "3834", "n_mero": "3652",
                                  "serie": "149"}])
        return FakeResponse([coljuegos(4694, "1/06/2023"), coljuegos(4695, "9/06/2023", "6078", "93")])


def test_import_is_idempotent_and_reports_disagreements(tmp_path):
    store, messages = str(tmp_path / "chance.sqlite"), []
    result = loterias.import_lotteries(store, FakeSession(), messages.append)
    assert result == {"rows": 4, "refused": 0, "disagreements": 1}
    assert any("differ" in message for message in messages)
    loterias.import_lotteries(store, FakeSession(), messages.append)
    stored = read_store(store)
    assert len(stored) == 4
    assert stored.loc[stored["Sorteo"] == "4695", "Number"].tolist() == ["6079"]


def test_a_full_page_of_open_data_is_refused_as_possibly_cut(monkeypatch):
    monkeypatch.setattr(loterias, "OPEN_DATA_LIMIT", 1)
    with pytest.raises(ScrapeError, match="limit"):
        loterias.fetch_open_data(loterias.MEDELLIN_DATASET, FakeSession())


# --- every game at once ---------------------------------------------------------

def test_the_overview_corrects_over_games_and_finds_a_planted_bias():
    raw = to_raw([*synthetic_store_frame(n_draws=1500, seed=3).to_dict("records"),
                  *synthetic_raw("loteria_valle", 1500, seed=9, bias=(3, 7, 1.0)).to_dict("records")])
    table = analysis.uniformity_overview(preprocess_results(raw)).set_index("Game")
    assert (table["bonferroni_threshold"] == 0.05 / 4).all()
    assert table["non_uniform_corrected"].to_dict() == {
        "astro_luna": False, "astro_sol": False, "chontico_dia": False, "loteria_valle": True}


def test_pooling_games_sharpens_the_test_without_inventing_an_edge():
    frame = preprocess_results(synthetic_store_frame(n_draws=1500, seed=4))
    pooled = backtest.run_pooled(frame)
    assert (pooled["n_draws"] == 3 * 1400).all() and (pooled["n_games"] == 3).all()
    single = backtest.run_pooled(frame[frame["Game"] == "astro_luna"])
    assert pooled["detectable_effect"].iloc[0] == pytest.approx(single["detectable_effect"].iloc[0] / np.sqrt(3))
    assert pooled.attrs["manifest"]["inputs"]["games"] == ["astro_luna", "astro_sol", "chontico_dia"]


def test_pooled_verdicts_hold_their_false_positive_rate_and_see_a_real_bias():
    flagged = sum(backtest.run_pooled(preprocess_results(synthetic_store_frame(400, seed=50 + 10 * s)))
                  ["beats_chance_corrected"].any() for s in range(60))
    assert flagged / 60 < 0.17  # nominal 0.05, 4 standard errors
    biased = to_raw([row for k, game in enumerate(("loteria_cauca", "loteria_valle"))
                     for row in synthetic_raw(game, 1500, seed=k, bias=(3, 7, 1.0)).to_dict("records")])
    table = backtest.run_pooled(preprocess_results(biased)).set_index("strategy")
    assert table.loc["frequency", "beats_chance_corrected"] and not table.loc["random", "beats_chance_corrected"]


def test_pooled_cli(tmp_path, capsys):
    store = str(tmp_path / "chance.sqlite")
    append_to_store(synthetic_store_frame(300, seed=1), store)
    assert backtest.main(["--store", store, "--pooled"]) == 0
    assert "detectable_effect" in capsys.readouterr().out
