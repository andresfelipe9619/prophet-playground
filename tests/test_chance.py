"""Invariants of the digit-game domain (Super Astro, Chontico).

The parsers run against trimmed copies of the real pages in
tests/fixtures/chance/, so a change in the markup that these tests cannot see
is still one the live scrape will raise on.
"""

import os

import numpy as np
import pandas as pd
import pytest

from lottery.chance import analysis, backtest, scraper
from lottery.chance.common import (
    SIGNS,
    ChanceFormatError,
    normalise_sign,
    positional_match_moments,
)
from lottery.chance.processor import (
    append_to_store,
    digit_matrix,
    preprocess_results,
    read_store,
    sorteo_gaps,
    to_raw,
)
from lottery.chance.sample_data import synthetic_raw, synthetic_store_frame
from lottery.chance.scraper import (
    ScrapeError,
    cross_check,
    lotteryguru_last_page,
    parse_lotteryguru_page,
    parse_superastro_lookup,
)

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "chance")


def fixture(name):
    with open(os.path.join(FIXTURES, name), encoding="utf-8") as handle:
        return handle.read()


def raw_rows(*rows):
    return to_raw([dict(zip(["Date", "Game", "Sorteo", "Number", "Sign", "Source"], r, strict=True)) for r in rows])


# --- common ---------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("Géminis", "Geminis"), ("GEMINIS", "Geminis"), ("Gminis", "Geminis"), ("Cncer", "Cancer"),
    ("Cáncer", "Cancer"), ("Escorpin", "Escorpion"), ("Escorpio", "Escorpion"),
    (" Escorpión ", "Escorpion"), ("Piscis", "Piscis"),
])
def test_signs_normalise_to_twelve_canonical_names(text, expected):
    assert normalise_sign(text) == expected


def test_unknown_sign_raises_rather_than_becoming_a_thirteenth_category():
    with pytest.raises(ChanceFormatError):
        normalise_sign("Ofiuco")
    assert len(set(SIGNS)) == 12


def test_exact_null():
    assert positional_match_moments(4) == pytest.approx((0.4, 0.36))


# --- processor ------------------------------------------------------------------

def test_leading_zeros_survive_and_rows_sort_by_date():
    frame = preprocess_results(raw_rows(
        ("2026-10-25", "astro_luna", "8284", "1234", "Leo", "x"),
        ("2026-10-24", "astro_luna", "8283", "0460", "Cancer", "x")))
    assert frame["Number"].tolist() == ["0460", "1234"]
    assert digit_matrix(frame, "astro_luna")[0].tolist() == [0, 4, 6, 0]


def test_the_quinta_is_split_off_and_both_forms_are_one_history():
    # Published 2026-12-11: number 5368, La Quinta 8. Lotteryguru prints "53688".
    tidy = preprocess_results(raw_rows(("2026-12-10", "chontico_noche", "", "5763", "", "x"),
                                       ("2026-12-11", "chontico_noche", "", "53688", "", "x")))
    assert tidy["Number"].tolist() == ["5763", "5368"]
    assert tidy["Quinta"].tolist() == ["", "8"]
    assert digit_matrix(tidy, "chontico_noche").shape == (2, 4)


@pytest.mark.parametrize("game, number, sign", [("astro_luna", "04601", "Cancer"), ("chontico_dia", "507", ""),
                                                ("chontico_dia", "507123", "")])
def test_a_number_of_the_wrong_length_raises(game, number, sign):
    with pytest.raises(ChanceFormatError, match="not 4 digits"):
        preprocess_results(raw_rows(("2026-10-24", game, "", number, sign, "x")))


@pytest.mark.parametrize("game, sign", [("astro_sol", ""), ("chontico_noche", "Leo")])
def test_sign_must_match_the_game(game, sign):
    with pytest.raises(ChanceFormatError):
        preprocess_results(raw_rows(("2026-10-24", game, "", "0460", sign, "x")))


def test_duplicate_draw_raises():
    raw = raw_rows(("2026-10-24", "astro_luna", "", "0460", "Cancer", "a"),
                   ("2026-10-24", "astro_luna", "", "0461", "Cancer", "b"))
    with pytest.raises(ChanceFormatError, match="share a"):
        preprocess_results(raw)


def test_draw_numbers_must_increase_with_the_date():
    raw = raw_rows(("2026-10-24", "astro_luna", "9000", "0460", "Cancer", "x"),
                   ("2026-10-25", "astro_luna", "8999", "0461", "Cancer", "x"))
    with pytest.raises(ChanceFormatError, match="increase"):
        preprocess_results(raw)


def test_sorteo_gaps_name_the_missing_draws():
    raw = synthetic_raw(n_draws=10)
    tidy = preprocess_results(raw.drop(index=[3, 4]))
    gaps = sorteo_gaps(tidy).iloc[0]
    assert gaps["n_missing"] == 2
    assert gaps["missing"] == [1003, 1004]


def test_empty_frame_is_a_failed_scrape():
    with pytest.raises(ChanceFormatError):
        preprocess_results(to_raw([]))


# --- scrapers -------------------------------------------------------------------

def test_lotteryguru_astro_page_parses_and_ignores_the_hot_cold_widget():
    rows = parse_lotteryguru_page(fixture("lotteryguru_astro.html"), "astro")
    assert {r["Game"] for r in rows} == {"astro_sol", "astro_luna"}
    assert all(len(r["Number"]) == 4 and r["Sign"] in SIGNS for r in rows)
    assert rows[0]["Date"] > rows[-1]["Date"]
    preprocess_results(to_raw(rows))
    assert lotteryguru_last_page(fixture("lotteryguru_astro.html")) == 72


def test_lotteryguru_chontico_pages_carry_both_eras():
    recent = parse_lotteryguru_page(fixture("lotteryguru_chontico.html"), "chontico")
    old = parse_lotteryguru_page(fixture("lotteryguru_chontico_2025.html"), "chontico")
    assert {len(r["Number"]) for r in recent} == {5}
    assert {len(r["Number"]) for r in old} == {4}
    assert all(r["Sign"] == "" for r in recent + old)


def test_lotteryguru_unknown_label_raises():
    html = fixture("lotteryguru_chontico.html").replace("Noche", "Madrugada", 1)
    with pytest.raises(ScrapeError, match="Unknown draw label"):
        parse_lotteryguru_page(html, "chontico")


def test_lotteryguru_page_without_results_raises():
    with pytest.raises(ScrapeError):
        parse_lotteryguru_page("<html><body>Mantenimiento</body></html>", "astro")


def test_superastro_lookup_found():
    row = parse_superastro_lookup(fixture("superastro_lookup_sol_found.html"), "2018-03-07", "sol")
    assert row == {"Date": "2018-03-07", "Game": "astro_sol", "Sorteo": "3035", "Number": "7553",
                   "Sign": "Capricornio", "Source": "superastro"}


def test_superastro_lookup_empty_table_means_no_draw():
    assert parse_superastro_lookup(fixture("superastro_lookup_luna_empty.html"), "2003-06-04", "luna") is None


def test_superastro_lookup_refuses_an_unfiltered_table():
    # Asking Luna for a date the Luna table does not hold, when the Luna table
    # is *full*, means the form stopped filtering — not "no draw".
    html = fixture("superastro_lookup_sol_found.html")
    with pytest.raises(ScrapeError, match="not filtered"):
        parse_superastro_lookup(html, "2018-03-07", "luna")


def test_superastro_page_with_no_tables_raises():
    with pytest.raises(ScrapeError):
        parse_superastro_lookup("<html><body></body></html>", "2018-03-07", "sol")


# --- store ----------------------------------------------------------------------

def test_store_appends_idempotently_and_cross_checks(tmp_path):
    store = str(tmp_path / "chance.sqlite")
    raw = synthetic_raw(n_draws=20)
    append_to_store(raw.iloc[:15], store)
    info = append_to_store(raw, store)
    assert info["n_rows"] == 20
    assert read_store(store)["Number"].tolist() == raw["Number"].tolist()

    other = raw.iloc[[5]].copy()
    other["Number"] = "9999" if other["Number"].iloc[0] != "9999" else "0000"
    other["Source"] = "lotteryguru"
    disagreements = cross_check(other, store)
    assert len(disagreements) == 1


def test_store_refuses_a_batch_that_breaks_draw_order(tmp_path):
    store = str(tmp_path / "chance.sqlite")
    raw = synthetic_raw(n_draws=10)
    append_to_store(raw, store)
    late = raw.iloc[[0]].copy()
    late["Date"] = "2030-01-01"  # a new date carrying an old draw number
    with pytest.raises(ChanceFormatError):
        append_to_store(late, store)
    assert len(read_store(store)) == 10


# --- analysis -------------------------------------------------------------------

def test_uniform_machines_are_flagged_at_the_nominal_rate():
    # A rate, not one seed: at alpha = 0.05 a fair machine is flagged one time in
    # twenty, so a single-seed version passes or fails by the seed. Measured at
    # 0.0475 over 400 seeds; 0.12 is ~3.5 standard errors up at 120.
    seeds = range(120)
    flagged = sum(
        analysis.uniformity_tests(preprocess_results(synthetic_store_frame(n_draws=600, seed=1000 + 10 * s)))
        ["non_uniform_corrected"].any() for s in seeds)
    assert flagged / len(seeds) < 0.12


def test_uniformity_report_carries_its_threshold_and_resolution():
    table = analysis.uniformity_report(preprocess_results(synthetic_store_frame(n_draws=3000, seed=1)))
    assert (table["bonferroni_threshold"] == 0.05 / len(table)).all()
    assert table.loc[table["role"] == "verdict", "detectable_deviation"].notna().all()


def test_a_planted_bias_is_detected():
    tidy = preprocess_results(synthetic_raw(n_draws=3000, seed=2, bias=(3, 7, 0.4)))
    table = analysis.uniformity_tests(tidy).set_index("test")
    assert table.loc["position_4", "non_uniform_corrected"]


def test_resolution_improves_with_data():
    small, large = (analysis.detectable_deviation(n, 10) for n in (1000, 16000))
    assert small > large
    assert small / large == pytest.approx(4, rel=0.25)  # ~sqrt(16)
    assert analysis.exact_hit_mde(5000) > 1  # a +100% edge is still invisible


# --- backtest -------------------------------------------------------------------

def test_strategies_use_only_the_past():
    tidy = preprocess_results(synthetic_raw(n_draws=300, seed=3))
    digits = digit_matrix(tidy, "astro_luna")
    picks, _ = backtest._picks(digits, None, 200, 300, seed=0)
    for offset, t in enumerate(range(200, 300)):
        expected = np.array([np.bincount(digits[:t, p], minlength=10).argmax() for p in range(4)])
        assert (picks["frequency"][offset] == expected).all()
        assert (picks["repeat_last"][offset] == digits[t - 1]).all()


def test_no_strategy_beats_chance_on_fair_machines():
    tidy = preprocess_results(synthetic_raw(n_draws=2000, seed=4))
    table = backtest.run_backtest(tidy, "astro_luna", n_windows=1500, min_train=200)
    assert set(table["strategy"]) == set(backtest.STRATEGIES)
    assert not table["beats_chance_corrected"].any()
    assert table["chance_mean"].tolist() == pytest.approx([0.4] * 4)
    assert "manifest" in table.attrs and "data_fingerprint" in table.attrs["manifest"]["inputs"]


def test_frequency_finds_a_planted_bias():
    # The sensitivity half: on a machine that really is biased, the strategy
    # that should exploit it does clear the corrected bar.
    tidy = preprocess_results(synthetic_raw(n_draws=4000, seed=5, bias=(0, 3, 1.0)))
    table = backtest.run_backtest(tidy, "astro_luna", n_windows=3000, min_train=300).set_index("strategy")
    assert table.loc["frequency", "beats_chance_corrected"]
    assert not table.loc["random", "beats_chance_corrected"]


def test_run_all_skips_games_without_enough_draws():
    raw = pd.concat([synthetic_raw("astro_sol", 400, seed=6),
                     synthetic_raw("astro_luna", 50, seed=7, first_sorteo=5000)])
    table = backtest.run_all(preprocess_results(raw), n_windows=200, min_train=100)
    assert set(table["Game"]) == {"astro_sol"}


# --- scrape loops, against a fake session ---------------------------------------

class FakeResponse:
    def __init__(self, text, status_code=200):
        self.text, self.status_code, self.encoding = text, status_code, None


class FakeSession:
    """Serves fixtures by URL and form field; records every request it saw."""

    def __init__(self, failures=0):
        self.requests, self.failures = [], failures

    def post(self, url, data, headers, timeout):
        self.requests.append(("POST", url, dict(data)))
        if self.failures:
            self.failures -= 1
            return FakeResponse("", 503)
        if data.get("fecha_sol") == "2018-03-07":
            return FakeResponse(fixture("superastro_lookup_sol_found.html"))
        return FakeResponse(fixture("superastro_lookup_luna_empty.html"))

    def get(self, url, headers, timeout):
        self.requests.append(("GET", url, None))
        family = "chontico" if "chontico" in url else "astro"
        return FakeResponse(fixture(f"lotteryguru_{family}.html"))


def test_superastro_scrape_is_resumable_and_logs_days_without_a_draw(tmp_path):
    store = str(tmp_path / "chance.sqlite")
    session = FakeSession()
    scraper.scrape_superastro("sol", "2018-03-07", "2018-03-07", store, delay=0, session=session, log=lambda *_: None)
    result = scraper.scrape_superastro("luna", "2003-06-03", "2003-06-05", store, delay=0, session=session,
                                       log=lambda *_: None)
    assert result == {"asked": 3, "found": 0, "unparsed": []}
    again = scraper.scrape_superastro("luna", "2003-06-03", "2003-06-05", store, delay=0, session=session,
                                      log=lambda *_: None)
    assert again == {"asked": 0, "found": 0, "unparsed": []}
    assert len(session.requests) == 4
    assert read_store(store)["Number"].tolist() == ["7553"]


def test_superastro_fetch_retries_then_gives_up():
    assert "tbody" in scraper.fetch_superastro_lookup("2018-03-07", "sol", session=FakeSession(failures=2),
                                                      backoff=0)
    with pytest.raises(ScrapeError, match="503"):
        scraper.fetch_superastro_lookup("2018-03-07", "sol", session=FakeSession(failures=5), retries=2,
                                        backoff=0)


def test_lotteryguru_scrape_keeps_the_stored_row_when_sources_disagree(tmp_path):
    store = str(tmp_path / "chance.sqlite")
    first = parse_lotteryguru_page(fixture("lotteryguru_astro.html"), "astro")[0]
    official = {**first, "Number": "0000" if first["Number"] != "0000" else "1111", "Source": "superastro",
                "Sorteo": "1"}
    append_to_store(pd.DataFrame([official]), store)
    messages = []
    result = scraper.scrape_lotteryguru("astro", [1], store, delay=0, session=FakeSession(), log=messages.append)
    assert result["disagreements"] == 1
    stored = read_store(store)
    kept = stored[(stored["Game"] == first["Game"]) & (stored["Date"] == first["Date"])]
    assert kept["Source"].tolist() == ["superastro"]
    assert any("disagree" in m for m in messages)


def test_a_third_partys_super_astro_is_never_stored(tmp_path):
    # Stored first, it would make the store skip the operator's row and its draw number.
    class FakeSession:
        def get(self, url, headers=None, timeout=None):
            return type("R", (), {"status_code": 200, "text": fixture("lotteryguru_astro.html")})()

    store = str(tmp_path / "chance.sqlite")
    result = scraper.scrape_lotteryguru("astro", [1], store, delay=0, session=FakeSession(), log=lambda m: None)
    assert result["parsed"] > 0 and result["matched"] == 0
    assert not os.path.exists(store)


def test_status_and_clis_read_the_store(tmp_path, capsys):
    store = str(tmp_path / "chance.sqlite")
    append_to_store(synthetic_raw("astro_luna", 400, seed=8), store)
    table = scraper.status(store)
    assert table.loc[0, "rows"] == 400 and table.loc[0, "sorteo_missing"] == 0
    assert scraper.main(["--store", store, "status"]) == 0
    assert backtest.main(["--store", store, "--n-windows", "200", "--min-train", "100"]) == 0
    out = capsys.readouterr().out
    assert "astro_luna" in out and "beats_chance_corrected" in out


def test_one_refused_row_costs_its_day_and_not_the_batch(tmp_path):
    store = str(tmp_path / "chance.sqlite")
    rows = synthetic_raw(n_draws=5, first_sorteo=7400).to_dict("records")
    rows[1]["Sorteo"] = "4701"
    lookups = [{"Game": row["Game"], "Date": row["Date"], "Found": "1"} for row in rows]
    refused = scraper._flush(rows, lookups, store, append_to_store)
    assert [item["Date"] for item in refused] == [rows[1]["Date"]]
    assert read_store(store)["Sorteo"].tolist() == ["7400", "7402", "7403", "7404"]
    assert rows[1]["Date"] not in scraper._asked_dates(store, "astro_luna")


def test_a_number_typed_too_high_does_not_block_the_draws_after_it(tmp_path):
    # 5303 for 3503 once refused every Sol draw of the following five years.
    store = str(tmp_path / "chance.sqlite")
    rows = synthetic_raw("astro_sol", n_draws=6, first_sorteo=3500).to_dict("records")
    rows[2]["Sorteo"] = "5303"
    lookups = [{"Game": row["Game"], "Date": row["Date"], "Found": "1"} for row in rows]
    refused = scraper._flush(rows[:3], lookups[:3], store, append_to_store)  # last of its batch
    refused += scraper._flush(rows[3:], lookups[3:], store, append_to_store)
    assert [item["Date"] for item in refused] == [rows[2]["Date"]]
    assert read_store(store)["Sorteo"].tolist() == ["3500", "3501", "3503", "3504", "3505"]


def test_an_unknown_sign_is_reported_and_asked_again_not_stored(tmp_path):
    class TypoSession(FakeSession):
        def post(self, url, data, headers, timeout):
            response = super().post(url, data, headers, timeout)
            response.text = response.text.replace("Capricornio", "Ofiuco", 1)
            return response

    store = str(tmp_path / "chance.sqlite")
    args = ("sol", "2018-03-07", "2018-03-07", store)
    first = scraper.scrape_superastro(*args, delay=0, session=TypoSession(), log=lambda *_: None)
    assert first["found"] == 0 and [u["Date"] for u in first["unparsed"]] == ["2018-03-07"]
    # Not logged as asked, so a run with the contract fixed asks it again.
    second = scraper.scrape_superastro(*args, delay=0, session=FakeSession(), log=lambda *_: None)
    assert second["asked"] == 1 and second["found"] == 1


def test_identical_duplicate_rows_are_one_draw_and_different_ones_raise():
    html = fixture("superastro_lookup_sol_found.html")
    row_html = html[html.index("<tr>", html.index('id="home"') + 1):]
    row_html = row_html[row_html.index("<tr>", row_html.index("<tbody>")):]
    first_row = row_html[:row_html.index("</tr>") + len("</tr>")]
    doubled = html.replace(first_row, first_row + first_row, 1)
    assert parse_superastro_lookup(doubled, "2018-03-07", "sol")["Sorteo"] == "3035"
    conflicting = html.replace(first_row, first_row + first_row.replace("7553", "7554"), 1)
    with pytest.raises(ScrapeError, match="different sol draws"):
        parse_superastro_lookup(conflicting, "2018-03-07", "sol")
