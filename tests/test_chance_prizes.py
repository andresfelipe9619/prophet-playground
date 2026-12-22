"""Prize arithmetic for the digit games, against enumeration and the operator's own simulator."""

from itertools import product

import pytest

from lottery.chance import prizes
from lottery.chance.common import GAMES


@pytest.mark.parametrize("number", ["1234", "1123", "1122", "1112", "7777", "012", "004"])
def test_orderings_match_enumeration(number):
    results = ("".join(digits) for digits in product("0123456789", repeat=len(number)))
    assert prizes.orderings(number) == sum(sorted(result) == sorted(number) for result in results)


def test_matches_the_operators_simulator():
    # superastro.com.co/simulador.php for a 500-peso ticket.
    stake = prizes.net_stake(500)
    assert stake == 420
    assert [stake * prizes.ASTRO_TIERS[k] for k in (2, 3, 4)] == [42_000, 420_000, 17_640_000]
    assert prizes.net_prize(420_000) == 420_000
    assert prizes.net_prize(17_640_000) == 14_112_000
    assert prizes.WITHHOLDING_THRESHOLD == 2_513_952


def test_astro_tiers_partition_the_wins():
    # Every way to win needs the sign and at least the last two digits.
    assert sum(p for p, _ in prizes.astro_outcomes()) == pytest.approx(1 / 1200)
    assert prizes.expected_return(prizes.astro_outcomes())["return_on_stake"] == pytest.approx(0.5)


@pytest.mark.parametrize("game", list(GAMES))
@pytest.mark.parametrize("number", ["1234", "1122", "0000"])
def test_no_way_of_playing_returns_even_half(game, number):
    table = prizes.return_table(game, number)
    assert (table["net_return"] < 0.5).all()
    assert (table["net_return"] <= table["gross_return"]).all()
    assert table["net_return"].is_monotonic_decreasing


def test_a_repeated_digit_costs_the_any_order_bet():
    distinct = prizes.expected_return(prizes.chance_outcomes("1234", "combinado_4"))
    repeated = prizes.expected_return(prizes.chance_outcomes("1122", "combinado_4"))
    assert repeated["net_return"] == pytest.approx(distinct["net_return"] / 4)


def test_a_number_of_the_wrong_length_is_refused():
    with pytest.raises(ValueError):
        prizes.chance_outcomes("123", "directo_4")
    with pytest.raises(ValueError):
        prizes.return_table("chontico_dia", "12")
