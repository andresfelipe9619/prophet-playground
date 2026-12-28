# Baloto and Chance Analytics

[![Tests](https://github.com/andresfelipe9619/prophet-playground/actions/workflows/tests.yml/badge.svg)](https://github.com/andresfelipe9619/prophet-playground/actions/workflows/tests.yml)

Analysis, forecasting and expected-value tooling for the Colombian lotteries:

- **Baloto** — 5 balls from 1–43 plus a superbalota from 1–16, drawn Monday,
  Wednesday and Saturday.
- **The four-digit games sold at a Gane counter** — chance (Chontico, Caribeña,
  Sinuano, Dorado and nine more families), Súper Astro Sol and Luna, and the top
  prize of fourteen lotteries, Bogotá and Valle among them.

Football and cycling live here too, as the contrast: same discipline, but in
those two a model can genuinely predict something.

📖 **[Full documentation](docs/README.md)** · 🎯 **[Start with the premise](docs/domain-and-premise.md)**

---

## What this is

A measurement instrument for number-picking strategies. It **generates tickets,
checks them against real draws, and measures whether any way of choosing them
does better than picking at random.**

| It does | It does not |
| --- | --- |
| **Generate tickets** — random, hot, cold, model-driven, or a spread portfolio | Claim any ticket is more likely to win than another |
| **Check tickets** against every historical draw, by prize category | Report accuracy without its chance baseline |
| **Measure strategies** against the exact odds of chance | Claim to have found a pattern that isn't there |
| Compute **exact** prize probabilities and the expected value of a ticket | Endorse hot/cold heuristics (it labels them and measures them) |

Generating numbers is perfectly legitimate, and so is checking them. What no
strategy can do is make one ticket *more likely* to win than another: all
15,401,568 Baloto combinations are equally probable, and so are the 10,000
four-digit numbers. **That claim is not asked for on
faith — it is the thing the project measures**, on your own data, with a
significance test.

That is the science here: a null result you can reproduce is a real result. A
pipeline that correctly reports "no signal" on data that provably has none is one
you can trust when the answer is not known in advance — which is why the
forecasting half (walk-forward backtesting, leakage avoidance, multi-series
fitting) is built to the standard it is.

> **The governing rule:** every result is paired with the chance baseline it must
> beat. If a change makes a strategy look better on history without beating that
> baseline, it made the project worse.

The one question with an exact, non-statistical answer is **what a ticket is
worth**: the expected return of a 5,700 COP Baloto ticket is arithmetic, and the
dashboard computes it to the peso. In chance, *how* you play a number matters: about
30% of the money comes back after tax on four digits in order, against 42% on the
last two. *Which* number you play does not, with one exception: a repeated digit
returns less on an any-order bet.

### What the digit games have shown so far

Measured on 31,217 real draws of 41 games, up to 2026-12-26:

- **No machine looks loaded** once the result is corrected for testing 41 of them.
  With two years of a chance game, only a digit about 22% too frequent would show.
- **No strategy beats chance** over 27,125 scored draws. Playing the most frequent
  digits scored +1.2% (p = 0.10); an edge of 2.8% would have been caught 80% of the
  time.
- **One question is open.** Luna's frequent digits did better than chance by more
  than luck easily explains. The rule for settling it on future draws is already
  written down, in [docs/chance.md](docs/chance.md#an-open-question-lunas-frequent-digits).

## Quickstart

```bash
uv venv --seed --python 3.11 venv && source venv/bin/activate   # or: python3.11 -m venv venv
pip install -r requirements.txt

streamlit run dashboard/app.py
```

No data required — every domain page falls back to synthetic data and says so on
screen. To use real results, download each history once:

```bash
python -m lottery.utils.scraper --years 2024 --dry-run          # inspect what it parses
python -m lottery.utils.scraper --years 2017-2026               # Baloto → exported_data/final-final.csv

python -m lottery.chance.scraper loterias                       # lotteries, open data → exported_data/chance.sqlite
python -m lottery.chance.scraper lotteryguru --family loteria_bogota   # one lottery, from 2025
python -m lottery.chance.scraper lotteryguru --family chontico  # one chance family, from 2025
python -m lottery.chance.scraper superastro --game luna --start 2010-01-01   # one request per date: hours, resumable
```

The open data stops in September 2023 for every lottery but Valle and Medellín, so
the other twelve need their own `lotteryguru` download before the daily update can
follow them. Lotteryguru limits requests: load a couple of families a day.

From then on, one command brings Baloto and every digit game you have up to date:

```bash
python -m lottery.update
```

It takes a few minutes, because it waits between pages. It never changes a stored
draw, and it exits 1 if a source fails, contradicts what is stored or has gone
quiet. Nothing schedules it for you; the cron line is in
[docs/data-pipeline.md](docs/data-pipeline.md).

Then, the question that matters — generate tickets and measure whether the way
you chose them beat chance:

```bash
python -m lottery.backtest --n-windows 20 --min-train 100   # do the models beat chance?

# Or the tangible version: train on everything up to July, then predict the
# draws of August and September that have already happened.
python -m lottery.backtest --cutoff 2026-07-31 --mode frozen --current-format-only

# The same question for every four-digit game at once.
python -m lottery.chance.backtest --pooled
```

```python
from lottery.utils.sample_data import load_sample_and_preprocess
from lottery.analysis.tickets import generate_portfolio, check_against_history, compare_strategies

df, balls = load_sample_and_preprocess(n_draws=800)   # or load_and_preprocess(your_csv)

tickets = generate_portfolio(5)                        # five spread tickets
print(tickets[0])                                      # 8 - 19 - 23 - 34 - 41  +  12

print(check_against_history(tickets[0], df, balls))    # how it would have done, draw by draw
print(compare_strategies(df, balls))                   # random vs hot vs cold, vs chance
```

## The dashboard

One app, four pages, picked from the sidebar. Spanish UI. Full guide in
**[docs/dashboard.md](docs/dashboard.md)**.

| Page | The baseline | What is there |
| --- | --- | --- |
| 🎯 **Baloto** | exact chance | The ten tabs below: models, chance baseline, backtest, tickets, registry |
| 🔢 **Chance, Astro y loterías** | exact chance | The history and its gaps, whether each machine is fair, strategies against chance, and what each way of playing returns |
| ⚽ **Fútbol** | the closing price | Data, market, a two-team forecast (Dixon-Coles + Elo), a multi-model verdict, staking, and a forward registry |
| 🚴 **Ciclismo** | the pre-race ranking | Data, a race forecast (ranking + Plackett-Luce), terrain and form, the verdict, and a forward registry |

All four can answer "did this beat its baseline?" — but it is **not the same
question** on each. What differs is what can be found there at all: nothing in the
lotteries, a great deal in the two sports.

It is built for a phone as well as a desktop: below 640px the columns stack,
metrics go two-up, the tab strip swipes and chart legends move above the plot.
All of it lives in [`dashboard/mobile.py`](dashboard/mobile.py).

### Reading it on your phone

There is **no hosted instance and no deployment** — this runs on your machine,
which is what lets every model run at full strength on your real data. To read it
on a phone, run the server and open it over your own network:

```bash
streamlit run dashboard/app.py --server.address 0.0.0.0   # then open the Network URL
```

The laptop keeps the data, the models and the GPU; the phone is only a screen.
See **[docs/local-setup.md](docs/local-setup.md)**.

### Baloto's tabs

| Tab | Purpose |
| --- | --- |
| **Resumen** | Draw counts, sorted-data warning, pooled uniformity verdict |
| **Probabilidades y Valor Esperado** | Exact category odds, editable prize table, EV, RTP, breakeven jackpot |
| **Frecuencia y Gaps** | Per-number frequency vs uniform, gap and "overdue" table |
| **Hot / Cold** | Recent vs all-time share |
| **Aleatoriedad** | chi-square, runs test, Ljung–Box, ACF — is there any signal? |
| **Forecast** | Next-draw suggestion from any of the seven models, including Google's TimesFM |
| **Jugadas** | Generate tickets, check one against your whole history, and measure strategies against chance |
| **Backtest vs. Azar** | Walk-forward accuracy against the hypergeometric baseline, over the last N draws or everything after a date you pick |
| **Potencia y Sensibilidad** | What edge this much data could detect, and whether the tests fire on a planted one |
| **Registro** | Predictions recorded before the draw, scored after it |

## Command reference

```bash
streamlit run dashboard/app.py                       # main entry point
python -m scripts.worker                             # run the dashboard's background jobs
python -m scripts.nightly --run                      # for cron: check data, score, precompute

python -m lottery.backtest --n-windows 20 --min-train 100    # evaluate vs chance
python -m lottery.backtest --n-windows 20 --include-prophet  # +11% runtime
python -m lottery.backtest --n-windows 20 --include-timesfm  # add Google's TimesFM (zero-shot)
python -m lottery.backtest --cutoff 2026-07-31 --mode frozen # hold out everything after a date
python -m lottery.backtest --current-format-only             # drop pre-2017 draws (rules changed)

python -m scripts.prophet_forecast                                     # per-position Prophet forecast
python -m scripts.statsforecast_forecast AutoARIMA                     # or AutoETS / AutoTheta
python -m scripts.xgboost_forecast                                     # held-out evaluation

python -m lottery.analysis.power --n-draws 1035        # what edge could this data detect?
python -m lottery.analysis.sensitivity --n-seeds 10   # can the tests detect a planted edge?
python -m lottery.analysis.popularity --tickets-sold 3000000  # jackpot splitting
python -m lottery.analysis.registry record --label yo --main 3-12-19-27-41 --super 8
python -m lottery.analysis.registry score             # score the draws that have happened

python -m lottery.update                              # daily: new draws for Baloto and the digit games
python -m lottery.update --only baloto                # or astro, loterias, chance
python -m lottery.utils.scraper --years 2017-2026      # build the Baloto dataset
python -m lottery.chance.scraper loterias              # the fourteen lotteries, from open data
python -m lottery.chance.scraper lotteryguru --family sinuano   # one chance family, from 2025
python -m lottery.chance.scraper superastro --game sol --start 2010-01-01  # the operator's full history
python -m lottery.chance.scraper status                # rows, dates and missing draws per game
python -m lottery.chance.backtest --games astro_luna --n-windows 2000      # strategies vs exact chance
python -m lottery.chance.backtest --pooled             # every digit game at once

python -m football.downloader --seasons 2019/20..2024/25 --leagues E0   # football seasons
python -m cycling.scraper --race tour-de-france --year 2024 --stages 1-21  # cycling results
python -m lottery.utils.lib_detector                  # print library versions
python -m lottery.utils.check_docs                    # verify documentation links

pytest                                                # the invariant test suite
pytest -m "not slow"                                  # skip runs that fit real models
```

## Repository layout

The tree is split by domain. `core/` is evaluation machinery that knows nothing
about lotteries; `lottery/`, `football/` and `cycling/` are the domains, and each
supplies `core/` with the baseline and the scoring rule it deliberately lacks.

```
core/
  windows.py               Walk-forward and date-cutoff splits
  significance.py          ★ z-test vs a null, Bonferroni correction
  manifest.py              What produced a result: commit, dirty flag, data fingerprint
  registry.py              Predictions recorded before the event, scored after it
  storage.py               SQLite store that keeps the shape of what went in
  jobs.py                  Background job queue behind the dashboard
  ledger.py                What was actually staked, verdict above the running total
football/                  Second domain — real signal, market baseline
  common.py                The three outcomes and their (H, D, A) ordering
  processor.py             ★ football-data.co.uk contract; never mixes opening/closing odds
  market.py                Odds → calibrated probabilities; the baseline to beat
  dixon_coles.py           Attack/defence strengths, the low-score correction
  elo.py                   The cheap baseline; ordered logit fitted for the draw
  ensemble.py              Pooling a model with the market (weight 0 IS the market)
  scoring.py               Brier / RPS / log-loss; ★ RPS is the verdict
  evaluation.py            ★ Paired one-sided test against the market
  backtest.py              Walk-forward; compare_models corrects across models
  value.py                 Edge, the two bars, quarter-Kelly staking
  bankroll.py              What a staking plan does over many bets
  calibration.py           Does a 30% forecast happen 30% of the time?
  clv.py                   Did the price move toward the bet?
  downloader.py            football-data.co.uk → exported_data/football/
  sample_data.py           Synthetic seasons carrying the generative truth
cycling/                   Third domain — an ordering, not an outcome
  common.py                Result kinds, finish statuses, cycling time parsing
  processor.py             ★ Result contract; one kind per frame, gaps never stored as totals
  baseline.py              Plackett-Luce worths; ★ a uniform draw is NOT a baseline
  scoring.py               ★ PL log score is the verdict; abandons stay in the denominator
  plackett_luce.py         Rider strengths by MM, shrunk toward the field
  evaluation.py            ★ Paired one-sided test against the ranking
  features.py              Terrain, specialisation, team strength, fatigue
  market.py, prices.py     The market baseline, for when you have prices
  scraper.py               procyclingstats.com → exported_data/cycling/
  sample_data.py           Synthetic stage races carrying the generative truth
lottery/
  update.py                ★ The daily update of Baloto and every digit game
  backtest.py              Walk-forward evaluation vs chance
  chance/                  The four-digit games: chance, Súper Astro, fourteen lotteries
    common.py              The games, the zodiac signs and the exact null
    processor.py           ★ The digit contract; splits La Quinta off the number
    scraper.py             Súper Astro's operator and Lotteryguru
    loterias.py            The lotteries' official and open-data sources
    analysis.py            Is each machine fair, and what could this data have seen?
    backtest.py            Strategies vs exact chance, per game and pooled
    prizes.py              What each way of playing returns, after tax
  models/
    common.py              ★ Game rules, position helpers, draw calendar
    baseline.py            Hypergeometric chance baseline + significance test
    statsforecast_model.py AutoARIMA / AutoETS / AutoTheta (Nixtla)
    xgboost_model.py       Lag features, chronological splits, forecast_next
    prophet_model.py       Prophet per position
    timesfm_model.py       Google's TimesFM, zero-shot
  analysis/
    randomness.py          Frequency, gaps, hot/cold, chi-square, runs, ACF
    structure.py           Sum / parity / calendar split vs their exact distributions
    prizes.py              Exact prize probabilities, EV, RTP, breakeven jackpot
    tickets.py             Generate tickets, check them, measure strategies vs chance
    popularity.py          Jackpot splitting: which combinations share less
    power.py               The smallest edge this much data could detect
    sensitivity.py         Do the tests fire on a planted edge?
    registry.py            Predictions recorded before the draw
  utils/
    processor.py           ★ The data contract
    scraper.py             loterias.com → project CSV
    sample_data.py         Synthetic i.i.d. draws
scripts/                   CLI entry points (python -m scripts.<name>)
tests/                     pytest suite pinning the invariants
dashboard/
  app.py                   Shell: page config, domain selector, dispatch
  ui.py                    ★ HELP / PLAIN / READ / GLOSSARY + section() / chart()
  baloto_page.py           The ten Baloto tabs
  chance_page.py           Datos · ¿Es pareja la balotera? · Estrategias contra el azar · Premios y retorno
  football_page.py         Datos · Mercado · Pronóstico · ¿Le gana al mercado? · Valor · Registro
  cycling_page.py          Datos · Abandonos · Tiempos · Pronóstico · Terreno y forma · ¿Le gana al ranking? · Registro
  mobile.py                The phone layout
  jobs_ui.py               The background-job panel
docs/                      Full documentation
```

## Data

Baloto scripts read `exported_data/final-final.csv` — **gitignored, not in this repo**.
Columns: `Date` (dd/mm/yyyy) and `Ball` (six dash-separated numbers, superbalota
last, e.g. `3-12-19-27-41-8`). Details in
**[docs/data-pipeline.md](docs/data-pipeline.md)**.

The digit games live in `exported_data/chance.sqlite`, also gitignored:

| Games | Source | From |
| --- | --- | --- |
| Súper Astro Sol and Luna | the operator | December 2010 |
| Lotería de Medellín | its open data, published some months late | January 2007 |
| Lotería del Valle | Coljuegos open data, then its own results table | January 2020 |
| The other twelve lotteries, Bogotá included | Coljuegos open data, then [Lotteryguru](https://lotteryguru.com) | January 2020, with a hole from September 2023 to January 2025 |
| Chance, thirteen families | [Lotteryguru](https://lotteryguru.com), a third party; no official source was found | January 2025 |

Sources, traps and what was checked against what are in
**[docs/chance.md](docs/chance.md)**.

Football seasons live in `exported_data/football/` and cycling results in
`exported_data/cycling/`, both also gitignored and both with contracts of their
own — see **[docs/football.md](docs/football.md)** and
**[docs/cycling.md](docs/cycling.md)**.

Before a first download, run the scraper with `--dry-run` where it has one and
compare its output against the site: the test suite only checks the parsers
against saved or hand-written pages, never the live source.

## Contributing

Run `pytest` before and after any change. The suite pins the project's
invariants rather than chasing coverage, and is deterministic — it builds its
data from a seeded generator, so no private CSV is needed.

Conventions, the full verification workflow (see
[docs/development.md §3](docs/development.md#3-verification)) and instructions for
adding models or tests are documented in
**[docs/development.md](docs/development.md)**.

## Disclaimer

This is a research and analysis tool, not a betting system. The expected value of a
Baloto or chance ticket is materially negative, and this project will tell you
exactly how negative. Nothing here improves the odds of any ticket over any other —
all 15,401,568 Baloto combinations are equally likely, as are all 10,000 four-digit
numbers — and the project exists to demonstrate that rather than assert it.

## Author

Andrés Suárez, independent consultant and Forward Deployed Engineer in Cali,
Colombia. I build forecasting and AI systems that are measured against a
baseline before anyone trusts them: [andressuarez.dev](https://www.andressuarez.dev)
