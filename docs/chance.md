# Chance, Súper Astro and the lotteries

The fourth surface and the second lottery family: the Colombian games sold at a
Gane counter, all of which draw a four-digit number.

- **Súper Astro** (Sol, Luna): four digits and a zodiac sign.
- **Chance**: a bet on the last digits of a named draw. Thirteen families have
  their own draws: Chontico, Caribeña, Sinuano, Dorado, Cafeterito, Antioqueñita,
  Paisita, Paisita 3, Fantástica, Motilón, Culona, Pijao de Oro and Samán.
- **The fourteen lotteries** (Valle, Cauca, Manizales, Medellín...): the top
  prize's four digits, which chance is also played on, plus a ticket series.

Same premise as Baloto ([domain and premise](domain-and-premise.md)): every digit
comes out of a physical machine uniformly and independently, so no strategy beats
chance. What is different is the shape of a draw, which changes the null, the
scoring and the data traps. The code lives in `lottery/chance/`.

## 1. Why it is not "more viable" than Baloto

It is far easier to hit: 1 in 10,000 for four digits, 1 in 120,000 with the sign,
against ~1 in 15 million. It is not more predictable, and the fixed payout makes
the expected return exact (§6): under half of what is paid, whatever number is
played. What the game does offer is **more
draws**, so the tests have finer resolution (§5).

## 2. Sources

| Source | Games | Depth | Draw number | Use |
| --- | --- | --- | --- | --- |
| `superastro.com.co/historico.php` (operator) | Sol, Luna | Luna from 2010-12-02 (#2524), Sol from 2010-12-03 (#881); one number missing in each (2755, 1873) | yes | source of record |
| Lotería del Valle's own results table | Valle | every draw from June 2023 | yes | source of record |
| datos.gov.co `4w3i-wxax` (Lotería de Medellín) | Medellín | every draw from January 2007, a couple of months behind | yes | source of record |
| datos.gov.co `i3kx-3zps` (Coljuegos, CC BY-SA 4.0) | the fourteen lotteries | January 2020 to September 2023 | yes | fills what the official pages lack |
| `lotteryguru.com` results history (third party) | everything | from 2025-01-01 | no | the only source for chance and for twelve lotteries since 2025; a cross-check, never stored, for the three above |

**Coljuegos dates a draw by when it was reported**, one to ten days late, and
batches some: five Cauca draws share 2020-03-30. Its numbers and series agreed
with the official source on all 202 draws they share (15 Valle, 187 Medellín). So
its rows are ordered by draw number and are the only ones allowed to share a
date. It also stores numbers as numbers; "596" is padded back to "0596".

**Twelve lotteries have a hole** between September 2023 and January 2025, where
one source ends and the other begins. `date_gaps` finds it and the page says so.

**Lotteryguru is checked, not trusted.** Against the official sources its numbers
agreed on 102 of 102 Valle draws and 91 of 93 Medellín draws. Which side is wrong
on the other two (2025-06-27 and 2026-06-05) was not checked.

**Lotteryguru limits requests.** It refused further pages after about 450 at one
every 1.2 seconds, and its notice offers an API by email. The scraper recognises
the notice, stops, and by default waits six seconds between pages. At that pace,
two families a day (some 150 pages) were never limited, and all thirteen chance
families are loaded from January 2025.

**A failed page ends the run and keeps the pages before it.** That holds for the
limit notice, a server error, a lost connection or a page that does not parse; the
error names the page to resume from. Asking past the last page fails the same way.
Nothing is retried, and the exit status is not zero, so a partial history is never
reported as a finished one.

La Quinta is absent from every Culona and Paisita Noche draw. Whether those games
do not draw one or the site does not print it was not checked.

No official source was found for the chance draws. Gane's site is an application
whose configuration embeds an access token for its content system. The token is
Gane's, so it is not used here.

**The operator's form is the deep source.** `historico.php` answers a POST of
`fecha_sol` / `fecha_luna` with that day's draw. The response filters the queried
game's table to that date and leaves the other game's table at its latest ~50
rows. So an empty queried table is a day with no draw. If both tables are empty,
or the queried table holds another date, the markup has changed and the parser
raises. One request per date makes a full history ~12,000 requests, so
`scrape_superastro` logs every date it asks, with or without a draw, and is
resumable.

**Lotteryguru's terms** (clause 2.10) allow copying to *other websites* only with
a do-follow backlink. The dashboard credits it wherever its rows are shown.

```bash
python -m lottery.chance.scraper superastro --game luna --start 2010-01-01   # resumable
python -m lottery.chance.scraper superastro --game sol  --start 2010-01-01
python -m lottery.chance.scraper loterias                                    # the three open sources, one request each
python -m lottery.chance.scraper lotteryguru --family chontico               # all pages; any family in FAMILIES
python -m lottery.chance.scraper lotteryguru --family astro --pages 1-3 --dry-run
python -m lottery.chance.scraper status                                       # rows, span, gaps
python -m lottery.update                                                      # afterwards: only the new draws, daily
python -m lottery.chance.backtest --games astro_luna --n-windows 2000
python -m lottery.chance.backtest --pooled                                   # every game at once
```

Everything goes into `exported_data/chance.sqlite` (gitignored) through
`core/storage.py`: table `chance_results` holds the draws and `chance_lookups`
holds every date asked of the operator.

## 3. The contract and its traps

Raw rows are all text: `Date` (ISO), `Game`, `Sorteo`, `Number`, `Sign`,
`Serie`, `Source`. `Number` is text because "0460" read as an int is 460. The text columns
are pinned to `object` dtype: pandas 3 makes `astype(str)` return its new `str`
dtype, the store refuses a dtype change on append, and a store written under one
pandas then could not be appended to under the other. That happened once during
the first scrape.

`processor.preprocess_results` owns the contract and raises on:

- **A number that is not four digits**, or four plus La Quinta. Chontico draws an
  extra ball, *La Quinta*, and Lotteryguru glues it to the number: it prints
  "53688" for 2026-12-11, which
  [Caracol](https://www.noticiascaracol.com/economia/chontico-noche-hoy-11-de-diciembre-resultado-del-sorteo-y-la-quinta-so35)
  reports as 5368 with Quinta 8. The first version of this module read those rows
  as a five-digit game with its own null and split the history in two. The store
  keeps what was published; the tidy frame carries `Number` and `Quinta` apart.
  It appears from June 2025 (March 2026 for Noche Jueves), with sporadic rows
  that omit it.
- **An unknown sign.** Sources disagree on accents and mis-encode them
  ("Cncer", "Gminis", "Escorpin"), and the operator itself has typos ("Acurio",
  "Escorpio"). Every spelling goes through `common.normalise_sign`. An unmatched
  one raises, because a thirteenth category reads as non-uniformity. The operator
  scrape stores nothing for such a day and does not log it as asked, so the next
  run asks it again. It names the day and exits 1 at the end, rather than
  stopping hours into the run.
- **A mistyped draw number.** The operator published Luna 7401 (2024-05-25) as
  4701. It sits between 7400 and 7402, so it is listed in `SORTEO_CORRECTIONS`, with
  seven more of the same kind. Each fills the one number missing at its date. One
  draw filed under the wrong month is in `DATE_CORRECTIONS`.
- **A draw number typed too high** (5303 for 3503) is still increasing, so an
  order check accepts it and then refuses every correct draw after it. Súper
  Astro draws at most once a day, so its number may not advance faster than the
  calendar.
  A row out of order that is not listed there is refused, and it costs its own
  day, not the batch of fifty it came in.
- A missing or unexpected sign or series, a duplicate (Game, Date), and a **draw number
  that does not increase with the date**.

**The draw number is the completeness check.** `sorteo_gaps` lists exactly which
draws are missing. A row count cannot, because a lost draw and a day without a
draw look the same in a date column. Chontico has no published number, and the
dashboard says so instead of reporting it complete.

There is **no sorted-data trap** here. Digits are an ordered string whose
positions carry meaning ("las dos últimas"), and each position is its own uniform
draw.

## 4. Uniformity: the legitimate question

`analysis.uniformity_tests` runs chi-square tests per game: pooled digits (the
verdict), each position (diagnostics), and the sign or La Quinta where the game
draws one (verdicts).
It reports `non_uniform` and `non_uniform_corrected`, Bonferroni over every row
of the table. True is the bad outcome here, the opposite of a beats-chance
column. `uniformity_report` adds each row's **detectable deviation**: the
smallest relative over-representation of one cell the test would catch with 80%
power, solved on the noncentral chi-square. A null result travels with its
resolution, as everywhere else in the repo.

Measured on fair synthetic machines, the corrected table flags something in 4.75%
of 400 runs, against a nominal 5%. The test in the suite checks that rate rather
than one seed, because a single seed fails one time in twenty by design.

`uniformity_overview` asks it of every game at once, one row each, corrected over
the games. Picking the worst of forty machines is forty tests.

**Measured** on 31,217 draws of 41 games (to 2026-12-26): no machine is flagged once
corrected. Four are before correction (Dorado Tarde and Noche, Motilón Noche,
Antioqueñita Tarde; lowest p = 0.015), against about two expected by luck. A chance
game with two years of history only reveals a digit about 22% too frequent, so a
smaller bias would go unseen.

One game's own table can still flag something: Sinuano Noche's La Quinta does
(p = 0.0066). That table corrects over one game's rows. There are 24 such La Quinta
and sign tests across the games, and corrected for those p is 0.16.

**A false alarm worth remembering.** Coljuegos' secondary prizes ("secos") are a
hundred thousand more draws, and testing them flagged Quindío at p ≈ 4e-13 while
the other thirteen lotteries looked fair. In draw 2808 (May 2022) the number 7769
is entered 170 times, once per series. Without that draw Quindío's p is 0.35. It
was a record-keeping artefact, not a machine, and it is why secos are not loaded.

## 5. Strategies against exact chance

`backtest.run_backtest` predicts every held-out draw from the draws strictly
before it, with four strategies: the most frequent digit per position, the least
frequent ("los que deben salir"), repeating the last number, and uniform random
as the control.

**The verdict is positional matches**, Binomial(4, 0.1) under chance. Every
digit of every draw counts, so it has far more power than the exact-number hit
rate. At 1 in 10,000 the exact rate is almost always zero: `exact_hit_mde(5000)`
is above +100%. The prize categories (exact, last 3, last 2, last digit, sign) are
reported beside the verdict with their expected counts. Four strategies on the
same draws give `n_comparisons = 4`, and `beats_chance_corrected` is the column
to read. A manifest is attached in `attrs`.

`run_pooled` scores each strategy over every game at once. Each pick still sees
only its own game's past. Pooling is what makes a null result informative: the
edge one lottery could reveal is many times larger than what all of them can.

**Measured** over 27,125 scored draws of 40 games, no strategy beats chance:
`frequency` +1.2% (one-sided p = 0.10), `repeat_last` +0.2%, `random` -0.6%, `cold`
-1.8%. An edge of 2.8% would have been detected 80% of the time. `frequency`'s small
lead is Luna's, discussed next: without Luna it is -0.6%.

Per game, three of the 160 strategy-and-game pairs clear their own game's corrected
bar: Luna, `repeat_last` in Paisita Noche (p = 0.011) and `frequency` in Manizales
(p = 0.011). Forty games at 5% each produce about two by luck, and only Luna
survives a correction over all 160.

### An open question: Luna's frequent digits

Over the full Luna history (5,717 scored draws to 2026-12-21) `frequency` matched
7.7% more positions than chance (95% interval 3.8% to 11.5%, one-sided
p = 0.00006), which clears the per-game corrected bar. It is not a claim that the
machine is biased, and it is not explained away either:

- **The harness holds.** On 2,000 simulated uniform histories of the same length
  the average is chance's 0.400 and the spread is the nominal one. The data show no
  copied numbers and no overlap with Sol.
- **It is one of 160 strategy-and-game pairs looked at.** Corrected for all of
  them p is about 0.009: rare, not impossible.
- **Nothing else agrees.** Sol shows -0.2%, the pooled test over 40 games does not
  clear its bar, and Luna's digits pass their own uniformity test (p = 0.31).
  Favourites from the first half of the history score z = 1.4 on the second.
- **It would not pay.** The last two digits were right 58 times against 57
  expected. Taken at face value, the edge lifts a Súper Astro ticket from 50% to
  about 65% returned before tax.

Only new draws can settle it, and `python -m lottery.update` collects them. The rule is fixed here, before they happen: the
`frequency` strategy as coded, on Luna draws after 2026-12-21, one-sided at 0.05.
At that size it takes about 2,400 draws, six and a half years.

`tests/test_chance.py` pins both halves. On a fair machine no strategy clears
the corrected bar. On a machine with a planted bias (one digit at +100% in one
position) `frequency` clears it and `random` does not. A detector that cannot
find a real edge proves nothing by finding none.

## 6. What a ticket returns

`lottery/chance/prizes.py` is exact and reads no history. It is also the one
place where a choice matters: not *which* number, but *how* it is played.

| Way to play | Pays per peso staked | Before tax | After VAT and withholding (1,000-peso ticket) |
| --- | --- | --- | --- |
| Last 2 (*pata*), last 1 (*uña*) | 50×, 5× | 50.0% | 42.0% |
| 4 digits any order, all different | 208× | 49.9% | 41.9% |
| 3 digits any order, all different | 83× | 49.8% | 41.8% |
| Súper Astro, 4 digits + sign | 42,000× / 1,000× / 100× | 50.0% | 36.1% |
| Last 3 in order | 400× | 40.0% | 33.6% |
| 4 digits in order | 4,500× | 45.0% | 30.2% |

- **"Any order" pays the same for a repeated digit**, with fewer orderings to
  win on: 1122 has 6 instead of 24, so the bet returns a quarter as much.
- **VAT is inside the price**: a 500-peso ticket stakes 420. **Prizes over 48
  UVT** (2,513,952 pesos) are withheld at 20%, so the net return can fall as the
  stake grows.

Sources, checked 2026-12-22. Chance: [Decreto 1350 de 2003, art.
3](https://www1.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=8288),
which sets a *minimum* structure; what a Cali ticket pays was not checked. Súper
Astro: Coljuegos' Acuerdo 09 de 2024, art. 3.5.1, which also states the 50%
theoretical return and that the categories are exclusive, and the operator's
[simulator](https://superastro.com.co/simulador.php), which the tests reproduce
to the peso. VAT on chance: DIAN oficio 16191 de 2018, read only as a search
excerpt.

## 7. Dashboard

`dashboard/chance_page.py`, under **🔢 Chance, Astro y loterías** in the selector,
has four tabs: Datos (rows, sources, draw-number gaps), ¿Es pareja la balotera?,
Estrategias contra el azar, and Premios y retorno, which compares every way to
play the reader's own number. The pay table can be edited there. With no store the page falls back to `sample_data.synthetic_store_frame` and says so.

## 8. Open questions

- What La Quinta pays. No table was found, so `prizes.py` leaves it out.
- Super Astro draws before sorteo #2524 (Luna) and #959 (Sol) are numbered but
  not served by the form.
- An official or longer source for the chance draws, and the lotteries between
  September 2023 and January 2025. Several lotteries publish older results one draw at a
  time (Quindío, Boyacá, Tolima as PDF acts).
