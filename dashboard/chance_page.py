"""The local-games page: Súper Astro, the chance draws and the fourteen lotteries.

Run through `dashboard/app.py`, which owns the sidebar's domain selector.

Same premise as Baloto — every digit comes out of a machine uniformly and
independently, so no strategy beats chance — and the page is ordered so that
premise is met before anything that looks like a prediction: first what data is
loaded and whether it is complete (draw-number gaps), then whether each machine
is uniform, then strategies against exact chance, and last what a ticket is
actually worth. The uniformity and strategy tabs open on every game at once,
because forty games together resolve an edge no single one could.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.storage import table_exists
from dashboard.ui import HELP, chart, glossary, plain_verdict, section
from lottery.chance import analysis, backtest, prizes
from lottery.chance.common import DIGITS, GAMES, N_DIGITS, ChanceFormatError
from lottery.chance.processor import STORE_TABLE, date_gaps, digit_matrix, preprocess_results, read_store, sorteo_gaps
from lottery.chance.sample_data import synthetic_store_frame
from lottery.chance.scraper import DEFAULT_STORE

KIND_ES = {"chance": "Chance", "astro": "Súper Astro", "loteria": "Loterías"}
STRATEGY_ES = {"frequency": "Los que más salen", "cold": "Los que menos salen (los «que deben»)",
               "repeat_last": "Repetir el último", "random": "Al azar (control)"}
MIN_DRAWS = 150
TEST_ES = {"pooled_digits": "Todas las cifras juntas", "sign": "Signo", "quinta": "La Quinta"}


@st.cache_data(show_spinner=False)
def load_raw(path, mtime):
    """The store's raw rows; `mtime` is only there to invalidate the cache."""
    return read_store(path)


@st.cache_data(show_spinner=False)
def all_games(raw):
    """Every game's tidy rows, and the games whose rows do not pass the contract."""
    frames, failed = [], {}
    for name, rows in raw.groupby("Game"):
        try:
            frames.append(preprocess_results(rows))
        except ChanceFormatError as exc:
            failed[name] = str(exc)
    return pd.concat(frames, ignore_index=True), failed


@st.cache_data(show_spinner=False)
def overview_tables(frame):
    enough = frame.groupby("Game")["Number"].transform("size") >= MIN_DRAWS
    frame = frame[enough]
    return analysis.uniformity_overview(frame), backtest.run_pooled(frame)


def load_data(path):
    if os.path.exists(path):
        try:
            # Checked first because opening a store writes its metadata table, which
            # must not happen to an unrelated SQLite file typed here by mistake.
            if not table_exists(path, STORE_TABLE):
                raise ChanceFormatError("ese archivo no contiene resultados de chance.")
            return load_raw(path, os.path.getmtime(path)), False
        except Exception as exc:  # noqa: BLE001 — any unreadable store falls back, and says why
            st.error(f"No se pudo leer el almacén `{path}`. Detalle: {exc}")
    return synthetic_store_frame(), True


def render():
    st.title("🔢 Chance, Astro y loterías")
    st.caption(
        "Los juegos que se venden en Gane: el chance (Chontico, Caribeña, Sinuano, Dorado…), Súper "
        "Astro y las catorce loterías. Todos sacan cuatro cifras de una balotera y, igual que en Baloto, cada cifra sale **sin memoria**: ninguna estrategia le gana al azar, y esta "
        "página está ordenada para que eso se vea antes que cualquier cosa parecida a un "
        "pronóstico. Si una palabra no te suena, está en el **Glosario** de la barra lateral."
    )

    with st.sidebar:
        st.header("Datos")
        path = st.text_input("Almacén de resultados", value=DEFAULT_STORE, help=HELP["ch_store"])
    raw, is_demo = load_data(path)

    if is_demo:
        st.info(
            "No hay almacén de resultados — mostrando **sorteos sintéticos** (cifras uniformes "
            "generadas con una semilla). Sirven para recorrer la página, no para concluir nada. "
            "Descarga los reales con `python -m lottery.chance.scraper loterias` y "
            "`python -m lottery.chance.scraper lotteryguru --family chontico`."
        )

    games = [g for g in GAMES if g in set(raw["Game"])]
    with st.sidebar:
        kinds = [k for k in KIND_ES if any(GAMES[g]["kind"] == k for g in games)]
        kind = st.radio("Tipo de juego", kinds, format_func=KIND_ES.get, horizontal=True, help=HELP["ch_kind"])
        games = [g for g in games if GAMES[g]["kind"] == kind]
        game = st.selectbox("Juego", games, format_func=lambda g: GAMES[g]["label"], help=HELP["ch_game"])
    glossary()

    try:
        frame = preprocess_results(raw[raw["Game"] == game])
    except ChanceFormatError as exc:
        st.error("**Los datos de este juego no pasan el contrato.** Revisa el scrapeo antes de "
                 "mirar cualquier número de esta página.")
        st.caption(f"Detalle: {exc}")
        st.stop()

    everything, failed = all_games(raw)
    if failed:
        st.warning("Estos juegos no pasan el contrato y quedan fuera del panorama: "
                   + ", ".join(GAMES[g]["label"] for g in failed))
    uniformity, pooled = overview_tables(everything) if everything.groupby("Game").size().max() >= MIN_DRAWS else (None, None)

    tabs = st.tabs(["1 · Datos", "2 · ¿Es pareja la balotera?", "3 · Estrategias contra el azar",
                    "4 · Premios y retorno"])
    with tabs[0]:
        render_data_tab(raw, frame, game)
    with tabs[1]:
        render_uniformity_overview(uniformity)
        render_uniformity_tab(frame, game)
    with tabs[2]:
        render_pooled(pooled)
        render_backtest_tab(frame, game)
    with tabs[3]:
        render_prizes_tab(game)


def render_data_tab(raw, frame, game):
    section("Qué hay cargado", "ch_tab_datos")
    summary = []
    for name, rows in raw.groupby("Game"):
        try:
            tidy = preprocess_results(rows)
        except ChanceFormatError:
            summary.append({"Juego": GAMES[name]["label"], "Sorteos": len(rows),
                            "Estado": "no pasa el contrato"})
            continue
        gaps = sorteo_gaps(tidy).iloc[0]
        summary.append({
            "Juego": GAMES[name]["label"], "Sorteos": len(tidy),
            "Desde": tidy["Date"].min().date(), "Hasta": tidy["Date"].max().date(),
            "Fuente": ", ".join(sorted(tidy["Source"].unique())),
            "Sorteos que faltan": "sin numeración" if gaps["n_numbered"] == 0 else int(gaps["n_missing"]),
        })
    st.dataframe(pd.DataFrame(summary), hide_index=True, use_container_width=True)

    gaps = sorteo_gaps(frame).iloc[0]
    if gaps["n_numbered"] == 0:
        st.caption("Esta fuente no publica el número de sorteo, así que no hay forma de saber si "
                   "falta alguno: un sorteo perdido y un día sin sorteo se ven iguales.")
    elif gaps["n_missing"]:
        st.warning(f"Faltan **{gaps['n_missing']}** sorteos entre el #{gaps['first']} y el "
                   f"#{gaps['last']}. Ejemplos: {gaps['missing'][:10]}.")
    else:
        st.success(f"Sin huecos: están todos los sorteos del #{gaps['first']} al #{gaps['last']}.")
    if 0 < gaps["n_numbered"] < gaps["n_rows"]:
        st.caption(f"Eso cubre las {gaps['n_numbered']} filas con número de sorteo; las otras "
                   f"{gaps['n_rows'] - gaps['n_numbered']} vienen de una fuente que no lo publica.")
    for hole in date_gaps(frame).itertuples():
        st.warning(f"No hay datos entre el **{hole.last_before:%d/%m/%Y}** y el **{hole.first_after:%d/%m/%Y}** "
                   f"({hole.days} días).")

    st.markdown("**Últimos sorteos**")
    spec = GAMES[game]
    extra = "Sign" if spec["has_sign"] else "Serie" if spec["has_serie"] else "Quinta"
    st.dataframe(frame.sort_values("Date", ascending=False).head(20)[["Date", "Sorteo", "Number", extra, "Source"]]
                 .rename(columns={"Date": "Fecha", "Number": "Número", "Sign": "Signo", "Source": "Fuente"}),
                 hide_index=True, use_container_width=True)
    if (frame["Source"] == "lotteryguru").any():
        st.caption("Datos de terceros: [Lottery Guru](https://lotteryguru.com/) — sus condiciones "
                   "piden enlazarlos si se republican.")
    if (frame["Source"] == "coljuegos").any():
        st.caption("Hasta septiembre de 2023, resultados de "
                   "[Coljuegos en datos.gov.co](https://www.datos.gov.co/d/i3kx-3zps) (CC BY-SA 4.0). Su fecha es la "
                   "del reporte, de uno a diez días después del sorteo; el orden lo da el número de sorteo.")


def render_uniformity_overview(table):
    if table is None:
        return
    section("Todas las baloteras a la vez", "ch_overview_uniform")
    flagged = table[table["non_uniform_corrected"]]
    plain_verdict(
        flagged.empty,
        f"Ninguna de las {len(table)} baloteras se ve desbalanceada" if flagged.empty
        else "Se desvía: " + ", ".join(GAMES[g]["label"] for g in flagged["Game"]) + " — revisa sus datos primero",
        f"{int(table['n_draws'].sum()):,} sorteos. Sin corregir se marcan {int(table['non_uniform'].sum())}; por pura "
        f"suerte se esperan {0.05 * len(table):.1f}. Umbral corregido: {table['bonferroni_threshold'].iloc[0]:.4f}.")
    ordered = table.sort_values("p_value")
    shown = ordered.assign(Juego=ordered["Game"].map(lambda g: GAMES[g]["label"]))
    columns = {"Juego": "Juego", "n_draws": "Sorteos", "p_value": "p-valor", "non_uniform_corrected": "Desviada (corregido)",
               "detectable_deviation": "Desviación detectable"}
    st.dataframe(shown[list(columns)].rename(columns=columns), hide_index=True, use_container_width=True,
                 column_config={"Desviación detectable": st.column_config.NumberColumn(format="percent")})


def render_pooled(table):
    if table is None:
        return
    section("Las estrategias en todos los juegos juntos", "ch_overview_strategies")
    winners = table[table["beats_chance_corrected"]]
    first = table.iloc[0]
    plain_verdict(
        winners.empty,
        "Ninguna estrategia le gana al azar, ni con todos los juegos juntos" if winners.empty
        else ", ".join(STRATEGY_ES[s] for s in winners["strategy"]) + ": por encima del azar — sospecha de los datos",
        f"{int(first['n_draws']):,} sorteos de {int(first['n_games'])} juegos. Una ventaja de "
        f"{first['detectable_effect']:.1%} sobre el azar se habría detectado.")
    shown = table.assign(Estrategia=table["strategy"].map(STRATEGY_ES))
    columns = {"Estrategia": "Estrategia", "mean_matches": "Aciertos por sorteo", "chance_mean": "Azar",
               "relative_effect": "Ventaja sobre el azar", "p_value_greater": "p (le gana)",
               "beats_chance_corrected": "Le gana (corregido)"}
    st.dataframe(shown[list(columns)].rename(columns=columns), hide_index=True, use_container_width=True,
                 column_config={"Ventaja sobre el azar": st.column_config.NumberColumn(format="percent")})


def render_uniformity_tab(frame, game):
    section(f"{GAMES[game]['label']}: ¿sale cada cifra igual de seguido?", "ch_tab_uniformidad")
    if len(frame) < 50:
        st.info("Hacen falta al menos 50 sorteos para que la prueba diga algo.")
        return
    table = analysis.uniformity_report(frame)
    pooled = table[table["test"] == "pooled_digits"].iloc[0]
    any_flag = bool(table["non_uniform_corrected"].any())
    plain_verdict(
        not any_flag,
        "Ninguna prueba encuentra una balotera desbalanceada" if not any_flag
        else "Alguna prueba marca una desviación — revisa los datos antes de creerla",
        f"Prueba conjunta: p = {pooled['p_value']:.3f} sobre {int(pooled['n'])} cifras. Umbral corregido "
        f"(Bonferroni, {len(table)} pruebas): {table['bonferroni_threshold'].iloc[0]:.4f}. Con estos datos "
        f"se habría detectado una cifra que salga un {pooled['detectable_deviation']:.1%} más de lo debido.",
    )

    digits = digit_matrix(frame, game)
    fig = go.Figure()
    for position in range(digits.shape[1]):
        counts = np.bincount(digits[:, position], minlength=DIGITS) / len(digits)
        fig.add_bar(x=list(range(DIGITS)), y=counts, name=f"Posición {position + 1}")
    fig.add_hline(y=1 / DIGITS, line_dash="dot", annotation_text="Parejo (10%)")
    fig.update_layout(barmode="group", xaxis_title="Cifra", yaxis_title="Frecuencia", yaxis_tickformat=".0%")
    chart(fig, "Frecuencia de cada cifra por posición", "ch_digit_chart")

    shown = table.assign(Prueba=table["test"].map(lambda t: TEST_ES.get(t, t.replace("position_", "Posición "))))
    st.dataframe(shown[["Prueba", "role", "n", "p_value", "non_uniform", "non_uniform_corrected",
                        "detectable_deviation"]]
                 .rename(columns={"role": "Papel", "n": "Observaciones", "p_value": "p-valor",
                                  "non_uniform": "Desviada (sin corregir)",
                                  "non_uniform_corrected": "Desviada (corregido)",
                                  "detectable_deviation": "Desviación detectable"}),
                 hide_index=True, use_container_width=True,
                 column_config={"Desviación detectable": st.column_config.NumberColumn(format="percent")})


def render_backtest_tab(frame, game):
    section(f"{GAMES[game]['label']}: estrategias contra el azar exacto", "ch_tab_estrategias")
    n = len(frame)
    min_train = 100
    if n <= min_train + 50:
        st.info(f"Hacen falta más de {min_train + 50} sorteos; hay {n}.")
        return
    n_windows = st.slider("Sorteos a evaluar (los más recientes)", 50, n - min_train,
                          min(1000, n - min_train), step=50, help=HELP["ch_windows"])
    table = backtest.run_backtest(frame, game, n_windows=n_windows, min_train=min_train)
    winners = table[table["beats_chance_corrected"]]
    plain_verdict(
        winners.empty,
        "Ninguna estrategia le gana al azar" if winners.empty
        else f"{len(winners)} estrategia(s) superan el umbral corregido — sospecha de los datos primero",
        f"{n_windows} sorteos, {len(table)} estrategias, umbral corregido "
        f"{table['bonferroni_threshold'].iloc[0]:.4f}. El azar acierta en promedio "
        f"{table['chance_mean'].iloc[0]:.2f} posiciones por sorteo.",
        good_is_pass=True,
    )
    if not winners.empty:
        st.caption(f"Este umbral corrige por las {len(table)} estrategias de este juego, no por haber mirado todos los "
                   "juegos: entre tantos, alguno sale así por suerte. Compáralo con el total de arriba y con la "
                   "pestaña de premios: acertar una cifra más no alcanza para recuperar lo jugado.")
    shown = table.assign(Estrategia=table["strategy"].map(STRATEGY_ES))
    columns = {"Estrategia": "Estrategia", "mean_matches": "Aciertos por sorteo", "chance_mean": "Azar",
               "ci_low": "IC bajo", "ci_high": "IC alto", "p_value_greater": "p (le gana)",
               "beats_chance_corrected": "Le gana (corregido)", "beats_chance": "Le gana (sin corregir)",
               "exact_hits": "Número exacto", "exact_expected": "Esperado por azar"}
    st.dataframe(shown[list(columns)].rename(columns=columns), hide_index=True, use_container_width=True)

    fig = go.Figure()
    fig.add_bar(x=shown["Estrategia"], y=shown["mean_matches"],
                error_y={"type": "data", "symmetric": False,
                         "array": shown["ci_high"] - shown["effect"],
                         "arrayminus": shown["effect"] - shown["ci_low"]})
    fig.add_hline(y=table["chance_mean"].iloc[0], line_dash="dot", annotation_text="Azar")
    fig.update_layout(yaxis_title="Posiciones acertadas por sorteo", showlegend=False)
    chart(fig, "Aciertos por estrategia, con su intervalo", "ch_strategy_chart")
    st.caption(f"Procedencia: commit {table.attrs['manifest']['git'].get('commit', '?')}"
               f"{' (árbol con cambios)' if table.attrs['manifest']['git'].get('dirty') else ''}.")


def render_prizes_tab(game):
    section("Cuánto vale un boleto", "ch_tab_premios")
    has_sign = GAMES[game]["has_sign"]
    left, right = st.columns(2)
    number = left.text_input("Tu número", value="1234", max_chars=N_DIGITS, help=HELP["ch_number"])
    paid = right.number_input("Lo que pagas ($)", min_value=500, max_value=1_000_000, value=1000, step=500,
                              help=HELP["ch_paid"])
    chance_table, astro_table = dict(prizes.CHANCE_MODES), dict(prizes.ASTRO_TIERS)
    with st.expander("¿Tu boleto paga distinto? Cambia la tabla de pagos"):
        if has_sign:
            for matched, default in prizes.ASTRO_TIERS.items():
                astro_table[matched] = st.number_input(
                    f"{matched} cifras + signo (veces lo apostado)", min_value=0, value=default,
                    key=f"pay_astro_{matched}", help=HELP["ch_payout"])
        else:
            for mode, (label, length, any_order, default) in prizes.CHANCE_MODES.items():
                multiple = st.number_input(f"{label} (veces lo apostado)", min_value=0, value=default,
                                           key=f"pay_{mode}", help=HELP["ch_payout"])
                chance_table[mode] = (label, length, any_order, multiple)
    if len(number) != N_DIGITS or not number.isdigit():
        st.info(f"Escribe un número de {N_DIGITS} cifras, con los ceros de la izquierda si los tiene.")
        return

    table = prizes.return_table(game, number, paid, chance_table, astro_table)
    best, worst = table.iloc[0], table.iloc[-1]
    detail = ("Es exacto y no usa el historial: sale de la probabilidad, la tabla de pagos, el IVA (19% dentro "
              "del precio) y la retención (20% en premios de más de 48 UVT). Cualquier otro número con la misma "
              "cantidad de cifras repetidas da lo mismo.")
    if len(table) > 1:
        detail += (f" La modalidad sí cambia: «{best['mode']}» es la que más devuelve y «{worst['mode']}» la que "
                   f"menos ({worst['net_return']:.0%}).")
    plain_verdict(best["net_return"] < 1,
                  f"De cada ${paid:,.0f} vuelven en promedio ${best['net_return'] * paid:,.0f} en el mejor caso",
                  detail, good_is_pass=True)
    shown = table.assign(one_in=(1 / table["p_win"]).round())
    columns = {"mode": "Modalidad", "played": "Juegas", "one_in": "Ganas algo 1 vez de cada",
               "top_prize": "Premio mayor", "return_on_stake": "Retorno sin impuestos",
               "net_return": "Retorno real"}
    st.dataframe(shown[list(columns)].rename(columns=columns), hide_index=True, use_container_width=True,
                 column_config={"Premio mayor": st.column_config.NumberColumn(format="$%,.0f"),
                                "Ganas algo 1 vez de cada": st.column_config.NumberColumn(format="%,.0f"),
                                "Retorno sin impuestos": st.column_config.NumberColumn(format="percent"),
                                "Retorno real": st.column_config.NumberColumn(format="percent")})
    repeated = prizes.orderings(number) < prizes.orderings("1234")
    if repeated and not has_sign:
        st.warning("Tu número repite cifras. En «cualquier orden» el pago es el mismo pero hay menos "
                   "ordenamientos que ganen, así que esa modalidad te devuelve menos que con cifras distintas.")
    if GAMES[game]["has_serie"]:
        st.caption("Es lo que devuelve jugar **chance** con esta lotería. El billete de la lotería tiene su propio plan "
                   "de premios y no está aquí.")
    st.caption("Pagos de chance: mínimos del Decreto 1350 de 2003, art. 3. Pagos de Súper Astro: Acuerdo 09 "
               "de 2024 de Coljuegos y [simulador oficial](https://superastro.com.co/simulador.php). Consultados el 22 de diciembre de "
               "2026. La Quinta no aparece porque no encontramos su tabla de pagos.")
