"""The dashboard shell: one app, three domains, chosen from the sidebar.

Run with: streamlit run dashboard/app.py

This file owns only the things that are true of every domain — the page config,
the domain selector, and the dispatch. Each page lives in its own module and is
imported lazily, because Baloto's page alone pulls in statsforecast and xgboost
and there is no reason to pay for that while looking at cycling results.

**The three domains are not equally built, and the shell says so** rather than
presenting them as peers. All three now have a baseline, a scoring rule and a
walk-forward evaluation, but they are not the same bar and the caption under the
selector names each one: chance for Baloto, the closing price for football, the
pre-race ranking for cycling. A launcher that listed them identically would
imply three interchangeable products, which is exactly the kind of quiet
overclaim the rest of this project is built to avoid — the domains differ in
what can be found there at all, not in how far the code has got.

The shell is also where the **phone layout** is installed, once, before any page
renders: `dashboard/mobile.py` owns every rule that makes a 375px screen a
first-class target rather than a squeezed desktop.
"""

import importlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st

st.set_page_config(
    page_title="Sports Analytics",
    page_icon="🎯",
    layout="wide",
    # "auto" is what collapses the sidebar on a phone and leaves it open on a
    # desktop; pinning it either way breaks one of the two.
    initial_sidebar_state="auto",
)

from dashboard import jobs_ui, mobile

mobile.apply()

# Label -> (module, what exists there today). The second half is shown in the
# sidebar under the selector, so the state of each domain is visible before you
# click rather than discovered after.
DOMAINS = {
    "🎯 Baloto": (
        "dashboard.baloto_page",
        "Modelos, línea base de azar, backtest, jugadas y registro.",
    ),
    "⚽ Fútbol": (
        "dashboard.football_page",
        "Mercado, Dixon-Coles, Elo, mezcla con el mercado, backtest y valor.",
    ),
    "🚴 Ciclismo": (
        "dashboard.cycling_page",
        "Datos, línea base del ranking, modelo Plackett-Luce y evaluación.",
    ),
    "🔢 Chance, Astro y loterías": (
        "dashboard.chance_page",
        "Chance, Súper Astro y las catorce loterías: historial, baloteras, estrategias contra el azar y premios.",
    ),
}


def main():
    with st.sidebar:
        st.title("Deportes")
        choice = st.radio(
            "Dominio", list(DOMAINS), label_visibility="collapsed",
            help="Cada dominio tiene sus propios datos, su propia línea base y su propio estado "
                 "de desarrollo. Lo que cambia entre ellos no es la disciplina — un pronóstico no "
                 "vale nada hasta que le gana a una línea base fijada de antemano — sino qué es "
                 "esa línea base y si ya está construida.",
        )
        module_name, state = DOMAINS[choice]
        st.caption(state)
        st.divider()
        # Shared by all three domains, so it lives in the shell rather than a page:
        # a backtest queued from Baloto is still running while you look at cycling.
        jobs_ui.sidebar_status()
        st.divider()

    # On a phone the sidebar is an overlay behind the ☰ button, so the domain
    # selector and every data control are off screen. Without this line a phone
    # reader has no way to know the controls exist, let alone that they are
    # there; on a desktop the sidebar is visible and the line would be noise.
    mobile.phone_only(
        f"<strong>{choice}</strong> — toca ☰ arriba a la izquierda para cambiar de "
        "deporte o cargar tus datos."
    )

    # Imported here, not at module scope: Baloto's page pulls in statsforecast
    # and xgboost, and the cycling page has no use for either.
    importlib.import_module(module_name).render()


main()
