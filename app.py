import os
import streamlit as st
import streamlit.components.v1 as components

st.set_page_config(page_title="Berichterstattung und Manipulation", page_icon="📊", layout="wide")

QUELLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Modell_Berichterstattung_Manipulation.py")
REPO_URL = "https://github.com/NilsBauer01/Master"
DATEI_URL = REPO_URL + "/blob/main/Modell_Berichterstattung_Manipulation.py"
DATEINAME = "Modell_Berichterstattung_Manipulation.py"


@st.cache_resource
def lade_modell():
    """Lädt nur Modell-Engine und HTML-Bericht aus der Originaldatei (ohne Selbsttest, Plots, Jupyter)."""
    text = open(QUELLE, encoding="utf-8").read()
    teil1 = text[:text.index("# %% Selbsttest")]
    a = text.index("# %% Interface")
    b = text.index("def starte_interface")
    teil2 = "\n".join(z for z in text[a:b].splitlines()
                      if "ipywidgets" not in z and "IPython" not in z)
    ns = {"__name__": "modell"}
    exec(compile(teil1 + "\n" + teil2, QUELLE, "exec"), ns)
    return ns


@st.cache_data
def lade_quelltext():
    with open(QUELLE, encoding="utf-8") as f:
        return f.read()


M = lade_modell()
quelltext = lade_quelltext()
Parameter, kennzahlen, pruefe_parameter, bericht_html = (
    M["Parameter"], M["kennzahlen"], M["pruefe_parameter"], M["bericht_html"])

START = dict(beta=0.5, v_L=1.0, v_H=2.0, c=0.2, eps=0.1, alpha=0.6, sigma=0.2)
for k, v in START.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("c_max", 3.0)


def zuruecksetzen():
    for k, v in START.items():
        st.session_state[k] = v
    st.session_state["c_max"] = 3.0


def setze_c(feld):
    p = Parameter(**{k: float(st.session_state[k]) for k in START})
    if pruefe_parameter(p.kopie(c=1.0)):
        return
    k = kennzahlen(p)
    ziel = {"cbar": k["cbar"], "dv": p.dv, "pi": k["pi"]}[feld]
    if ziel > st.session_state["c_max"]:
        st.session_state["c_max"] = round(ziel * 1.2, 3)
    st.session_state["c"] = float(ziel)


with st.sidebar:
    st.header("Parameter")
    st.caption("Regler bewegen, die Ergebnisse rechts aktualisieren sich sofort.")
    st.slider("β (Anteil hochwertiger Projekte)", 0.01, 0.99, step=0.005, key="beta", format="%.3f")
    st.slider("v_L", 0.0, 5.0, step=0.01, key="v_L", format="%.3f")
    st.slider("v_H", 0.0, 6.0, step=0.01, key="v_H", format="%.3f")
    st.slider("c (Regimekosten)", 0.0, float(st.session_state["c_max"]), step=0.001, key="c", format="%.3f")
    st.slider("ε (Prüfungsfehler Typ H)", 0.0, 1.0, step=0.001, key="eps", format="%.3f")
    st.slider("α (Aufdeckung Manipulation)", 0.0, 1.0, step=0.001, key="alpha", format="%.3f")
    st.slider("σ (Sanktion)", 0.0, 3.0, step=0.005, key="sigma", format="%.3f")
    st.caption("Schnellauswahl für c")
    s1, s2, s3 = st.columns(3)
    s1.button("c = c̄", on_click=setze_c, args=("cbar",), use_container_width=True)
    s2.button("c = π", on_click=setze_c, args=("pi",), use_container_width=True)
    s3.button("c = Δv", on_click=setze_c, args=("dv",), use_container_width=True)
    st.button("Basiswerte", on_click=zuruecksetzen, use_container_width=True)

    st.divider()
    st.subheader("Quellcode")
    st.caption("Das vollständige Python-Skript zur Arbeit: ansehen, kopieren oder selbst ausführen.")
    st.download_button("⬇ Skript herunterladen (.py)", quelltext, file_name=DATEINAME,
                       mime="text/x-python", use_container_width=True, key="dl_sidebar")
    st.link_button("Skript auf GitHub öffnen", DATEI_URL, use_container_width=True)
    st.caption("Vollständige Ansicht zum Kopieren: Reiter „Vollständiges Skript“ oben.")

p = Parameter(**{k: float(st.session_state[k]) for k in START})
try:
    html_out = bericht_html(p)
except Exception as ex:
    html_out = f'<div style="color:#b00;font-family:sans-serif">Berechnung nicht möglich: {ex}</div>'

tab_dash, tab_code = st.tabs(["Dashboard", "Vollständiges Skript"])

with tab_dash:
    components.html(html_out, height=1900, scrolling=True)

with tab_code:
    st.markdown(
        "Hier ist das vollständige Python-Skript, mit dem alle Ergebnisse der Arbeit berechnet werden. "
        "Das Dashboard nutzt genau diese Datei. Über das Kopier-Symbol oben rechts im Codefeld "
        "lässt sich der gesamte Code kopieren."
    )
    c1, c2 = st.columns(2)
    c1.download_button("⬇ Skript herunterladen (.py)", quelltext, file_name=DATEINAME,
                       mime="text/x-python", use_container_width=True, key="dl_tab")
    c2.link_button("Auf GitHub öffnen", DATEI_URL, use_container_width=True)
    with st.expander("Selbst ausführen: Voraussetzungen"):
        st.markdown(
            "- Python 3.10 oder neuer\n"
            "- Pakete: `numpy`, `pandas`, `matplotlib`, `openpyxl`, `ipywidgets`, `ipython`\n"
            "- Das Skript ist in Zellen (`# %%`) gegliedert. Am einfachsten in Jupyter oder VS Code "
            "(Interactive Window) zellenweise ausführen. Der Rechenkern steht in der ersten Zelle."
        )
    st.code(quelltext, language="python", line_numbers=True)
