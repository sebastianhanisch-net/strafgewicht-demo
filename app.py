"""Wie hoch muss die Strafe sein? Ein Roboter, eine Gefahrzelle und die Höhe der Strafe - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Sechstes Stück der Reihe „Reward-Design“. Ein Lagerroboter soll durch ein Labyrinth zum Ziel; manche Zellen sind gefährlich und kosten eine Strafe. Wie hoch muss sie sein, und was bringt mehr?

Lauffähig mit: streamlit run app.py
"""

import os

# BLAS auf einen Thread: muss vor dem ersten numpy-Import stehen (np.linalg.solve ist bei überbuchten Kernen sehr langsam).
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402

import sth_constants as C  # noqa: E402
import sth_evaluation as Ev  # noqa: E402
import sth_tabelle as T  # noqa: E402
import sth_urteile as U  # noqa: E402
import sth_visualization as V  # noqa: E402
from sth_layout import dunkles_design, kopf_css  # noqa: E402
from sth_presets import (  # noqa: E402
    bounds,
    hoch_geaendert,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)

st.set_page_config(page_title="Wie hoch muss die Strafe sein? – Sebastian Hanisch", layout="wide")


@st.cache_resource(show_spinner=False, max_entries=12)
def _welt(seed, p, absorbierend):
    return Ev.bau_welt(seed, p, absorbierend)


@st.cache_data(show_spinner=False, max_entries=12)
def _huelle(seed, p):
    return Ev.huelle(Ev.bau_welt(seed, p))


@st.cache_data(show_spinner=False, max_entries=24)
def _eigener_regret(seed, p, xw):
    """Regret des gezeigten Labyrinths über das ganze Strafgitter für die wahre Strafe xw (absorbierende Gefahr)."""
    w = Ev.bau_welt(seed, p)
    vstar = Ev.L.politik_iteration(w, Ev.bel(xw)).V[w.start]
    return [Ev.regret(w, X, xw, vstar) for X in C.XS]


def _z(x):
    return f"{x:g}".replace(".", ",")


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in sth_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("⚠️ Wie hoch muss die Strafe sein?")
st.markdown(
    """
Ein Lagerroboter soll durch ein **Labyrinth** zum Ziel; manche Zellen sind **gefährlich**. Die Gefahr steht hier nicht als Verbot, sondern als **Strafe** in der Belohnung: Wer eine Gefahrzelle betritt, verliert *X* Punkte.
Die Kernfrage: **Wie hoch muss *X* sein, damit der Roboter den sicheren Weg nimmt, und was bringt eine noch höhere Strafe?** Ohne Rutschen lässt sich die Mindeststrafe sogar ausrechnen.
Mit Rutschen gibt es keine einzelne Schwelle, und zu viel Strafe schadet. Dies ist das sechste Stück einer Reihe zum **Reward-Design** (die Belohnung als Stellschraube).

Weiter unten: **Wo liegt die Schwelle?**, **alle Labyrinthe**, **die wahre Strafe**, ein **🧮 Beispiel von Hand**, **🚧 Wo die Annahmen enden** und **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/strafe-zu-niedrig-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Ein Lagerroboter fährt durch ein Labyrinth zum Ziel. Manche Felder sind **gefährlich**: Wer sie betritt, zahlt eine Strafe, und die Fahrt endet. Weil jeder Schritt Punkte kostet, kann eine zu kleine Strafe den Roboter dazu bringen, **absichtlich** in die Gefahr zu fahren. Ohne Rutschen lässt sich die nötige Mindeststrafe ausrechnen. Mit rutschigem Boden gibt es keine einzelne Grenze, und eine sehr hohe Strafe kann dazu führen, dass der Roboter an einer Wand **wartet**, bis ihn ein Rutscher weiterträgt. Die Demo rechnet beides aus, ohne dass der Roboter etwas lernt. Die Aussagen gelten für die gemessenen Labyrinthe, nicht allgemein.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/strafe-zu-niedrig-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So ist die Demo aufgebaut", expanded=True):
    st.markdown(
        """
1. **Die Welt:** ein Raster aus 10 × 10 Zellen mit Regalen (etwa 22 %) und **5 % Gefahrzellen**; der Roboter startet unten links, das Ziel liegt oben rechts und bleibt ohne Gefahr erreichbar. Ein Schritt kostet 1, das Ziel gibt 10, die Gefahrzelle kostet *X*; Gefahr und Ziel beenden den Lauf.
2. **Das Rutschen** (Regler *p*): mit Wahrscheinlichkeit *p* wird der Roboter quer zur gewählten Richtung abgelenkt (je *p*/2 nach links oder rechts), nie rückwärts. Bei *p* = 0 geht er genau den Weg, den er plant.
3. **Der Roboter plant optimal:** keine Lernverfahren, sondern die exakte Lösung für jede Strafe. So sieht man, was die Belohnung bestellt, ohne Lernrauschen.
4. **Der geplante Weg** ist der Weg, den die beste Politik bei gewählten, nicht abgelenkten Schritten geht. Mit Rutschen zählt zusätzlich die exakt berechnete Wahrscheinlichkeit, im Ziel oder in der Gefahr zu enden.

Abschnitt 1 und 2 rechnen live für **ein** Labyrinth; Abschnitt 3 und 4 benutzen **vorgerechnete Tabellen** (400 Labyrinthe je *p*, Zufalls-Seeds 5000 bis 5199 und 8000 bis 8199).
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Beispiel zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    hoch_an = bool(st.session_state.get("hoch_toggle", False))
    x = st.select_slider("Strafe X für das Betreten einer Gefahrzelle", options=list(C.XS if hoch_an else C.X_REGLER), format_func=_z, key="x_slider",
                         help="Abzug beim Betreten einer Gefahrzelle. Zum Vergleich: ein Schritt kostet 1, das Ziel gibt 10. Strafen über 100 stehen in den weiteren Einstellungen (Wartetrick).")
    p = st.select_slider("Rutschen p", options=list(C.P_WERTE), format_func=_z, key="p_select",
                         help="Wahrscheinlichkeit, quer zur gewählten Richtung abgelenkt zu werden (je p/2 nach links und rechts). 0: der Roboter geht genau den geplanten Weg.")
    seed = st.number_input("Labyrinth (Zufalls-Seed)", *bounds("seed_input"), key="seed_input", step=1,
                           help="Aus dem Zufalls-Seed entstehen Regale und Gefahrzellen. Die vorgerechneten Tabellen nutzen 5000 bis 5199 und 8000 bis 8199.")
    st.button("🎲 Anderes Labyrinth", width="stretch", on_click=randomize_seed)
    with st.expander("Weitere Einstellungen"):
        xw = st.select_slider("Wahre Strafe (für den Regret)", options=list(C.XW_WERTE), format_func=_z, key="xw_select",
                              help="Was die Gefahr wirklich kostet. Der Regret misst, wie viel Wert dem Roboter verloren geht, weil er mit der gewählten Strafe statt mit der wahren plant (Abschnitt 4).")
        hoch = st.toggle("Strafen über 100 zeigen (150 bis 1000)", key="hoch_toggle", on_change=hoch_geaendert,
                         help="Sehr hohe Strafen: hier tritt der Wartetrick auf (Abschnitt 1 und 3).")
        weiter = st.toggle("Roboter läuft nach der Gefahr weiter", key="weiter_toggle",
                           help="Die Gefahrzelle beendet den Lauf nicht, sie kostet nur die Strafe je Betreten. Dann geht es um das Abkürzen durch die Gefahr, nicht darum, den Lauf dort zu beenden. Abschnitt 2 gilt nur für absorbierende Gefahr.")

sync_query_params({"x_slider": x, "p_select": p, "seed_input": int(seed), "xw_select": xw, "hoch_toggle": bool(hoch), "weiter_toggle": bool(weiter)})

seed = int(seed)
w = _welt(seed, float(p), not weiter)
a = Ev.auswerten(w, x)

# --- 1. Ein Labyrinth, ein Weg -------------------------------------------------------------------------------------------------------------------

st.markdown("## 1️⃣ Ein Labyrinth, ein Weg")
st.caption(f"Labyrinth {seed}: {w.n} erreichbare Zellen, {int(w.gefahr.sum())} Gefahrzellen (rot), Rutschen p = {_z(p)}, Strafe X = {_z(x)}"
           + ("; die Gefahr beendet den Lauf **nicht**." if weiter else "; die Gefahr beendet den Lauf."))
links, rechts = st.columns([3, 2])
with links:
    sicher = Ev.sicherer_weg(w) if (w.gefahr_absorbierend and p == 0) else None
    st.plotly_chart(V.build_karte(w, a, sicher), width="stretch", key="karte")
    st.caption("Schwarze Linie: der geplante Weg der besten Politik. Zellen sind nach ihrem Abstand zur Gefahr getönt (dunkler = näher, in Schritten bis zur nächsten Gefahrzelle). "
               + ("Grau gepunktet: ein kürzester Weg ohne Gefahrzelle. " if sicher else "")
               + "Mit Rutschen ist der Weg nur der **wahrscheinlichste**; der Roboter kann abgelenkt werden.")
with rechts:
    m1, m2 = st.columns(2)
    m1.metric("Geplanter Weg endet", C.AUSGANG_NAMEN[a.ausgang], delta=U.schritte(a.laenge), delta_color="off")
    m2.metric("P(Ziel)", U.zahl(a.pz, 3), delta="exakt, mit Rutschen" if p > 0 else "exakt", delta_color="off")
    m3, m4 = st.columns(2)
    if w.gefahr_absorbierend:
        m3.metric("P(Gefahr)", U.zahl(a.pg, 3), delta="Lauf endet in der Gefahr", delta_color="off")
    else:
        m3.metric("Gefahr-Eintritte", U.zahl(a.eintritte, 3), delta="erwartet, ohne Abzinsung", delta_color="off")
    m4.metric("Abstand zur Gefahr", f"{a.wegabstand if a.wegabstand < Ev.BIG else '–'}", delta="Schritte, kleinster auf dem Weg", delta_color="off")
    art, text = U.verdikt_weg(w, a, x)
    getattr(st, art)(text)
    st.caption(f"Wert des Starts unter der Strafe {_z(x)}: {U.zahl(a.v_start, 2)}. Der Weg ist der der besten Politik; unter gleich guten Aktionen gilt der kleinste Aktionsindex (Norden, Osten, Süden, Westen).")

st.markdown("---")

# --- 2. Wo liegt die Schwelle? ---------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Wo liegt die Schwelle?")
if not w.gefahr_absorbierend:
    st.info("Die Schwelle und die Wertkurve gelten für **absorbierende** Gefahr (die Gefahrzelle beendet den Lauf). Schalten Sie „Roboter läuft nach der Gefahr weiter“ in den weiteren Einstellungen aus, "
            "oder lesen Sie die Tabelle zum Weiterlaufen weiter unten.")
else:
    with st.spinner("Rechne die Wertkurve …"):
        segs = _huelle(seed, float(p))
    if p == 0:
        xs, m, n, v_sicher, gefahr_linie = U.schwelle_formel(w)
        fig = V.build_wertkurve(w, segs, x, xstern=xs, sicher_v=v_sicher, gefahr_linie=gefahr_linie)
        st.caption("Zwei Geraden über der Strafe: der **sichere Weg** (Wert hängt nicht von *X* ab) und der **Weg in die nächste Gefahrzelle** (fällt mit *X*). Die dicke Linie ist der bessere von beiden: die Wertkurve *V*\\*(*X*). Ihr Knick ist die Schwelle *X*\\*.")
    else:
        fig = V.build_wertkurve(w, segs, x)
        st.caption("Die dicke Linie ist der beste erreichbare Wert des Starts bei Strafe *X*. Sie besteht aus geraden Stücken (im Fachteil: konvex); jede Knickstelle (weißer Punkt) ist ein Wechsel der besten Politik.")
    st.plotly_chart(fig, width="stretch", key="wertkurve")
    if p > 0:
        st.markdown("**Wie sich die Gefahr mit der Strafe verringert**")
        st.plotly_chart(V.build_treppe(segs, x), width="stretch", key="treppe")
        st.caption("Jede Stufe ist ein Politikwechsel. Rot: große Stufen (P(Gefahr) fällt um mindestens 0,01), grau: kleine. Die Achse ist logarithmisch; der Wert bei Strafe 0 steht am linken Rand.")
    art, text = U.verdikt_schwelle(w, segs, x)
    getattr(st, art)(text)

st.markdown("---")

# --- 3. Alle Labyrinthe ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🗺️ Alle Labyrinthe")
st.caption("Vorgerechnete Tabelle: 400 Labyrinthe 10 × 10 mit 5 % Gefahr (Zufalls-Seeds 5000 bis 5199 und 8000 bis 8199), absorbierende Gefahr. Der gewählte Wert von *X* ist blau gestrichelt.")
dp = T.gitter(float(p))
anteil = {k: np.mean(dp["aus"] == k, axis=0) for k in "zgk"}
c1, c2 = st.columns(2)
with c1:
    st.markdown(f"**Wohin führt der geplante Weg (p = {_z(p)})?**")
    st.plotly_chart(V.build_anteile(anteil, x if x in C.XS else None), width="stretch", key="anteile")
with c2:
    st.markdown("**Wie oft endet der Roboter in der Gefahr?**")
    mittel = {q: T.gitter(q)["pg"].mean(axis=0) for q in C.P_WERTE}
    st.plotly_chart(V.build_pgefahr_mittel(mittel, x if x in C.XS else None), width="stretch", key="pgefahr")
st.caption("Links: Anteil der Labyrinthe, deren **geplanter Weg** im Ziel, in der Gefahr oder im Kreis endet. Rechts: mittlere Wahrscheinlichkeit, mit Rutschen in der Gefahr zu enden (exakt berechnet, für alle drei *p*).")
art, text = U.verdikt_verteilung(float(p), x)
getattr(st, art)(text)

st.markdown("---")

# --- 4. Die wahre Strafe ---------------------------------------------------------------------------------------------------------------------------

st.subheader("⚖️ Wenn die wahre Strafe anders ist")
st.caption(f"Der Roboter plant mit der Strafe *X*, aber die Gefahr kostet in Wahrheit {_z(xw)}. **Regret** = Wert des Starts bei bester Politik für die wahre Strafe minus Wert der Politik, die mit *X* geplant wurde, "
           "bewertet mit der wahren Strafe. Vorgerechnete Tabelle wie in Abschnitt 3 (p wie gewählt).")
kurven = {q: np.mean(dp["r20" if q == 20 else "r100"], axis=0) for q in C.XW_WERTE}
eigene = _eigener_regret(seed, float(p), xw) if w.gefahr_absorbierend else None
st.plotly_chart(V.build_regret(kurven, x if x in C.XS else None, eigene, xw), width="stretch", key="regret")
st.caption("Durchgezogen: Mittel über 400 Labyrinthe. Gepunktet: das gezeigte Labyrinth bei der gewählten wahren Strafe. Zu wenig Strafe kostet viel; sehr viel mehr Strafe als nötig kostet erst im Wartetrick-Bereich viel.")
art, text = U.verdikt_regret(float(p), x, xw)
getattr(st, art)(text)
zeilen = []
for q in C.P_WERTE:
    d = T.gitter(q)
    row = {"Rutschen p": _z(q)}
    for xw_, key in ((20, "r20"), (100, "r100")):
        sp = T.spaetestens(d[key] <= 0.1, xw_)
        ok = ~np.isnan(sp)
        row[f"wahre Strafe {xw_}: Regret ≤ 0,1 ab X (Hälfte der Labyrinthe / 9 von 10 / alle)"] = (
            f"{_z(float(np.percentile(sp[ok], 50)))} / {_z(float(np.percentile(sp[ok], 90)))} / {_z(float(sp[ok].max()))} (in {int(ok.sum())} von {d['n']})" if ok.any() else "–")
    zeilen.append(row)
st.dataframe(zeilen, hide_index=True, width="stretch")
st.caption("„Ab X“ heißt: kleinster Gitterwert, ab dem der Regret für alle größeren Gitterwerte bis zur wahren Strafe höchstens 0,1 beträgt.")

with st.expander("↪️ Wenn der Roboter nach der Gefahr weiterläuft (Messung)"):
    st.markdown(
        f"Die Gefahrzelle kostet *X* je Betreten, beendet den Lauf aber nicht: der Roboter kann **abkürzen**. Tabelle: erwartete Zahl der Gefahr-Eintritte (ohne Abzinsung) der besten Politik, Mittel über "
        f"{C.N_PRO_BLOCK} Labyrinthe (Zufalls-Seeds {C.WEITER_BLOCK} bis {C.WEITER_BLOCK + C.N_PRO_BLOCK - 1}), Spalten: Strafe *X*."
    )
    zeilen = []
    for q in C.P_WERTE:
        e = T.weiter(q)
        row = {"Rutschen p": _z(q)}
        for j, X in enumerate(C.WEITER_XS):
            row[f"X = {_z(X)}"] = U.zahl(float(np.nanmean(e[:, j])), 3)
        row["Ziel nicht sicher erreicht, bei X = 100 / 1000"] = " / ".join(f"{int(np.isnan(e[:, C.WEITER_XS.index(X0)]).sum())}" for X0 in (100, 1000)) + f" von {len(e)}"
        zeilen.append(row)
    st.dataframe(zeilen, hide_index=True, width="stretch")
    st.caption("„Ziel nicht sicher erreicht“: die beste Politik erreicht das Ziel vom Start aus nicht mit Wahrscheinlichkeit 1 (erwartete Schrittzahl nicht endlich), der Roboter bleibt also mit positiver Wahrscheinlichkeit hängen. "
               "Nur Block 5000 gemessen; die Mittel enthalten nur Labyrinthe, in denen das Ziel sicher erreicht wird.")

st.markdown("---")

with st.expander("🧮 Beispiel von Hand: die Schwelle und die Treppe"):
    st.markdown(
        r"""
**Schwelle ohne Rutschen.** Raster $8 \times 8$ ohne Regale, Start unten links, Ziel oben rechts, **eine** Gefahrzelle zwei Schritte vom Start entfernt. Der sichere Weg hat $n = 14$ Schritte, der Weg bis zur Gefahrzelle $m = 2$.
Mit $\gamma = 1$: sicher $-14 + 10 = -4$, in die Gefahr $-2 - X$. Gleichheit bei **$X^* = 14 - 10 - 2 = 2$**.
Mit $\gamma = 0{,}99$: sicher $-4{,}350208$, in die Gefahr $-1{,}99 - 0{,}99\,X$, also **$X^* = 2{,}384049$**. Bei $X = 3$ geht der Weg ins Ziel (14 Schritte), bei $X = 2$ noch in die Gefahr (2 Schritte).

**Treppe mit Rutschen.** Raster $2 \times 3$, oben links frei, oben Mitte Gefahr, oben rechts Ziel; unten Start, Mitte, rechts frei; $p = 0{,}2$, $\gamma = 1$. Die Politik „Start Osten, Mitte Osten, rechts Norden, oben links Süden“ hat im Start den Wert $26540/5329 = 4{,}98$
und die Wahrscheinlichkeit $721/5329 = 0{,}135$, in der Gefahr zu enden, unabhängig von $X$. Rechnet man alle $4^4 = 256$ deterministischen Politiken der vier freien Zustände aus, hat die obere Hülle **zwei Knickstellen bei $X = 11105/128 \approx 86{,}76$ und $X = 1525/16 \approx 95{,}31$**:
bei 86,76 weicht die Zelle oben links gegen die Wand aus, bei 95,31 wartet auch die mittlere Zelle an der Wand (**Wartetrick**) mit dem Wert $-125/16$ und $P(\text{Gefahr}) = 0$.

Die Tests `tests/test_algorithm.py` und `tests/test_oracle_strafhoehe.py` rechnen beides nach.
        """
    )

st.subheader("🚧 Wo die Annahmen enden")
_pg20 = {q: float(T.gitter(q)["pg"][:, T.spalte(20)].mean()) for q in (0.1, 0.2)}
st.markdown(
    f"""
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Ein Vehikel:** 10 × 10, 22 % Regale, 5 % Gefahrzellen, γ = 0,99, Schritt −1, Ziel +10 | Alle Zahlen gelten nur dafür. Andere Rastergrößen, Gefahrdichten, Abzinsungen und Rutschregeln sind in dieser Demo nicht gemessen; die Rutschregel `quer` ist die einzige. | – |
| **Die Formel gilt nur für absorbierende Gefahr, p = 0, Schritt −1 und Ziel +10, γ ≤ 1** | Mit Rutschen gibt es keine Formel, sondern die Treppe der Politikwechsel. Es zählt nur die nächste Gefahrzelle, nicht ihre Zahl. | Hülle der Wertkurve (Abschnitt 2) |
| **Der Roboter plant exakt** | Ein lernender Roboter ist hier nicht untersucht; ob er den Wartetrick findet, ist offen. | andere Stücke der Reihe |
| **Die Strafe ist ein Gewicht** | Mit Rutschen ist die Gefahr bei Strafe 20 im Mittel noch {U.zahl(_pg20[0.1], 3)} (p = 0,1) bzw. {U.zahl(_pg20[0.2], 3)} (p = 0,2) wahrscheinlich, und zu hohe Strafen lassen den Roboter warten. Eine **harte Grenze** statt eines Gewichts ist ein eigenes Thema. | Nebenbedingung statt Strafe (folgendes Stück der Reihe) |
| **Die wahre Strafe ist 20 oder 100** | Der Regret ist nur für diese beiden wahren Strafen gemessen. | – |
| **Der Abstand gilt für den geplanten Weg** | Das Besuchsmaß (wohin der Roboter mit Rutschen tatsächlich gerät) ist ein anderes Maß und liegt höher (siehe README). | – |
    """
)
st.markdown(
    """
**Verwandt:** [Value Iteration](https://sebastianhanisch-value-iteration-demo.streamlit.app/) (dieselbe exakte Lösung, mit einer Klippe der festen Strafe −100),
[Hart gegen weich](https://sebastianhanisch-hart-gegen-weich-demo.streamlit.app/) (eine Strafe auf einer Zeitsumme, kombinatorisch statt im Labyrinth),
[Bandit mit Budget](https://sebastianhanisch-bandit-budget-demo.streamlit.app/) (ein Budget statt einer Strafe) und
[Goodhart-Kurve](https://sebastianhanisch-goodhart-kurve-demo.streamlit.app/) (zu starke Optimierung einer Näherung).
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/strafe-zu-niedrig-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben ist ein Labyrinth mit Start, Ziel und Gefahrzellen, in dem jeder Schritt Punkte kostet und der Roboter manchmal quer rutscht, dazu die Höhe der Strafe $X$. Gesucht ist der Plan mit den im Mittel meisten Punkten und wie er sich ändert, wenn $X$ wächst.

| Symbol | Bedeutung |
|---|---|
| $X$, $X_w$ | gewählte und wahre Strafe |
| $p$ | Wahrscheinlichkeit, quer statt geradeaus zu rutschen |
| $n$, $m$ | Schritte des kürzesten sicheren Weges und bis zur nächsten Gefahrzelle |
| $X^*$ | Schwelle ohne Rutschen: ab dort ist der sichere Weg der beste |
| $V^*(X)$ | Wert des Starts unter dem besten Plan bei Strafe $X$ |
| $D_G$ | abgezinste Wahrscheinlichkeit, in der Gefahr zu enden |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/strafe-zu-niedrig-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Gegeben und gesucht.** Gegeben sind ein Raster mit Regalen, Start $s_0$, Ziel $z$ und einer Menge $G$ von Gefahrzellen; die Aktionen sind Norden, Osten, Süden, Westen. Mit Wahrscheinlichkeit $1 - p$ führt die gewählte Richtung aus, mit $p/2$ je Querrichtung.
Die Belohnung ist $-1$ je Schritt, $+10$ beim Betreten des Ziels, $-X$ beim Betreten einer Gefahrzelle; Ziel und Gefahr beenden den Lauf; Abzinsung $\gamma = 0{,}99$. Gesucht ist für jede Strafe $X$ die beste Politik $\pi_X$ und ihr Wert $V^*(X)$ im Start; sie wird exakt mit Politik-Iteration berechnet (Gleichstand: kleinster Aktionsindex).

| Symbol | Bedeutung |
|---|---|
| $X$, $X_w$ | gewählte und wahre Strafe |
| $p$ | Wahrscheinlichkeit, quer abgelenkt zu werden |
| $n$ | Länge des kürzesten Weges Start–Ziel ohne Gefahrzelle |
| $m$ | Schritte bis zur nächsten Gefahrzelle |
| $S_k = \sum_{j<k}\gamma^j$ | Summe der Abzinsungsfaktoren; für $\gamma = 1$ ist $S_k = k$ |
| $X^*$ | Schwelle: ab dort ist der sichere Weg optimal (nur $p = 0$) |
| $V_\pi(X)$ | Wert des Starts unter der Politik $\pi$ bei Strafe $X$ |
| $D_G(\pi)$ | abgezinste Wahrscheinlichkeit, in der Gefahr zu enden |

**Schwelle ohne Rutschen** (eigene Herleitung für dieses Vehikel, keine Fundstelle): der sichere Weg hat den Wert $V_{\text{sicher}} = -S_n + 10\,\gamma^{\,n-1}$, der Weg in die nächste Gefahrzelle $V_{\text{Gefahr}}(X) = -S_m - \gamma^{\,m-1} X$. Gleichheit bei

$$X^* = \max\!\Big(0,\ \frac{S_n - 10\,\gamma^{\,n-1} - S_m}{\gamma^{\,m-1}}\Big).$$

Für $\gamma = 1$ ist das $\max(0,\ n - 10 - m)$. Allgemein hängt die Schwelle nur an der Differenz $k = n - m$: $X^* = \max(0,\ \gamma S_k - 10\,\gamma^{k})$. Die Formel gilt für absorbierende Gefahr, $p = 0$, Schritt $-1$, Ziel $+10$, $\gamma \le 1$; es zählt nur die **nächste** Gefahrzelle.
Ab $X^*$ ändert sich der Weg nicht mehr: die Strafe wirkt nur über den Umweg, nicht über ihre Höhe.

**Wertkurve** (eigene Herleitung): für jede feste Politik $\pi$ ist $V_\pi(X) = V_\pi(0) - D_G(\pi)\,X$ eine Gerade, $D_G(\pi) = \mathbb{E}[\gamma^{\tau-1};\ \text{Gefahr}]$ mit der Zeit $\tau$ des Eintritts. Also ist

$$V^*(X) = \max_\pi \big(V_\pi(0) - D_G(\pi)\,X\big)$$

**konvex und stückweise linear**, die Steigung ist $-D_G$ der jeweils besten Politik, und $D_G$ fällt mit $X$. Ein Politikwechsel von $\pi$ zu $\pi'$ liegt bei
$X = \dfrac{V_\pi(0) - V_{\pi'}(0)}{D_G(\pi) - D_G(\pi')}$. Zur Unterscheidung: $D_G$ ist **abgezinst**; die Wahrscheinlichkeit $P(\text{Gefahr})$, die die App zeigt, ist nicht abgezinst. Beide fallen mit $X$.
Die App sucht die Knickstellen per Bisektion: ein Knick zählt, wenn $V^*(X')$ die Gerade der aktuellen Politik um mehr als $10^{-7}$ übersteigt (die Zahl der Knicke hängt an dieser Lücke).

**Regret:** $\operatorname{Regret}(X) = V^*_{X_w}(s_0) - V^{\pi_X}_{X_w}(s_0)$: Wert der besten Politik für die wahre Strafe minus Wert der bei $X$ optimalen Politik, bewertet mit der wahren Strafe.

**Wartetrick:** bei sehr hoher Strafe kann die beste Politik an einer Wand (Rand des Rasters oder Regal) stehen bleiben (gewählte Richtung gegen die Wand) oder zwischen zwei Zellen hin und her gehen und warten, bis ein Rutscher den Roboter weiterträgt; der geplante Weg kreist dann, obwohl das Ziel mit großer Wahrscheinlichkeit erreicht wird.

**Was die Literatur dazu sagt** (nur die genannten Stellen gelesen): Achiam u. a. (2017, Experiment `8.3`) testen in ihrer Umgebung feste Strafkoeffizienten 1, 5 und 50: 1 führte zu massiven Verletzungen der Nebenbedingung, 5 zu Politiken, die nie Belohnung lernen.
Tessler u. a. (2019, Abschnitt 5.2.4) beschreiben, dass sich ein fester Strafkoeffizient je Umgebung sehr unterschiedlich verhält. Beides sind Aussagen über andere Umgebungen und Lernverfahren und belegen keine Zahl dieser Demo.
Randløv und Alstrøm (1998) berichten ein verwandtes Phänomen mit umgekehrtem Vorzeichen: eine positive Belohnung wog die Strafe fürs Umfallen auf.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
