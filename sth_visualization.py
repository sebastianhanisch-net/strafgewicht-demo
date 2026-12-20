"""Plotly-Abbildungen (alle Achsen fest, damit Touch-Scrollen nicht am Diagramm hängt)."""

import numpy as np
import plotly.graph_objects as go

import sth_constants as C
import sth_erweiterung as E
import sth_evaluation as Ev

_ABSTAND_FARBEN = {1: "#fdba74", 2: "#fed7aa", 3: "#ffedd5", 4: "#fff7ed"}   # Zellen nach Wegabstand zur Gefahr (1 = ein Schritt entfernt)
_ABSTAND_FERN = "#ffffff"


def _fest(fig, **layout):
    fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", yanchor="top", y=-0.2, x=0), **layout)
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def zellen_kategorien(w, g):
    """Je Zelle des Rasters eine Kategorie: 0 Regal, 1 Gefahr, 2.. freie Zelle nach Wegabstand (2: Abstand 1, ..., 5: Abstand 4, 6: weiter weg)."""
    z = np.zeros((w.zeilen, w.spalten), dtype=int)
    for s, (r, c) in enumerate(w.zellen):
        if w.gefahr[s]:
            z[r, c] = 1
        else:
            z[r, c] = 2 + min(int(g[s]), 5) - 1 if g[s] <= 4 else 6
    return z


def build_karte(w, a, sicher=None):
    """Das Labyrinth: Regale grau, Gefahrzellen rot, freie Zellen nach Wegabstand zur Gefahr getönt, der geplante Weg als Linie (Start blau, Ziel grün).
    `a`: Auswertung; `sicher`: optional ein kürzester Weg ohne Gefahr (gestrichelt)."""
    g = E.gefahr_wegabstand(w)
    kat = zellen_kategorien(w, g)
    farben = [C.FARBE_WAND, C.FARBE_GEFAHR, _ABSTAND_FARBEN[1], _ABSTAND_FARBEN[2], _ABSTAND_FARBEN[3], _ABSTAND_FARBEN[4], _ABSTAND_FERN]
    k = len(farben)
    skala = []
    for i, f in enumerate(farben):
        skala += [[i / k, f], [(i + 1) / k, f]]
    text = np.full(kat.shape, "", dtype=object)
    for s, (r, c) in enumerate(w.zellen):
        if w.gefahr[s]:
            text[r, c] = "Gefahr"
        elif s == w.start:
            text[r, c] = "Start"
        elif s == w.ziel:
            text[r, c] = "Ziel"
        else:
            text[r, c] = f"{int(g[s])} Schritt(e) bis zur Gefahr" if g[s] < E.BIG else "keine Gefahr erreichbar"
    for (r, c), wand in np.ndenumerate(w.wand):
        if wand:
            text[r, c] = "Regal"
    fig = go.Figure(go.Heatmap(z=kat + 0.5, text=text, hoverinfo="text", colorscale=skala, zmin=0, zmax=k, showscale=False, xgap=2, ygap=2))
    if sicher:
        zs = [w.zellen[s] for s in sicher]
        fig.add_trace(go.Scatter(x=[c for _, c in zs], y=[r for r, _ in zs], mode="lines", name="kürzester sicherer Weg", line=dict(color="#6b7280", width=3, dash="dot")))
    zw = [w.zellen[s] for s in a.weg]
    fig.add_trace(go.Scatter(x=[c for _, c in zw], y=[r for r, _ in zw], mode="lines+markers", name="geplanter Weg", line=dict(color=C.FARBE_WEG, width=3),
                             marker=dict(size=5, color=C.FARBE_WEG)))
    r0, c0 = w.zellen[w.start]
    r1, c1 = w.zellen[w.ziel]
    fig.add_trace(go.Scatter(x=[c0], y=[r0], mode="markers+text", text=["Start"], textposition="middle center", name="Start", marker=dict(size=34, color=C.FARBE_START, symbol="square"),
                             textfont=dict(color="white", size=11)))
    fig.add_trace(go.Scatter(x=[c1], y=[r1], mode="markers+text", text=["Ziel"], textposition="middle center", name="Ziel", marker=dict(size=34, color=C.FARBE_ZIEL, symbol="square"),
                             textfont=dict(color="white", size=11)))
    gz = [w.zellen[s] for s in np.flatnonzero(w.gefahr)]
    fig.add_trace(go.Scatter(x=[c for _, c in gz], y=[r for r, _ in gz], mode="markers", name="Gefahr", marker=dict(size=26, color=C.FARBE_GEFAHR, symbol="x", line=dict(width=2, color="white"))))
    if a.ausgang == "kreis":
        rl, cl = zw[-1]
        fig.add_trace(go.Scatter(x=[cl], y=[rl], mode="markers", name="wartet (kreist)", marker=dict(size=22, color="rgba(0,0,0,0)", line=dict(width=3, color=C.FARBE_AUSGANG["kreis"]), symbol="circle")))
    fig.update_xaxes(visible=False, scaleanchor="y", scaleratio=1)
    fig.update_yaxes(visible=False, autorange="reversed")
    return _fest(fig, height=470)


def _wert_linien(segs, xmax):
    """Linienstücke (x, y) der Wertkurve V*(X) von X = 0 bis xmax aus den Segmenten (jedes Segment: V(x) = v − D_G·(x − x_k))."""
    xs, ys = [], []
    for k, s in enumerate(segs):
        bis = segs[k + 1].x if k + 1 < len(segs) else xmax
        a, b = s.x, min(bis, xmax)
        if a >= xmax:
            break
        xs += [a, b, None]
        ys += [s.v - s.dg * (a - s.x), s.v - s.dg * (b - s.x), None]
    return xs, ys


def build_wertkurve(w, segs, X, xstern=None, sicher_v=None, gefahr_linie=None, xmax=None):
    """Bild 2a: der Wert des Startzustands über der Strafe. Hülle V*(X) dick; bei p = 0 zusätzlich die beiden Geraden (sicherer Weg, Weg durch die nächste Gefahrzelle) und ihr Schnitt X*."""
    if xmax is None:
        xmax = 25.0 if w.p == 0 else 100.0
    fig = go.Figure()
    if sicher_v is not None:
        fig.add_trace(go.Scatter(x=[0, xmax], y=[sicher_v, sicher_v], mode="lines", name="sicherer Weg", line=dict(color=C.FARBE_ZIEL, width=2, dash="dash")))
    if gefahr_linie is not None:
        v0, steigung = gefahr_linie
        fig.add_trace(go.Scatter(x=[0, xmax], y=[v0, v0 + steigung * xmax], mode="lines", name="Weg durch die nächste Gefahrzelle", line=dict(color=C.FARBE_GEFAHR, width=2, dash="dash")))
    xs, ys = _wert_linien(segs, xmax)
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name="bester Wert V*(X)", line=dict(color=C.FARBE_WEG, width=4)))
    kn = [s for s in segs[1:] if s.x <= xmax]
    if kn:
        fig.add_trace(go.Scatter(x=[s.x for s in kn], y=[s.v for s in kn], mode="markers", name="Knickstelle (Politikwechsel)", marker=dict(size=9, color="#ffffff", line=dict(width=2, color="#111827"))))
    if xstern is not None and xstern > 0:
        fig.add_vline(x=xstern, line=dict(color=C.FARBE_GEFAHR, width=1.5), annotation_text=f"X* = {xstern:.2f}".replace(".", ","), annotation_position="top right")
    if X <= xmax:
        fig.add_vline(x=X, line=dict(color=C.FARBE_START, width=2, dash="dot"), annotation_text=f"gewählt: {X:g}".replace(".", ","), annotation_position="bottom right")
    fig.update_xaxes(title_text="Strafe X", range=[0, xmax])
    fig.update_yaxes(title_text="Wert des Starts (bester Weg)")
    return _fest(fig, height=360)


def build_treppe(segs, X):
    """Bild 2b: P(Gefahr) der jeweils besten Politik über der Strafe (logarithmische Achse, damit der lange Schwanz sichtbar bleibt). Große Stufen (Abfall >= 0,01) rot, winzige grau."""
    xmin, xmax = 0.4, C.XMAX_HUELLE
    xs, ys = [], []
    for k, s in enumerate(segs):
        a = max(s.x, xmin)
        b = min(segs[k + 1].x if k + 1 < len(segs) else xmax, xmax)
        xs += [a, b]
        ys += [s.pg, s.pg]
    fig = go.Figure(go.Scatter(x=xs, y=ys, mode="lines", name="P(Gefahr) der besten Politik", line=dict(color=C.FARBE_WEG, width=3, shape="hv")))
    st = Ev.stufen(segs)
    gross = [(x, d) for x, d in st if d >= C.STUFE_GROSS]
    klein = [(x, d) for x, d in st if d < C.STUFE_GROSS]
    pg_vor = {x: segs[k].pg for k, (x, _) in enumerate(st)}
    for liste, name, farbe in ((gross, f"große Stufe (Abfall ab {C.STUFE_GROSS:g})".replace(".", ","), C.FARBE_GEFAHR), (klein, "kleine Stufe", "#9ca3af")):
        if liste:
            fig.add_trace(go.Scatter(x=[x for x, _ in liste], y=[pg_vor[x] - d for x, d in liste], mode="markers", name=name,
                                     marker=dict(size=10, color=farbe, line=dict(width=1, color="#111827")),
                                     hovertext=[f"X = {x:.4g}: P(Gefahr) fällt um {d:.4f}" for x, d in liste], hoverinfo="text"))
    fig.add_vline(x=max(X, xmin), line=dict(color=C.FARBE_START, width=2, dash="dot"), annotation_text=f"gewählt: {X:g}".replace(".", ","), annotation_position="top right")
    fig.update_xaxes(title_text="Strafe X (logarithmisch)", type="log", range=[np.log10(xmin), np.log10(xmax)])
    fig.update_yaxes(title_text="P(Gefahr)", rangemode="tozero")
    return _fest(fig, height=330)


def _achse_gitter(fig):
    fig.update_xaxes(title_text="Strafe X", tickmode="array", tickvals=list(range(len(C.XS))), ticktext=[f"{x:g}".replace(".", ",") for x in C.XS], tickangle=-60)


def build_anteile(anteil, X):
    """Bild 3a: Anteil der Labyrinthe, deren geplanter Weg im Ziel, in der Gefahr oder im Kreis endet, über das Strafgitter (gestapelt). `anteil`: {'z','g','k'} -> Array über das Gitter."""
    fig = go.Figure()
    for a, name in (("z", "Ziel"), ("g", "Gefahr (Selbstmord)"), ("k", "kreist (Wartetrick)")):
        fig.add_trace(go.Bar(x=list(range(len(C.XS))), y=anteil[a], name=name, marker_color=C.FARBE_AUSGANG[{"z": "ziel", "g": "gefahr", "k": "kreis"}[a]],
                             hovertemplate="%{y:.3f}<extra>" + name + "</extra>"))
    fig.update_layout(barmode="stack")
    if X in C.XS:
        fig.add_vline(x=C.XS.index(X), line=dict(color=C.FARBE_START, width=2, dash="dot"))
    _achse_gitter(fig)
    fig.update_yaxes(title_text="Anteil der Labyrinthe", range=[0, 1])
    return _fest(fig, height=330)


def build_pgefahr_mittel(mittel, X):
    """Bild 3b: mittlere Wahrscheinlichkeit, in der Gefahr zu enden (exakt, mit Rutschen), über die Strafe für p = 0, 0,1, 0,2. `mittel`: {p: Array über das Gitter}."""
    fig = go.Figure()
    for i, (p, ys) in enumerate(mittel.items()):
        fig.add_trace(go.Scatter(x=list(range(len(C.XS))), y=ys, mode="lines+markers", name=f"p = {p:g}".replace(".", ","), line=dict(color=C.FARBE_LINIE[i], width=2.5), marker=dict(size=5)))
    if X in C.XS:
        fig.add_vline(x=C.XS.index(X), line=dict(color=C.FARBE_START, width=2, dash="dot"))
    _achse_gitter(fig)
    fig.update_yaxes(title_text="mittleres P(Gefahr)", rangemode="tozero")
    return _fest(fig, height=330)


def build_regret(kurven, X, eigene=None, xw=None):
    """Bild 4: mittlerer Regret über der gewählten Strafe für die wahre Strafe 20 und 100 (Mittel über die 400 Labyrinthe); `eigene`: Regret des gezeigten Labyrinths für die gewählte wahre Strafe."""
    fig = go.Figure()
    for i, (xw_, ys) in enumerate(kurven.items()):
        fig.add_trace(go.Scatter(x=list(range(len(C.XS))), y=ys, mode="lines+markers", name=f"wahre Strafe {xw_:g}".replace(".", ","), line=dict(color=C.FARBE_LINIE[i], width=2.5), marker=dict(size=5)))
    if eigene is not None:
        fig.add_trace(go.Scatter(x=list(range(len(C.XS))), y=eigene, mode="lines", name=f"dieses Labyrinth (wahre Strafe {xw:g})".replace(".", ","), line=dict(color="#111827", width=2, dash="dot")))
    if X in C.XS:
        fig.add_vline(x=C.XS.index(X), line=dict(color=C.FARBE_START, width=2, dash="dot"))
    _achse_gitter(fig)
    fig.update_yaxes(title_text="Regret (Schritt-Einheiten)", rangemode="tozero")
    return _fest(fig, height=330)
