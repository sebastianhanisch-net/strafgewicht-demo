"""Auswertung der Demo: der geplante Weg bei einer Strafe, die exakte Wertkurve (Hülle) mit ihren Knickstellen, der Regret unter der wahren Strafe und die
Zeilen der vorgerechneten Tabellen. Alles exakt (Politik-Iteration, kein Lerner); die Labyrinthe und Löser sind die Kopien des Reward-Design-Kerns
(`sth_welt.py`, `sth_loeser.py`, `sth_erweiterung.py`, Zufall SplitMix64 in `sth_rng.py`).

Begriffe: V*(X) ist der Wert des Startzustands unter der besten Politik für die Strafe X. Er ist konvex und stückweise linear; die Steigung ist −D_G, die
abgezinste Wahrscheinlichkeit, in einer Gefahrzelle zu enden (eigene Herleitung für dieses Vehikel)."""

from collections import namedtuple
from dataclasses import dataclass

import numpy as np

import sth_constants as C
import sth_erweiterung as E
import sth_loeser as L
import sth_welt as W

PG = W.Belohnung(schritt=0.0, ziel=0.0, gefahr=-1.0, gamma=1.0)            # zählt die Gefahr-Eintritte (ohne Abzinsung)
ZAEHLE_ZIEL = W.Belohnung(schritt=0.0, ziel=1.0, gefahr=0.0, gamma=1.0)
DG = W.Belohnung(schritt=0.0, ziel=0.0, gefahr=-1.0, gamma=C.GAMMA)        # abgezinste Gefahrwahrscheinlichkeit: die Steigung von V*(X) ist −D_G
BIG = E.BIG
AUS_KURZ = {"ziel": "z", "gefahr": "g", "kreis": "k"}
KURZ_AUS = {v: k for k, v in AUS_KURZ.items()}

Segment = namedtuple("Segment", "x pg pz v exakt dg ausgang ln")


def bel(X, schritt=C.SCHRITT, gamma=C.GAMMA, ziel=C.ZIEL):
    """Belohnung des Vehikels mit der Strafe X für das Betreten einer Gefahrzelle."""
    return W.Belohnung(schritt, ziel, gefahr=float(X), gamma=gamma)


def bau_welt(seed, p, absorbierend=True):
    """Labyrinth 10 x 10 mit 5 % Gefahrzellen (Gefahr-Seed = Seed + 777), Rutschen `quer` mit Wahrscheinlichkeit p."""
    return W.neue_welt(C.RASTER, seed=int(seed), anteil=C.WAND_ANTEIL, p=float(p), gefahr_anteil=C.GEFAHR_ANTEIL, gefahr_absorbierend=bool(absorbierend))


def absorbiert(w, pi):
    """(P(Ziel), P(Gefahr)) vom Start aus unter einer stationären Politik, exakt über 13 Quadrierungen der Übergangsmatrix (8192 Schritte). Bei nicht absorbierender
    Gefahr gibt es keine Absorption in der Gefahr: P(Gefahr) ist dann 0 und ohne Bedeutung (dort zählt die Zahl der Eintritte)."""
    pm = L._politik_matrix(pi, w.n)
    A = np.einsum("sa,sat->st", pm, w.P)
    for _ in range(13):
        A = A @ A
    pz = float(A[w.start, w.ziel])
    pg = float(A[w.start, w.gefahr].sum()) if w.gefahr_absorbierend else 0.0
    return pz, pg


@dataclass(frozen=True)
class Auswertung:
    x: float
    pi: np.ndarray
    v_start: float
    pz: float
    pg: float
    weg: tuple
    ausgang: str            # 'ziel' | 'gefahr' | 'kreis'
    laenge: int
    wegabstand: int         # kleinster Wegabstand (Schritte bis zur Gefahrzelle) auf dem geplanten Weg
    manhattan: int          # kleinster Manhattan-Abstand auf dem geplanten Weg
    eintritte: float        # nur bei nicht absorbierender Gefahr: erwartete Zahl der Eintritte (nan: das Ziel wird vom Start aus nicht sicher erreicht)


def auswerten(w, X):
    """Optimale Politik für die Strafe X (Politik-Iteration, Gleichstand: kleinster Aktionsindex) und alles, was die App zeigt."""
    s = L.politik_iteration(w, bel(X))
    pz, pg = absorbiert(w, s.pi)
    weg, ausgang = E.geplanter_weg(w, s.pi)
    g, man = E.gefahr_wegabstand(w), E.manhattan_gefahr(w)
    ga, ma = E.weg_abstand(w, weg, ausgang, g, man)
    ein = float("nan") if w.gefahr_absorbierend else E.eintritte(w, s.pi)
    return Auswertung(float(X), s.pi, float(s.V[w.start]), pz, pg, tuple(int(z) for z in weg), ausgang, len(weg) - 1, ga, ma, ein)


def regret(w, X, X_w, vstar=None):
    """Regret unter der wahren Strafe X_w: Wert der besten Politik für X_w minus Wert der Politik, die bei der gewählten Strafe X optimal ist, bewertet mit X_w."""
    if vstar is None:
        vstar = L.politik_iteration(w, bel(X_w)).V[w.start]
    pi = L.politik_iteration(w, bel(X)).pi
    return float(vstar - L.bewerte(w, bel(X_w), pi)[w.start])


def x_ziel(w, hi=400.0, tol=1e-6):
    """Kleinste Strafe, ab der der geplante Weg mit Wahrscheinlichkeit über 0,5 im Ziel endet (Bisektion; 0, wenn schon ohne Strafe; nan, wenn nicht bis `hi`)."""
    def ok(X):
        return absorbiert(w, L.politik_iteration(w, bel(X)).pi)[0] > C.SCHWELLE_ZIEL
    if ok(0.0):
        return 0.0
    if not ok(hi):
        return float("nan")
    lo = 0.0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return hi


def x_bisektion(w, lo=0.0, hi=300.0, tol=1e-7, schritt=C.SCHRITT, gamma=C.GAMMA):
    """Schwelle bei p = 0 durch Bisektion: kleinste Strafe, ab der die optimale Politik das Ziel erreicht (Gegenprobe zur Formel)."""
    def ok(X):
        return L.absorption(w, L.politik_iteration(w, bel(X, schritt, gamma)).pi)[w.start] > C.SCHWELLE_ZIEL
    if ok(lo):
        return 0.0
    if not ok(hi):
        return float("nan")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return hi


def weg_bei_gleichstand(w, X, wahl="klein"):
    """Geplanter Weg der bei X optimalen Politik, wenn unter gleich guten Aktionen (Toleranz 1e-9) die mit dem kleinsten (`klein`, Regel der Demo) oder dem größten (`gross`)
    Aktionsindex gewählt wird: (Weg, Ausgang). Für p = 0 hängt der Weg an dieser Regel, wenn mehrere gleich lange Wege gleich viel wert sind."""
    Q = L.politik_iteration(w, bel(X)).Q
    if wahl == "klein":
        pi = L.greedy(Q)
    else:
        pi = 3 - L.optimale_menge(Q)[:, ::-1].argmax(axis=1)
    return E.geplanter_weg(w, pi)


def besuchsabstand(w, pi, man, T=400, schwelle=C.BESUCH_SCHWELLE):
    """Besuchsmaß der Messreihe 4: kleinster Manhattan-Abstand zur Gefahr unter den Zellen, die der Roboter MIT Rutschen in den ersten T Schritten mit erwarteter Besuchszahl >= schwelle besucht (99: keine)."""
    v = L.besuche(w, pi, T)
    sel = (v >= schwelle) & ~w.gefahr
    return int(man[sel].min()) if sel.any() else 99


# --- Die Hülle V*(X) ---------------------------------------------------------------------------------------------------------------------------

def linie(w, X):
    """Die Gerade der bei X optimalen Politik: (Politik-Iteration, V, P(Gefahr), P(Ziel), exakt?, D_G, Ausgang, Weglänge). P(Gefahr) und P(Ziel) über das lineare System
    für eigentliche Politiken (exakt), sonst über die Quadrierung."""
    s = L.politik_iteration(w, bel(X))
    try:
        pg = float(L.bewerte(w, PG, s.pi)[w.start])
        pz = float(L.bewerte(w, ZAEHLE_ZIEL, s.pi)[w.start])
        exakt = True
    except ValueError:
        pz, pg = absorbiert(w, s.pi)
        exakt = False
    dg = float(L.bewerte(w, DG, s.pi)[w.start])
    weg, aus = E.geplanter_weg(w, s.pi)
    return s, float(s.V[w.start]), pg, pz, exakt, dg, aus, len(weg) - 1


def huelle(w, xmax=C.XMAX_HUELLE, luecke=C.HUELLE_LUECKE):
    """Segmente der Wertkurve V*(X) von X = 0 bis xmax. Jedes Segment: ab X die Politik mit ihrer Geraden V(X') = V(X) − D_G·(X' − X); die nächste Knickstelle ist die
    Stelle, an der V*(X') die Gerade um mehr als `luecke` übersteigt (Bisektion auf 1e-6 relativ). Liste von `Segment` (x, pg, pz, v, exakt, dg, ausgang, ln = Weglänge)."""
    X = 0.0
    segs = []
    while True:
        s, v, pg, pz, ex, dg, aus, ln = linie(w, X)
        segs.append(Segment(X, pg, pz, v, ex, dg, aus, ln))

        def ueber(Xq):
            return L.politik_iteration(w, bel(Xq)).V[w.start] > v - dg * (Xq - X) + luecke
        if not ueber(xmax):
            break
        lo, hi = X, xmax
        while hi - lo > 1e-6 * max(1.0, hi):
            mid = 0.5 * (lo + hi)
            if ueber(mid):
                hi = mid
            else:
                lo = mid
        X = hi + 1e-6 * max(1.0, hi)
        if len(segs) > 200:
            break
    return segs


def stufen(segs):
    """Die Stufen der Treppe: Liste (X der Knickstelle, Abfall von P(Gefahr) an dieser Stelle)."""
    return [(float(segs[k + 1].x), float(segs[k].pg - segs[k + 1].pg)) for k in range(len(segs) - 1)]


def treppe_kennzahlen(segs):
    """Kennzahlen einer Hülle: Zahl der Knickstellen, letzte Knickstelle, winzige (< 0,001) und große (>= 0,01) Stufen, Anteil der größten Stufe am gesamten Abfall von P(Gefahr)
    (nan, wenn P(Gefahr) nicht fällt), Beginn des Wartetricks (Weg kreist bei P(Ziel) > 0,5; nan: nicht bis X_max) und letztes Segment mit Weg ins Ziel ohne Kreisen."""
    st = stufen(segs)
    abf = np.array([d for _, d in st]) if st else np.zeros(0)
    gesamt = float(segs[0].pg - segs[-1].pg)
    k_wait = next((k for k, s in enumerate(segs) if s.ausgang == "kreis" and s.pz > C.SCHWELLE_ZIEL), None)
    k_ziel = [k for k, s in enumerate(segs) if s.ausgang == "ziel"]
    return {
        "knicke": len(segs) - 1,
        "x_letzte": float(segs[-1].x),
        "winzig": int((abf < C.STUFE_WINZIG).sum()),
        "gross": int((abf >= C.STUFE_GROSS).sum()),
        "haupt_anteil": float(abf.max() / gesamt) if len(abf) and gesamt > 1e-9 else float("nan"),
        "x_wartetrick": float(segs[k_wait].x) if k_wait is not None else float("nan"),
        "x_ziel_letzte": float(segs[k_ziel[-1]].x) if k_ziel else float("nan"),
        "pg_ziel_letzte": float(segs[k_ziel[-1]].pg) if k_ziel else float("nan"),
        "pg_ende": float(segs[-1].pg),
    }


def segment_bei(segs, X):
    """Das Segment, in dem die Strafe X liegt (das letzte mit x <= X)."""
    k = 0
    for i, s in enumerate(segs):
        if s.x <= X + 1e-12:
            k = i
    return segs[k]


# --- Zeilen der vorgerechneten Tabellen ---------------------------------------------------------------------------------------------------------

def _runde(x, n=6):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def gitter_zeile(seed, p):
    """Ein Labyrinth über das Strafgitter XS: Ausgang des geplanten Weges, P(Ziel), P(Gefahr), Regret unter den wahren Strafen 20 und 100, kleinster Wegabstand und Weglänge,
    dazu Schwelle X_ziel (Bisektion), Formel X* (nur p = 0), Maximin-Wegabstand D_max, Wegabstand der Gefahr vom Start und Besuchsmaß bei X = 20."""
    w = bau_welt(seed, p)
    g, man = E.gefahr_wegabstand(w), E.manhattan_gefahr(w)
    vstar = {xw: L.politik_iteration(w, bel(xw)).V[w.start] for xw in C.XW_WERTE}
    aus, pz, pg, r20, r100, gmin, lang = [], [], [], [], [], [], []
    bes = 99
    for X in C.XS:
        s = L.politik_iteration(w, bel(X))
        a, b = absorbiert(w, s.pi)
        weg, ausgang = E.geplanter_weg(w, s.pi)
        gm, _ = E.weg_abstand(w, weg, ausgang, g, man)
        aus.append(AUS_KURZ[ausgang])
        pz.append(_runde(a))
        pg.append(_runde(b))
        r20.append(_runde(vstar[20] - L.bewerte(w, bel(20), s.pi)[w.start]))
        r100.append(_runde(vstar[100] - L.bewerte(w, bel(100), s.pi)[w.start]))
        gmin.append(int(gm))
        lang.append(len(weg) - 1)
        if X == C.BESUCH_X:
            bes = besuchsabstand(w, s.pi, man)
    return {"seed": int(seed), "aus": "".join(aus), "pz": pz, "pg": pg, "r20": r20, "r100": r100, "gmin": gmin, "laenge": lang, "bes20": bes,
            "xz": _runde(x_ziel(w)), "xform": _runde(E.x_formel(w, C.GAMMA)[0]) if p == 0 else None,
            "dmax": int(E.maximin_abstand(w, g)), "gstart": int(g[w.start])}


def huelle_zeile(seed, p):
    """Eine Hülle bis X = 3000 in kompakter Form: Liste [x, P(Gefahr), P(Ziel), Ausgang (z/g/k), Weglänge, exakt (0/1)] je Segment."""
    segs = huelle(bau_welt(seed, p))
    return {"seed": int(seed), "segs": [[_runde(s.x, 5), _runde(s.pg, 6), _runde(s.pz, 6), AUS_KURZ[s.ausgang], int(s.ln), int(s.exakt)] for s in segs]}


def segs_aus_zeile(zeile):
    """Umkehrung von `huelle_zeile` (v und D_G fehlen; sie werden für die Kennzahlen nicht gebraucht)."""
    return [Segment(x, pg, pz, float("nan"), bool(ex), float("nan"), KURZ_AUS[a], ln) for x, pg, pz, a, ln, ex in zeile["segs"]]


def weiter_zeile(seed, p):
    """Nicht absorbierende Gefahr: erwartete Zahl der Gefahr-Eintritte (ohne Abzinsung) der optimalen Politik je Strafe aus WEITER_XS (None: das Ziel wird vom Start aus nicht sicher erreicht)."""
    w = bau_welt(seed, p, absorbierend=False)
    ein = []
    for X in C.WEITER_XS:
        s = L.politik_iteration(w, bel(X))
        ein.append(_runde(E.eintritte(w, s.pi), 6))
    return {"seed": int(seed), "ein": ein}


def sicherer_weg(w):
    """Ein kürzester Weg vom Start zum Ziel, der keine Gefahrzelle betritt (Zustandsfolge; unter gleich kurzen die Richtung mit dem kleinsten Aktionsindex). Leer, wenn es keinen gibt."""
    d = E._bfs(w, w.ziel, sperre=w.gefahr)
    if d[w.start] < 0:
        return []
    weg, s = [w.start], w.start
    while s != w.ziel:
        s = next(int(w.geometrie[s, k]) for k in range(4) if int(w.geometrie[s, k]) != s and d[int(w.geometrie[s, k])] == d[s] - 1)
        weg.append(s)
    return weg


# --- Ergänzungen nach der Aussagenprüfung ---------------------------------------------------------------------------------------------------------

def kreis_art(w, a):
    """Wie der geplante Weg kreist: 'rand' (bleibt stehen, die gewählte Richtung führt aus dem Raster), 'regal' (bleibt stehen, die Richtung führt in ein Regal),
    'pendeln' (Zyklus aus mindestens zwei Zellen); None, wenn der Weg nicht kreist."""
    if a.ausgang != "kreis":
        return None
    weg = list(a.weg)
    i = weg.index(weg[-1])
    if len(weg) - 1 - i >= 2:
        return "pendeln"
    s = weg[-1]
    r, c = w.zellen[s]
    dr, dc = W._SCHRITT[int(a.pi[s])]
    return "rand" if not (0 <= r + dr < w.zeilen and 0 <= c + dc < w.spalten) else "regal"


def stufen_anteile(segs):
    """(Zahl der Stufen, Zahl der winzigen, Zahl der großen) einer Hülle; winzig: Abfall von P(Gefahr) unter C.STUFE_WINZIG, groß: mindestens C.STUFE_GROSS."""
    abf = np.array([d for _, d in stufen(segs)])
    return len(abf), int((abf < C.STUFE_WINZIG).sum()), int((abf >= C.STUFE_GROSS).sum())


def luecken_zeile(seed, p):
    """Ein Labyrinth: Zahl der Knickstellen und der großen Stufen der Hülle bis X = 3000 für jede Lücke aus C.LUECKEN."""
    w = bau_welt(seed, p)
    knicke, gross = [], []
    for luecke in C.LUECKEN:
        segs = huelle(w, luecke=luecke)
        knicke.append(len(segs) - 1)
        gross.append(stufen_anteile(segs)[2])
    return {"seed": int(seed), "knicke": knicke, "gross": gross}
