"""Orakel (DEMO-PLAYBOOK §12): unabhängiger Rechenweg für die Kernroutinen.

* Aufzählung aller deterministischen Politiken auf kleinen Rastern (3 x 3 und 4 x 4 mit Regalen), mit einem im Test neu geschriebenen Modell der Welt (nicht dem des Kerns): der optimale Wert
  je Zustand ist das Maximum über alle Politiken; die Politik-Iteration muss ihn treffen, und die Wertkurve V*(X) der Hülle muss die Hülle aller Geraden bis auf die Lücke 1e-7 treffen.
* Breitensuche im Test für n, m und die Schwellenformel in 40 Labyrinthen.
* Wertiteration als zweiter Löser."""

import itertools
from collections import deque

import numpy as np
import pytest

import sth_constants as C
import sth_erweiterung as E
import sth_evaluation as Ev
import sth_loeser as L
import sth_welt as W

RICHT = ((-1, 0), (0, 1), (1, 0), (0, -1))     # Norden, Osten, Süden, Westen


def modell(wand, start, ziel, gefahr, p, X, gamma=C.GAMMA, bonus=10.0):
    """Neu geschriebenes Modell: freie Zellen als Zustände (Ziel und Gefahr absorbierend, nicht als Zustand), Übergänge P[s, a, t] und erwartete Belohnung r[s, a];
    dazu r_g[s, a] = erwartete Gefahr-Eintritte (für die abgezinste Gefahrwahrscheinlichkeit D_G)."""
    zeilen, spalten = wand.shape
    zellen = [(r, c) for r in range(zeilen) for c in range(spalten) if not wand[r, c] and (r, c) not in gefahr and (r, c) != ziel]
    idx = {z: i for i, z in enumerate(zellen)}
    n = len(zellen)
    P = np.zeros((n, 4, n))
    r = np.zeros((n, 4))
    rg = np.zeros((n, 4))
    for s, (zr, zc) in enumerate(zellen):
        for a in range(4):
            for d, anteil in ((a, 1 - p), ((a + 1) % 4, p / 2), ((a - 1) % 4, p / 2)):
                nr, nc = zr + RICHT[d][0], zc + RICHT[d][1]
                ziel_z = (nr, nc) if (0 <= nr < zeilen and 0 <= nc < spalten and not wand[nr, nc]) else (zr, zc)
                rew = -1.0
                if ziel_z == ziel:
                    rew += bonus
                elif ziel_z in gefahr:
                    rew -= X
                    rg[s, a] += anteil
                if ziel_z in idx:
                    P[s, a, idx[ziel_z]] += anteil
                r[s, a] += anteil * rew
    return zellen, idx, P, r, rg, gamma


def alle_politiken(modell_, nur_start=False):
    """Wert jeder deterministischen Politik in jedem Zustand (N, n) und der abgezinsten Gefahrwahrscheinlichkeit D_G (N, n), per gestapelter Lösung."""
    zellen, idx, P, r, rg, gamma = modell_
    n = len(zellen)
    acts = np.array(list(itertools.product(range(4), repeat=n)), dtype=np.int64)    # (N, n)
    ar = np.arange(n)
    Pm = P[ar, acts]                                  # (N, n, n)
    A = np.eye(n)[None] - gamma * Pm
    V = np.linalg.solve(A, r[ar, acts][..., None])[..., 0]
    D = np.linalg.solve(A, rg[ar, acts][..., None])[..., 0]
    return acts, V, D


KLEIN = np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=bool)
VIER = np.array([[1, 0, 0, 0], [1, 1, 0, 1], [1, 0, 0, 1], [0, 0, 0, 1]], dtype=bool)   # 9 freie Zellen, davon Ziel (0,3), Gefahr (2,1): 7 Zustände


def _welten():
    drei = E.setze_gefahr(W.baue_welt(KLEIN, p=0.0), [(1, 1)])
    vier = E.setze_gefahr(W.baue_welt(VIER, p=0.0), [(2, 1)])
    return {"3x3": (KLEIN, (1, 1)), "4x4": (VIER, (2, 1))}, {"3x3": drei, "4x4": vier}


@pytest.mark.parametrize("name,p,X", [("3x3", 0.2, 5.0), ("3x3", 0.0, 1.0), ("4x4", 0.1, 3.0), ("4x4", 0.1, 40.0), ("4x4", 0.2, 0.0)])
def test_politik_iteration_trifft_den_optimalen_wert_der_aufzaehlung(name, p, X):
    waende, kern = _welten()
    wand, gef = waende[name]
    zeilen, spalten = wand.shape
    start, ziel = (zeilen - 1, 0), (0, spalten - 1)
    zellen, idx, P, r, rg, gamma = mod = modell(wand, start, ziel, {gef}, p, X)
    assert len(zellen) == 7
    acts, V, D = alle_politiken(mod)
    w = kern[name].mit_rutschen(p)
    s = L.politik_iteration(w, Ev.bel(X))
    for zelle, i in idx.items():
        assert s.V[w.zustand(zelle)] == pytest.approx(V[:, i].max(), abs=1e-9), zelle
    # die Politik-Iteration liefert eine Politik, deren Wert in jedem Zustand der optimale ist
    pi_test = np.array([int(s.pi[w.zustand(z)]) for z in zellen])
    gleiche = np.flatnonzero((acts == pi_test).all(axis=1))
    assert len(gleiche) == 1
    assert V[gleiche[0]] == pytest.approx(V.max(axis=0), abs=1e-8)


@pytest.mark.parametrize("name,p", [("3x3", 0.1), ("4x4", 0.1), ("4x4", 0.2)])
def test_huelle_liegt_unter_dem_wahren_optimum_um_hoechstens_die_luecke(name, p):
    """V*(X) des Startzustands aus der Aufzählung aller Geraden V_π(0) − D_G·X (γ = 0,99): die Segmente der Hülle liegen nie darüber und höchstens 1e-6 darunter, X von 0 bis 3000."""
    waende, kern = _welten()
    wand, gef = waende[name]
    zeilen, spalten = wand.shape
    mod = modell(wand, (zeilen - 1, 0), (0, spalten - 1), {gef}, p, 0.0)
    acts, V, D = alle_politiken(mod)
    i0 = mod[1][(zeilen - 1, 0)]
    v0, dg = V[:, i0], D[:, i0]
    w = kern[name].mit_rutschen(p)
    segs = Ev.huelle(w)
    assert len(segs) >= 2
    for X in list(np.linspace(0, 50, 101)) + list(np.linspace(50, 3000, 60)):
        if any(abs(X - s.x) <= 1e-4 * max(1.0, X) for s in segs):
            continue                                   # nie genau auf einer Knickstelle prüfen (die Knickstelle ist nur auf 1e-6 relativ gesucht)
        wahr = float((v0 - dg * X).max())
        k = max(i for i, s in enumerate(segs) if s.x <= X + 1e-12)
        hulle_wert = segs[k].v - segs[k].dg * (X - segs[k].x)
        assert hulle_wert <= wahr + 1e-9
        assert wahr - hulle_wert <= 5e-7, (X, wahr, hulle_wert)
    # die Geraden der Hülle gehören zu echten Politiken: (V(0), D_G) kommt in der Aufzählung vor
    for s in segs:
        v_seg0 = s.v + s.dg * s.x
        assert np.min(np.abs(v0 - v_seg0) + np.abs(dg - s.dg)) < 1e-7


def test_p0_schwelle_der_formel_gleich_der_aufzaehlung_im_3x3():
    """Ohne Rutschen, 3 x 3 mit Gefahr in der Mitte und Zielbelohnung 0,5 (damit die Schwelle über 0 liegt): die Strafe, ab der keine gefährliche Gerade mehr besser ist als die beste sichere,
    liegt bei der Formel (n = 4 Schritte außen herum, m = 2 Schritte bis zur Mitte)."""
    waende, kern = _welten()
    wand, gef = waende["3x3"]
    w = kern["3x3"]
    g = C.GAMMA
    s = lambda k: (1 - g ** k) / (1 - g)  # noqa: E731
    soll = (s(4) - 0.5 * g ** 3 - s(2)) / g
    assert soll > 1.0
    xs, m, n = E.x_formel(w, g, ziel=0.5)
    assert (m, n) == (2, 4) and xs == pytest.approx(soll, abs=1e-12)
    mod0 = modell(wand, (2, 0), (0, 2), {gef}, 0.0, 0.0, bonus=0.5)
    acts, V, D = alle_politiken(mod0)
    i0 = mod0[1][(2, 0)]
    v0, dg = V[:, i0], D[:, i0]
    sicher = dg < 1e-12                    # Politiken, die vom Start aus nie in die Gefahr laufen
    assert sicher.any() and (~sicher).any()
    v_sicher = v0[sicher].max()
    xgrid = np.linspace(0, 6, 60001)
    gefaehrlich = np.max(v0[~sicher][None, :] - dg[~sicher][None, :] * xgrid[:, None], axis=1)
    erste = xgrid[np.argmax(gefaehrlich <= v_sicher)]
    assert erste == pytest.approx(soll, abs=2e-4)


# --- Breitensuche im Test: n, m und die Schwellenformel ---------------------------------------------------------------------------------------------

def _bfs(wand, quelle, sperre):
    zeilen, spalten = wand.shape
    d = {quelle: 0}
    q = deque([quelle])
    while q:
        r, c = q.popleft()
        for dr, dc in RICHT:
            t = (r + dr, c + dc)
            if 0 <= t[0] < zeilen and 0 <= t[1] < spalten and not wand[t] and t not in sperre and t not in d:
                d[t] = d[(r, c)] + 1
                q.append(t)
    return d


@pytest.mark.parametrize("seed", range(5000, 5040))
def test_formel_stimmt_mit_der_unabhaengigen_breitensuche_ueberein(seed):
    w = Ev.bau_welt(seed, 0.0)
    gef = {w.zellen[i] for i in np.flatnonzero(w.gefahr)}
    start, ziel = w.zellen[w.start], w.zellen[w.ziel]
    n = _bfs(w.wand, start, gef)[ziel]
    ms = []
    for h in gef:
        d = _bfs(w.wand, start, gef - {h})
        if h in d:
            ms.append(d[h])
    m = min(ms)
    g = C.GAMMA
    s = lambda k: (1 - g ** k) / (1 - g)  # noqa: E731
    soll = max(0.0, (s(n) - 10 * g ** (n - 1) - s(m)) / g ** (m - 1))
    xs, m_, n_ = E.x_formel(w, g)
    assert (m_, n_) == (m, n)
    assert xs == pytest.approx(soll, abs=1e-12)
    # die Formel mit allen Gefahrzellen gleich der mit der nächsten
    alle = max(max(0.0, (s(n) - 10 * g ** (n - 1) - s(mh)) / g ** (mh - 1)) for mh in ms)
    assert alle == pytest.approx(soll, abs=1e-12)


# --- zweiter Löser -----------------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("seed,p,X", [(5000, 0.0, 2.0), (5003, 0.1, 5.0), (5080, 0.2, 20.0), (8012, 0.1, 100.0)])
def test_politik_iteration_gleich_wertiteration(seed, p, X):
    w = Ev.bau_welt(seed, p)
    pi_ = L.politik_iteration(w, Ev.bel(X))
    vi = L.wertiteration(w, Ev.bel(X), tol=1e-11)
    assert np.abs(pi_.V - vi.V).max() < 1e-7
    # die Wertiteration kommt ebenfalls auf einen Weg mit demselben Ausgang
    assert E.geplanter_weg(w, pi_.pi)[1] == E.geplanter_weg(w, vi.pi)[1]
