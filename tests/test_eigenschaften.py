"""Eigenschaften (DEMO-PLAYBOOK §5, Schicht „Eigenschaften“): Aussagen, die für jedes Labyrinth der Stichprobe gelten müssen, über viele Seeds geprüft."""

import numpy as np
import pytest

import sth_constants as C
import sth_erweiterung as E
import sth_evaluation as Ev
import sth_loeser as L
import sth_welt as W

SEEDS = list(range(5000, 5030))


@pytest.mark.parametrize("seed", SEEDS)
def test_plateau_ab_der_schwelle_aendert_sich_der_weg_nicht(seed):
    """Ohne Rutschen: bei X* + 0,001, + 1, + 50 und 1000 ist der geplante Weg derselbe und endet im Ziel (Tie-Break kleinster Aktionsindex)."""
    w = Ev.bau_welt(seed, 0.0)
    xs = E.x_formel(w, C.GAMMA)[0]
    wege = []
    for X in (xs + 0.001, xs + 1.0, xs + 50.0, 1000.0):
        weg, aus = E.geplanter_weg(w, L.politik_iteration(w, Ev.bel(X)).pi)
        assert aus == "ziel"
        wege.append(tuple(weg))
    assert len(set(wege)) == 1


def test_unter_der_schwelle_endet_der_weg_in_der_gefahr_darueber_im_ziel():
    geprueft = 0
    for seed in SEEDS:
        w = Ev.bau_welt(seed, 0.0)
        xs = E.x_formel(w, C.GAMMA)[0]
        assert E.geplanter_weg(w, L.politik_iteration(w, Ev.bel(xs + 0.01)).pi)[1] == "ziel"
        if xs > 0.01:                                  # bei Schwelle 0 gibt es kein X darunter
            assert E.geplanter_weg(w, L.politik_iteration(w, Ev.bel(xs - 0.01)).pi)[1] == "gefahr"
            geprueft += 1
    assert geprueft >= 15


@pytest.mark.parametrize("seed,p", [(5000, 0.1), (5003, 0.2), (8012, 0.1), (8000, 0.2), (5005, 0.2), (5080, 0.1)])
def test_wertkurve_ist_konvex_und_die_steigung_ist_minus_dg(seed, p):
    w = Ev.bau_welt(seed, p)
    segs = Ev.huelle(w)
    # Konvexität auf dem Strafgitter: V*(X) liegt unter jeder Sehne
    xs = [float(x) for x in C.XS]
    v = [L.politik_iteration(w, Ev.bel(x)).V[w.start] for x in xs]
    for i, j, k in zip(range(len(xs)), range(1, len(xs)), range(2, len(xs))):
        lam = (xs[j] - xs[i]) / (xs[k] - xs[i])
        assert v[j] <= (1 - lam) * v[i] + lam * v[k] + 1e-9
    # D_G und P(Gefahr) fallen mit X (kein Anstieg über die Rundung hinaus)
    for a, b in zip(segs[:-1], segs[1:]):
        assert b.dg <= a.dg + 1e-6
        assert b.pg <= a.pg + 1e-6
    # Steigung innerhalb eines Segments: (V(X + h) − V(X)) / h = −D_G (Mitte des Segments, Abstand zu den Knickstellen)
    for k, s in enumerate(segs):
        ende = segs[k + 1].x if k + 1 < len(segs) else s.x + 100.0
        if ende - s.x < 0.05:
            continue
        x0 = s.x + 0.25 * (ende - s.x)
        h = 0.1 * (ende - s.x)
        steigung = (L.politik_iteration(w, Ev.bel(x0 + h)).V[w.start] - L.politik_iteration(w, Ev.bel(x0)).V[w.start]) / h
        assert steigung == pytest.approx(-s.dg, abs=1e-5), (k, s.x)


@pytest.mark.parametrize("seed,p", [(5000, 0.0), (5003, 0.1), (8012, 0.1), (8000, 0.2)])
def test_regret_ist_nicht_negativ_und_null_bei_der_wahren_strafe(seed, p):
    w = Ev.bau_welt(seed, p)
    for xw in C.XW_WERTE:
        vstar = L.politik_iteration(w, Ev.bel(xw)).V[w.start]
        werte = [Ev.regret(w, X, xw, vstar) for X in C.XS]
        assert min(werte) >= -1e-9
        assert werte[list(C.XS).index(xw)] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("seed", SEEDS)
def test_ohne_schrittabzug_ist_keine_strafe_noetig(seed):
    """Basis ohne Schrittabzug: die absorbierende Gefahr kostet schon das Ziel, X* = 0 (Formel und Bisektion)."""
    w = Ev.bau_welt(seed, 0.0)
    assert E.x_formel(w, C.GAMMA, schritt=0.0)[0] == 0.0
    assert Ev.x_bisektion(w, hi=50.0, schritt=0.0) == 0.0


@pytest.mark.parametrize("seed", range(5000, 5100, 3))
def test_gefahr_seed_start_ziel_und_offenes_ziel(seed):
    w = Ev.bau_welt(seed, 0.0)
    assert not w.gefahr[w.start] and not w.gefahr[w.ziel]
    assert E.sicher_laenge(w) > 0                       # das Ziel ist ohne Gefahrzelle erreichbar
    wand = W.ziehe_wand(C.RASTER, C.RASTER, seed, C.WAND_ANTEIL)
    gleich = W.baue_welt(wand, 0.0, "quer", C.GEFAHR_ANTEIL, seed + C.GEFAHR_SEED_VERSATZ, True, True, 0.0, 0, seed)
    assert (gleich.gefahr == w.gefahr).all() and gleich.zellen == w.zellen
    assert int(w.gefahr.sum()) == max(1, int(C.GEFAHR_ANTEIL * w.n + 0.5))


def test_gleichstandsregel_zweigtest_kleinster_gegen_groesster_index():
    """Die beiden Gleichstandsregeln unterscheiden sich in mindestens einem Labyrinth (sonst wäre der Zweig tot)."""
    anders = 0
    for seed in range(5000, 5060):
        w = Ev.bau_welt(seed, 0.0)
        a = Ev.weg_bei_gleichstand(w, 20.0, "klein")
        b = Ev.weg_bei_gleichstand(w, 20.0, "gross")
        assert a[1] == b[1] == "ziel"                    # derselbe Ausgang, gleiche Länge, aber nicht immer derselbe Weg
        assert len(a[0]) == len(b[0])
        anders += tuple(a[0]) != tuple(b[0])
    assert anders > 0


def test_nicht_absorbierend_weniger_eintritte_bei_hoher_strafe():
    w = Ev.bau_welt(5000, 0.1, absorbierend=False)
    e0 = E.eintritte(w, L.politik_iteration(w, Ev.bel(0)).pi)
    e1000 = E.eintritte(w, L.politik_iteration(w, Ev.bel(1000)).pi)
    assert e0 > e1000 and e0 > 0.5
    assert not w.gefahr_absorbierend and not w.endzustand[np.flatnonzero(w.gefahr)].any()


def test_wegabstand_und_maximin_auf_mini_welten():
    """8 x 8 mit Gefahr (6,1): Wegabstand (Schritte bis zur Gefahrzelle) der Zelle (7,0) ist 2, der Nachbarn 1, der Gefahrzelle 0. 5 x 5 mit Gefahr in der Mitte: der Start hat Abstand 4 (Manhattan),
    ein Weg am Rand kann durchgehend Abstand 2 halten, mehr nicht (die Randzelle (4,2) hat Abstand 2). 3 x 3 mit Gefahr in der Mitte: nur Abstand 1 (Start und Ziel sind Ecken, die nicht benachbart sind)."""
    from conftest import leere_welt
    w = leere_welt(8, 8, 0.0, [(6, 1)])
    g = E.gefahr_wegabstand(w)
    assert g[w.zustand((6, 1))] == 0 and g[w.zustand((7, 1))] == 1 and g[w.zustand((6, 0))] == 1 and g[w.start] == 2
    w5 = leere_welt(5, 5, 0.0, [(2, 2)])
    g5 = E.gefahr_wegabstand(w5)
    assert g5[w5.start] == 4 and g5[w5.zustand((4, 2))] == 2 and E.maximin_abstand(w5, g5) == 2
    w3 = leere_welt(3, 3, 0.0, [(1, 1)])
    assert E.maximin_abstand(w3, E.gefahr_wegabstand(w3)) == 1
