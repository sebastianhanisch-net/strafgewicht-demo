"""Handrechnungen (DEMO-PLAYBOOK §1b): die Schwelle im 8 x 8-Raster, die exakten Brüche im 2 x 3-Raster mit Rutschen, der Wechsel im 3 x 4-Raster. Die Erwartungswerte stehen als Rechnung da,
nicht als vom Code abgeschriebene Zahl."""

import itertools
from collections import deque
from fractions import Fraction as F

import numpy as np
import pytest

import sth_constants as C
import sth_erweiterung as E
import sth_evaluation as Ev
import sth_loeser as L
import sth_welt as W
from conftest import leere_welt


# --- 8 x 8: die Schwelle von Hand ------------------------------------------------------------------------------------------------------------------

def test_8x8_wege_n_und_m(welt_8x8):
    assert E.sicher_laenge(welt_8x8) == 14        # von (7,0) nach (0,7): 7 Schritte nach oben, 7 nach rechts, ohne Zelle (6,1)
    assert E.gefahr_entfernungen(welt_8x8) == [2]  # (7,0) -> (7,1) -> (6,1)


def test_8x8_schwelle_ohne_abzinsung_ist_zwei(welt_8x8):
    """γ = 1: sicher 14 Schritte à −1 und Ziel +10 = −4; durch die Gefahr −2 − X; Gleichheit bei X* = 14 − 10 − 2 = 2."""
    xs, m, n = E.x_formel(welt_8x8, gamma=1.0)
    assert (m, n) == (2, 14) and xs == pytest.approx(14 - 10 - 2, abs=1e-12)
    unten = L.politik_iteration(welt_8x8, Ev.bel(1.9, gamma=1.0))
    oben = L.politik_iteration(welt_8x8, Ev.bel(2.1, gamma=1.0))
    assert unten.V[welt_8x8.start] == pytest.approx(-2 - 1.9, abs=1e-9)
    assert oben.V[welt_8x8.start] == pytest.approx(-14 + 10, abs=1e-9)
    weg, aus = E.geplanter_weg(welt_8x8, unten.pi)
    assert aus == "gefahr" and len(weg) - 1 == 2
    weg, aus = E.geplanter_weg(welt_8x8, oben.pi)
    assert aus == "ziel" and len(weg) - 1 == 14


def test_8x8_schwelle_mit_abzinsung_098(welt_8x8):
    """γ = 0,99: sicher −Σ_{j<14} 0,99^j + 10·0,99^13 = −4,350208; durch die Gefahr −(1 + 0,99) − 0,99·X; Gleichheit bei X* = 2,384049."""
    sicher = -sum(0.99 ** j for j in range(14)) + 10 * 0.99 ** 13
    assert sicher == pytest.approx(-4.350208, abs=1e-6)
    x_stern = (-(1 + 0.99) - sicher) / 0.99
    assert x_stern == pytest.approx(2.384049, abs=1e-6)
    assert E.x_formel(welt_8x8, C.GAMMA)[0] == pytest.approx(x_stern, abs=1e-9)
    assert Ev.x_bisektion(welt_8x8) == pytest.approx(x_stern, abs=1e-6)
    for X in (0.0, 1.0, 2.3):                        # unter der Schwelle: durch die Gefahr, Wert −1,99 − 0,99·X
        s = L.politik_iteration(welt_8x8, Ev.bel(X))
        assert s.V[welt_8x8.start] == pytest.approx(-1.99 - 0.99 * X, abs=1e-9)
        assert E.geplanter_weg(welt_8x8, s.pi)[1] == "gefahr"
    for X in (2.5, 3.0, 50.0):                       # darüber: der sichere Weg, 14 Schritte
        s = L.politik_iteration(welt_8x8, Ev.bel(X))
        assert s.V[welt_8x8.start] == pytest.approx(sicher, abs=1e-9)
        weg, aus = E.geplanter_weg(welt_8x8, s.pi)
        assert aus == "ziel" and len(weg) - 1 == 14


# --- 2 x 3 mit Rutschen: exakte Brüche -------------------------------------------------------------------------------------------------------------

def _exakt_2x3(X):
    """Wert im Start und P(Gefahr) für die Politik Start Osten, unten Mitte Osten, unten rechts Norden, oben links Süden bei p = 1/5 und γ = 1, mit Brüchen (Gauß-Elimination), unabhängig vom Löser.
    Zustände S = (1,0), B = (1,1), K = (1,2), A = (0,0); Ziel Z = (0,2) (+9 mit Schrittabzug), Gefahr G = (0,1) (−1 − X). Quer abgelenkt wird mit je 1/10."""
    h, g = F(1, 10), F(4, 5)
    X = F(X)
    # Zeilen: Zustand -> Liste (Folgezustand oder 'Z'/'G', Wahrscheinlichkeit, Belohnung)
    uebergang = {
        "S": [("B", g, F(-1)), ("A", h, F(-1)), ("S", h, F(-1))],
        "B": [("K", g, F(-1)), ("G", h, -1 - X), ("B", h, F(-1))],
        "K": [("Z", g, F(9)), ("K", h, F(-1)), ("B", h, F(-1))],
        "A": [("S", g, F(-1)), ("G", h, -1 - X), ("A", h, F(-1))],
    }
    namen = ["S", "B", "K", "A"]

    def loese(rechts):
        n = 4
        M = [[F(1) if i == j else F(0) for j in range(n)] + [F(0)] for i in range(n)]
        for i, z in enumerate(namen):
            for ziel, pr, r in uebergang[z]:
                if ziel in namen:
                    M[i][namen.index(ziel)] -= pr
                M[i][n] += pr * rechts(ziel, r)
        for i in range(n):
            piv = next(r for r in range(i, n) if M[r][i] != 0)
            M[i], M[piv] = M[piv], M[i]
            M[i] = [x / M[i][i] for x in M[i]]
            for r in range(n):
                if r != i and M[r][i] != 0:
                    M[r] = [a - M[r][i] * b for a, b in zip(M[r], M[i])]
        return {z: M[i][n] for i, z in enumerate(namen)}

    wert = loese(lambda ziel, r: r)
    pg = loese(lambda ziel, r: F(1) if ziel == "G" else F(0))
    return wert["S"], pg["S"]


def _politik_2x3(w):
    pi = np.zeros(w.n, dtype=np.int64)
    pi[w.zustand((1, 0))], pi[w.zustand((1, 1))], pi[w.zustand((1, 2))], pi[w.zustand((0, 0))] = W.OST, W.OST, W.NORD, W.SUED
    return pi


def test_2x3_exakte_brueche(welt_2x3):
    assert _exakt_2x3(0) == (F(26540, 5329), F(721, 5329))
    assert _exakt_2x3(2)[0] == F(25098, 5329) and _exakt_2x3(10)[0] == F(19330, 5329)
    assert _exakt_2x3(10)[1] == F(721, 5329)          # P(Gefahr) hängt nicht von X ab, solange die Politik gleich bleibt


def test_2x3_loeser_stimmt_mit_den_brüchen_überein(welt_2x3):
    pi = _politik_2x3(welt_2x3)
    for X in (0, 2, 10):
        v = L.bewerte(welt_2x3, Ev.bel(X, gamma=1.0), pi)[welt_2x3.start]
        assert v == pytest.approx(float(_exakt_2x3(X)[0]), abs=1e-9)
    assert L.bewerte(welt_2x3, Ev.PG, pi)[welt_2x3.start] == pytest.approx(721 / 5329, abs=1e-9)
    assert Ev.absorbiert(welt_2x3, pi)[1] == pytest.approx(721 / 5329, abs=1e-6)


def _eigentlich(w, pi):
    """Graphenprüfung, unabhängig von der Zahlenrechnung: von jedem Nicht-Endzustand aus ist ein Endzustand mit positiver Wahrscheinlichkeit erreichbar, und zwar über Zustände, die selbst Endzustände erreichen."""
    P = np.einsum("sa,sat->st", L._politik_matrix(pi, w.n), w.P)
    rueck = {s: [t for t in range(w.n) if P[t, s] > 0] for s in range(w.n)}
    erreicht = set(np.flatnonzero(w.endzustand))
    schlange = deque(erreicht)
    while schlange:
        s = schlange.popleft()
        for t in rueck[s]:
            if t not in erreicht:
                erreicht.add(t)
                schlange.append(t)
    return len(erreicht) == w.n


def test_2x3_obere_huelle_hat_zwei_knicke_bei_11105_128_und_1525_16(welt_2x3):
    """Alle 4^4 = 256 deterministischen Politiken der vier freien Zustände exakt bewertet (γ = 1): 234 sind eigentlich; die obere Hülle ihrer Geraden V(0) − P(Gefahr)·X hat zwei Knicke."""
    w = welt_2x3
    frei = np.flatnonzero(~w.endzustand)
    assert len(frei) == 4
    geraden = []
    for acts in itertools.product(range(4), repeat=4):
        pi = np.zeros(w.n, dtype=np.int64)
        pi[frei] = acts
        if not _eigentlich(w, pi):
            with pytest.raises(ValueError):
                L.bewerte(w, Ev.bel(0, gamma=1.0), pi)
            continue
        v0 = L.bewerte(w, Ev.bel(0, gamma=1.0), pi)[w.start]
        pg = L.bewerte(w, Ev.PG, pi)[w.start]
        geraden.append((v0, pg, acts))
    assert len(geraden) == 234
    geraden = list({(round(g[0], 9), round(g[1], 9)): g for g in geraden}.values())   # gleiche Geraden nur einmal (Gleitkomma-Rundung)
    ketten = []
    for X in np.arange(0.0, 300.0, 0.05):
        b = max(geraden, key=lambda g: g[0] - g[1] * X)
        if not ketten or b[2] != ketten[-1][2]:
            ketten.append(b)
    knicke = [(g1[0] - g2[0]) / (g1[1] - g2[1]) for g1, g2 in zip(ketten[:-1], ketten[1:])]
    assert len(knicke) == 2
    assert knicke[0] == pytest.approx(11105 / 128, abs=1e-6) and knicke[1] == pytest.approx(1525 / 16, abs=1e-6)
    # danach: das Warten an der Wand, P(Gefahr) = 0, Wert −125/16
    assert ketten[-1][1] == pytest.approx(0.0, abs=1e-9) and ketten[-1][0] == pytest.approx(-125 / 16, abs=1e-9)
    # der Löser liegt bei X = 86,75 / 86,77 und 95,30 / 95,32 auf den erwarteten Seiten
    a, s_, b = w.zustand((0, 0)), w.zustand((1, 0)), w.zustand((1, 1))
    for X, zelle, aktion in ((86.75, a, W.SUED), (86.77, a, W.WEST), (95.30, b, W.OST), (95.32, b, W.SUED)):
        s = L.politik_iteration(w, Ev.bel(X, gamma=1.0))
        assert s.pi[zelle] == aktion, (X, s.pi)
        beste = max(g[0] - g[1] * X for g in geraden)
        assert s.V[w.start] == pytest.approx(beste, abs=1e-8)
    assert s_ == w.start


# --- 3 x 4: zwei gleich lange Wege -----------------------------------------------------------------------------------------------------------------

def _wechsel_3x4(p):
    """Strafe, bei der der geplante Weg von A (über die Mitte, nah an der Gefahr (2,2)) zu B (über den oberen Rand) wechselt (Bisektion auf die Politik, γ = 0,99)."""
    w = leere_welt(3, 4, p, [(2, 2)])

    def weg(X):
        return tuple(E.geplanter_weg(w, L.politik_iteration(w, Ev.bel(X)).pi)[0])

    lo, hi = 0.0, 40.0
    wa, wb = weg(lo), weg(hi)
    assert wa != wb
    assert [w.zellen[i] for i in wa] == [(2, 0), (1, 0), (1, 1), (1, 2), (0, 2), (0, 3)]
    assert [w.zellen[i] for i in wb] == [(2, 0), (1, 0), (0, 0), (0, 1), (0, 2), (0, 3)]
    while hi - lo > 1e-7:
        mid = 0.5 * (lo + hi)
        if weg(mid) == wa:
            lo = mid
        else:
            hi = mid
    return hi


@pytest.mark.parametrize("p,soll", [(0.1, 14.007), (0.2, 3.149)])
def test_3x4_wechsel_bei_rutschen(p, soll):
    """Die Messzahlen des Kerns (Toleranz 1e-3, nicht von Hand): mit mehr Rutschen weicht der Roboter früher auf den Weg mit mehr Abstand aus."""
    assert _wechsel_3x4(p) == pytest.approx(soll, abs=1e-3)


# --- Formel mit der nächsten Gefahrzelle -----------------------------------------------------------------------------------------------------------

def test_reihe_summe_der_abzinsungsfaktoren():
    assert E.reihe(1.0, 5) == 5.0
    assert E.reihe(0.5, 3) == pytest.approx(1 + 0.5 + 0.25)
    assert E.reihe(0.99, 14) == pytest.approx(sum(0.99 ** j for j in range(14)), abs=1e-12)


def test_gleich_lange_aktionsfolgen_kleinster_index():
    """Zwei gleich gute Wege: die Demo nimmt unter gleich guten Aktionen den kleinsten Aktionsindex (Norden vor Osten)."""
    w = leere_welt(3, 3, 0.0, [])
    pi = L.politik_iteration(w, Ev.bel(0.0)).pi
    assert pi[w.start] == W.NORD
