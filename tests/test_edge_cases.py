"""Randfälle: Schwelle 0, Labyrinthe an den Seed-Grenzen, beide Gefahr-Arten an beiden Strafrändern, die Hilfsfunktionen der Tabellen."""

import numpy as np
import pytest

import sth_constants as C
import sth_evaluation as Ev
import sth_tabelle as T
import sth_urteile as U


@pytest.mark.parametrize("seed", [C.SEED_MIN, 1, C.SEED_MAX])
@pytest.mark.parametrize("p", C.P_WERTE)
@pytest.mark.parametrize("absorbierend", [True, False])
def test_auswertung_an_beiden_strafraendern(seed, p, absorbierend):
    w = Ev.bau_welt(seed, p, absorbierend)
    assert w.gefahr.sum() >= 1 and not w.gefahr[w.start] and not w.gefahr[w.ziel]
    for X in (C.XS[0], C.XS[-1]):
        a = Ev.auswerten(w, X)
        assert a.ausgang in ("ziel", "gefahr", "kreis")
        assert a.laenge == len(a.weg) - 1 >= 0
        assert -1e-9 <= a.pz <= 1 + 1e-9 and -1e-9 <= a.pg <= 1 + 1e-9 and a.pz + a.pg <= 1 + 1e-6
        if absorbierend:
            assert np.isnan(a.eintritte)
        else:
            assert a.pg == 0.0 and a.ausgang != "gefahr"        # ohne Absorption endet der geplante Weg nie in der Gefahr


def test_schwelle_null_hat_keinen_knick():
    w = Ev.bau_welt(5005, 0.0)
    segs = Ev.huelle(w)
    assert len(segs) == 1 and segs[0].ausgang == "ziel" and segs[0].pg == pytest.approx(0.0, abs=1e-12)
    k = Ev.treppe_kennzahlen(segs)
    assert k["knicke"] == 0 and k["gross"] == 0 and np.isnan(k["haupt_anteil"])
    art, text = U.verdikt_schwelle(w, segs, 0)
    assert art == "success" and "keinen Knick" in text


def test_huelle_zeile_und_segmente_sind_umkehrbar():
    zeile = Ev.huelle_zeile(8000, 0.1)
    segs = Ev.segs_aus_zeile(zeile)
    assert len(segs) == len(zeile["segs"]) and segs[0].x == 0.0
    k = Ev.treppe_kennzahlen(segs)
    assert k["knicke"] == len(segs) - 1
    assert [s.ausgang for s in segs] == [{"z": "ziel", "g": "gefahr", "k": "kreis"}[e[3]] for e in zeile["segs"]]


def test_segment_bei_waehlt_das_letzte_segment_mit_x_kleiner_gleich():
    segs = Ev.segs_aus_zeile({"segs": [[0.0, 1.0, 0.0, "g", 3, 1], [2.0, 0.5, 0.5, "z", 20, 1], [30.0, 0.0, 1.0, "z", 24, 1]]})
    assert Ev.segment_bei(segs, 0).x == 0 and Ev.segment_bei(segs, 1.99).x == 0 and Ev.segment_bei(segs, 2).x == 2 and Ev.segment_bei(segs, 1000).x == 30


def test_spaetestens_von_hand():
    xs = (0, 1, 2, 3, 4, 5)
    wahr = np.array([[0, 1, 1, 0, 1, 1], [0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0]], dtype=bool)
    sp = T.spaetestens(wahr, 5, xs)
    assert sp[0] == 4 and np.isnan(sp[1]) and sp[2] == 0 and np.isnan(sp[3])
    assert T.spaetestens(wahr, 2, xs)[0] == 1      # nur bis X = 2 betrachtet: Werte 1 und 2 sind wahr, 0 nicht


def test_zahlformat():
    assert U.zahl(2.384049) == "2,38" and U.zahl(0.0, 3) == "0,000" and U.zahl(float("nan")) == "–" and U.zahl(1234.5, 1) == "1 234,5"
    assert U.prozent(0.355) == "35,5 %" and U.prozent(1.0, 0) == "100 %"


def test_x_ziel_kleiner_als_formel_plus_toleranz_ohne_rutschen():
    for seed in (5000, 5003, 5005):
        w = Ev.bau_welt(seed, 0.0)
        assert Ev.x_ziel(w) == pytest.approx(U.schwelle_formel(w)[0], abs=1e-5)
