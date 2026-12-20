"""Abbildungen: Achsen fest, Beschriftungen, Zählungen gegen die Daten."""

import numpy as np
import pytest

import sth_constants as C
import sth_erweiterung as E
import sth_evaluation as Ev
import sth_tabelle as T
import sth_visualization as V
from conftest import leere_welt


def _achsen_fest(fig):
    assert all(a.fixedrange for a in (fig.layout.xaxis, fig.layout.yaxis))


def test_zellen_kategorien_auf_5x5_mit_gefahr_in_der_mitte():
    w = leere_welt(5, 5, 0.0, [(2, 2)])
    z = V.zellen_kategorien(w, E.gefahr_wegabstand(w))
    assert z[2, 2] == 1 and z[2, 1] == 2 and z[1, 1] == 3 and z[1, 0] == 4 and z[0, 0] == 5 and z[0, 4] == 5 and z.shape == (5, 5)
    assert (z == 0).sum() == 0                     # keine Regale


@pytest.mark.parametrize("seed,p,X", [(5000, 0.0, 2), (8012, 0.1, 100), (8000, 0.1, 1000)])
def test_karte_hat_start_ziel_gefahr_und_den_weg(seed, p, X):
    w = Ev.bau_welt(seed, p)
    a = Ev.auswerten(w, X)
    fig = V.build_karte(w, a, Ev.sicherer_weg(w))
    namen = [t.name for t in fig.data]
    assert {"Start", "Ziel", "Gefahr", "geplanter Weg"} <= set(namen)
    weg = next(t for t in fig.data if t.name == "geplanter Weg")
    assert len(weg.x) == len(a.weg)
    gefahr = next(t for t in fig.data if t.name == "Gefahr")
    assert len(gefahr.x) == int(w.gefahr.sum())
    assert ("wartet (kreist)" in namen) == (a.ausgang == "kreis")
    heat = fig.data[0]
    assert np.asarray(heat.z).shape == (C.RASTER, C.RASTER)
    assert (np.floor(np.asarray(heat.z)) == 0).sum() == int(w.wand.sum())      # Kategorie 0: genau die Regale
    _achsen_fest(fig)


def test_sicherer_weg_ist_ein_kuerzester_weg_ohne_gefahr():
    for seed in (5000, 5003, 5080):
        w = Ev.bau_welt(seed, 0.0)
        weg = Ev.sicherer_weg(w)
        assert weg[0] == w.start and weg[-1] == w.ziel and len(weg) - 1 == E.sicher_laenge(w)
        assert not w.gefahr[weg].any()
        assert all(int(b) in map(int, w.geometrie[a]) for a, b in zip(weg[:-1], weg[1:]))


def test_wertkurve_p0_hat_zwei_geraden_und_den_knick():
    from sth_urteile import schwelle_formel
    w = Ev.bau_welt(5000, 0.0)
    segs = Ev.huelle(w)
    xs, m, n, v_sicher, gl = schwelle_formel(w)
    fig = V.build_wertkurve(w, segs, 2, xstern=xs, sicher_v=v_sicher, gefahr_linie=gl)
    assert [t.name for t in fig.data] == ["sicherer Weg", "Weg durch die nächste Gefahrzelle", "bester Wert V*(X)", "Knickstelle (Politikwechsel)"]
    assert len(fig.data[3].x) == 1 and fig.data[3].x[0] == pytest.approx(xs, abs=1e-5)
    # die Hülle ist das Maximum der beiden Geraden (Orakel für p = 0)
    for X in (0.0, 1.0, 2.3, 3.0, 10.0):
        k = max(i for i, s in enumerate(segs) if s.x <= X)
        wert = segs[k].v - segs[k].dg * (X - segs[k].x)
        assert wert == pytest.approx(max(v_sicher, gl[0] + gl[1] * X), abs=1e-9)
    _achsen_fest(fig)


def test_treppe_markiert_grosse_und_kleine_stufen_gemaess_den_kennzahlen():
    w = Ev.bau_welt(8012, 0.1)
    segs = Ev.huelle(w)
    k = Ev.treppe_kennzahlen(segs)
    fig = V.build_treppe(segs, 20)
    gross = next(t for t in fig.data if t.name.startswith("große Stufe"))
    kleine = next(t for t in fig.data if t.name == "kleine Stufe")
    assert len(gross.x) == k["gross"] and len(kleine.x) == k["knicke"] - k["gross"]
    assert fig.layout.xaxis.type == "log"
    _achsen_fest(fig)


def test_tabellen_abbildungen():
    d = T.gitter(0.1)
    anteil = {k: np.mean(d["aus"] == k, axis=0) for k in "zgk"}
    summe = anteil["z"] + anteil["g"] + anteil["k"]
    assert np.allclose(summe, 1.0)
    fig = V.build_anteile(anteil, 20)
    assert len(fig.data) == 3 and fig.layout.barmode == "stack" and len(fig.layout.shapes) == 1
    _achsen_fest(fig)
    mittel = {p: T.gitter(p)["pg"].mean(axis=0) for p in C.P_WERTE}
    fig = V.build_pgefahr_mittel(mittel, 1000)
    assert len(fig.data) == 3
    _achsen_fest(fig)
    kurven = {xw: np.mean(d["r20" if xw == 20 else "r100"], axis=0) for xw in C.XW_WERTE}
    fig = V.build_regret(kurven, 0.5, eigene=[0.0] * len(C.XS), xw=20)
    assert len(fig.data) == 3
    fig = V.build_regret(kurven, 7.5)           # 7,5 steht nicht im Gitter: keine Markierung, kein Fehler
    assert len(fig.data) == 2 and len(fig.layout.shapes) == 0
    _achsen_fest(fig)
