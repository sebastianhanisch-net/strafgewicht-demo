"""Jede Zahl der README und der App wird hier mit denselben Funktionen wie in der App neu abgeleitet (DEMO-PLAYBOOK §11a).

Die Tabellen (`sth_tabelle_*.json`) kommen aus `tools/sth_tabellen.py`; hier werden (1) die Aussagen aus den Tabellen berechnet und mit dem Wortlaut der README verglichen,
(2) Stichproben der Tabellen mit den Funktionen der App neu gerechnet (Gleitkomma nur mit Toleranz) und (3) einige Zahlen direkt neu berechnet (Weg über der Schwelle, Gleichstandsregel)."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

import sth_constants as C
import sth_erweiterung as E
import sth_evaluation as Ev
import sth_tabelle as T

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
XS = list(C.XS)
J = {X: XS.index(X) for X in XS}


def de(x, n=3):
    return f"{x:.{n}f}".replace(".", ",")


def g1(x):
    """Eine Nachkommastelle, ohne ',0' am Ende."""
    s = f"{x:.1f}"
    return (s[:-2] if s.endswith(".0") else s).replace(".", ",")


def im_text(*teile):
    for t in teile:
        assert t in README, f"nicht in der README: {t!r}"


# --- Ohne Rutschen: die Schwelle --------------------------------------------------------------------------------------------------------------

def test_schwelle_ohne_rutschen():
    d, a, b = T.gitter(0.0), T.gitter(0.0, 5000), T.gitter(0.0, 8000)
    xf = d["xform"]
    assert d["n"] == 400
    anzahl = [int((xf <= t).sum()) for t in (2, 5, 10, 20)]
    assert anzahl == [136, 279, 397, 400]
    im_text(f"*X*\\* hat den Median {de(np.median(xf), 2)} und das 90. Perzentil {de(np.percentile(xf, 90), 2)}",
            f"das Maximum ist {de(a['xform'].max(), 2)} (Block A) bzw. {de(b['xform'].max(), 2)} (Block B)",
            "Zahl der Labyrinthe mit *X*\\* ≤ 2 / 5 / 10 / 20: " + " / ".join(str(n) for n in anzahl) + " von 400")
    assert (de(np.median(xf), 2), de(np.percentile(xf, 90), 2), de(a["xform"].max(), 2), de(b["xform"].max(), 2)) == ("3,35", "7,12", "10,74", "16,74")


def test_formel_gleich_bisektion():
    d = T.gitter(0.0)
    assert np.isfinite(d["xz"]).all() and np.isfinite(d["xform"]).all()
    assert np.abs(d["xz"] - d["xform"]).max() < 1e-5
    im_text("Sie stimmt in 400 von 400 Labyrinthen mit der Bisektion überein (größte Abweichung unter 1e-5)")
    assert d["n"] == 400


def test_formel_stichprobe_neu_gerechnet():
    """Stichprobe der Tabellenzeilen: die Formel und die Bisektion aus der Tabelle gegen die Funktionen der App."""
    for seed in (5000, 5003, 5005, 5080, 8012, 8000, 5111, 8150):
        w = Ev.bau_welt(seed, 0.0)
        zeile = next(z for z in T.gitter_zeilen(0.0) if z["seed"] == seed)
        assert zeile["xform"] == pytest.approx(E.x_formel(w, C.GAMMA)[0], abs=1e-5)
        assert zeile["xz"] == pytest.approx(Ev.x_ziel(w), abs=5e-6)


def test_ueber_der_schwelle_aendert_sich_der_weg_nicht():
    gleich = 0
    for seed in range(C.BLOCKS[0], C.BLOCKS[0] + C.N_PRO_BLOCK):
        w = Ev.bau_welt(seed, 0.0)
        xs = E.x_formel(w, C.GAMMA)[0]
        wege = {tuple(Ev.auswerten(w, X).weg) for X in (xs + 0.001, xs + 1, xs + 10, xs + 50, 1000)}
        gleich += len(wege) == 1
    assert gleich == 200
    im_text("bei *X*\\* + 0,001, + 1, + 10, + 50 und bei 1000 ist gleich in 200 von 200 Labyrinthen (Block A)")


def test_regret_bei_p_null_ist_ab_der_schwelle_null():
    d = T.gitter(0.0)
    for i in range(d["n"]):
        ab = [k for k, X in enumerate(XS) if X >= d["xform"][i]]
        assert (d["r20"][i, ab] < 1e-6).all() and (d["r100"][i, ab] < 1e-6).all(), d["seed"][i]
    im_text("Bei *p* = 0 und den wahren Strafen 20 und 100 reicht jede Strafe ab *X*\\* (der Regret ist dort 0).")


def test_mittleres_p_ziel_und_p_gefahr():
    soll_ziel = {0.0: "0,340 / 0,698 / 0,993 / 1,000 / 1,000 / 1,000", 0.1: "0,237 / 0,490 / 0,921 / 0,949 / 0,962 / 0,964", 0.2: "0,120 / 0,301 / 0,693 / 0,893 / 0,922 / 0,966"}
    for p, text in soll_ziel.items():
        d = T.gitter(p)
        ist = " / ".join(de(d["pz"][:, J[X]].mean()) for X in (2, 5, 10, 20, 50, 100))
        assert ist == text, (p, ist)
        im_text(text)
    soll_gefahr = {0.1: "0,079 / 0,051 / 0,038 / 0,036", 0.2: "0,307 / 0,107 / 0,078 / 0,034"}
    for p, text in soll_gefahr.items():
        d = T.gitter(p)
        assert " / ".join(de(d["pg"][:, J[X]].mean()) for X in (10, 20, 50, 100)) == text
        im_text(text)


def test_app_text_pgefahr_bei_strafe_20():
    """Die Annahmen-Tabelle der App nennt P(Gefahr) bei Strafe 20 (0,051 bzw. 0,107) aus derselben Tabelle."""
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "_pg20 = {q: float(T.gitter(q)[\"pg\"][:, T.spalte(20)].mean()) for q in (0.1, 0.2)}" in app
    assert de(T.gitter(0.1)["pg"][:, J[20]].mean()) == "0,051" and de(T.gitter(0.2)["pg"][:, J[20]].mean()) == "0,107"


# --- Mit Rutschen: die Treppe ------------------------------------------------------------------------------------------------------------------

def test_treppe_knickstellen_und_stufen():
    k0 = T.huelle_kennzahlen(0.0)
    assert len(k0["knicke"]) == 200 and k0["knicke"].max() <= 1
    k = {(p, b): T.huelle_kennzahlen(p, b) for p in (0.1, 0.2) for b in C.BLOCKS}
    assert all(len(v["knicke"]) == 100 for v in k.values())
    med = lambda p, key: " / ".join(g1(np.median(k[(p, b)][key])) for b in C.BLOCKS)
    assert (med(0.1, "knicke"), med(0.2, "knicke")) == ("13,5 / 16", "17 / 19")
    im_text(f"Median {g1(np.median(k[(0.1, 5000)]['knicke']))} (Block A) bzw. {g1(np.median(k[(0.1, 8000)]['knicke']))} (Block B) bei *p* = 0,1 und "
            f"{g1(np.median(k[(0.2, 5000)]['knicke']))} bzw. {g1(np.median(k[(0.2, 8000)]['knicke']))} bei *p* = 0,2")
    alle = np.concatenate([v["knicke"] for v in k.values()])
    assert (int(alle.min()), int(alle.max())) == (4, 54)
    im_text("Spannweite 4 bis 54")
    im_text(f"Median der großen Stufen (P(Gefahr) fällt um mindestens 0,01) {med(0.1, 'gross')} bei *p* = 0,1 und {med(0.2, 'gross')} bei *p* = 0,2",
            f"der winzigen (unter 0,001) {med(0.1, 'winzig')} bzw. {med(0.2, 'winzig')}")
    anteil = lambda p: " / ".join(de(100 * np.nanmedian(k[(p, b)]["haupt_anteil"]), 0) for b in C.BLOCKS)
    assert (anteil(0.1), anteil(0.2)) == ("80 / 78", "62 / 57")
    im_text(f"im Median {anteil(0.1)} % (*p* = 0,1) bzw. {anteil(0.2)} % (*p* = 0,2) des gesamten Abfalls von P(Gefahr)")
    # Anteil der großen und der winzigen Stufen an allen Stufen (Prüfung: „die meisten Stufen sind winzig“ stimmte nicht)
    def anteile(p):
        gr, kl = [], []
        for b in C.BLOCKS:
            n = g_ = k_ = 0
            for z in T.huelle_zeilen(p, b):
                a, w_, g2 = Ev.stufen_anteile(Ev.segs_aus_zeile(z))
                n, k_, g_ = n + a, k_ + w_, g_ + g2
            gr.append(de(100 * g_ / n, 1))
            kl.append(de(100 * k_ / n, 1))
        return " / ".join(gr), " / ".join(kl)
    (g1_, k1_), (g2_, k2_) = anteile(0.1), anteile(0.2)
    assert (g1_, g2_, k1_, k2_) == ("25,5 / 25,3", "36,0 / 36,7", "48,0 / 46,8", "38,6 / 38,8")
    im_text(f"Von allen Stufen sind {g1_} % (*p* = 0,1) bzw. {g2_} % (*p* = 0,2) groß", f"und {k1_} % bzw. {k2_} % winzig (unter 0,001), Block A / B", "**Viele Stufen, eine trägt den größten Teil:**")
    assert "Die meisten Stufen sind winzig" not in README
    # Konsistenz: Stufen = Knicke, große und winzige zählen disjunkt
    for v in k.values():
        assert (v["gross"] + v["winzig"] <= v["knicke"]).all()


def test_letzte_knickstelle():
    k = {(p, b): T.huelle_kennzahlen(p, b) for p in (0.1, 0.2) for b in C.BLOCKS}
    letzte = lambda p: " / ".join(g1(np.median(k[(p, b)]["x_letzte"])) for b in C.BLOCKS)
    bis100 = lambda p: " / ".join(de(100 * np.mean(k[(p, b)]["x_letzte"] <= 100), 0) for b in C.BLOCKS)
    assert (letzte(0.1), letzte(0.2)) == ("307 / 312,7", "86,8 / 87,5") and (bis100(0.1), bis100(0.2)) == ("17 / 21", "59 / 63")
    im_text(f"Median {letzte(0.1)} bei *p* = 0,1 und {letzte(0.2)} bei *p* = 0,2",
            f"nur {bis100(0.1)} % (*p* = 0,1) bzw. {bis100(0.2)} % (*p* = 0,2) der Labyrinthe haben sie bei *X* ≤ 100")


def test_p_gefahr_am_ende_der_huelle():
    """Aussage der App („mit Rutschen bleibt Gefahr übrig“ nur bis zur gerechneten Grenze): am Ende der Hülle ist P(Gefahr) fast überall unter 1e-6, aber nicht überall."""
    anteile = {(p, b): float(np.mean(T.huelle_kennzahlen(p, b)["pg_ende"] < 1e-6)) for p in (0.1, 0.2) for b in C.BLOCKS}
    assert anteile == {(0.1, 5000): 1.0, (0.1, 8000): 0.96, (0.2, 5000): 1.0, (0.2, 8000): 0.99}


def test_huelle_stichprobe_neu_gerechnet():
    """Hüllen aus der Tabelle gegen die Funktion der App; die Knickstellen dürfen sich um die Bisektionsbreite verschieben (1e-6), die Zahl der Knicke ist dieselbe."""
    for seed, p in ((8012, 0.1), (8000, 0.1), (5000, 0.2), (5000, 0.0)):
        zeile = next(z for z in T.huelle_zeilen(p) if z["seed"] == seed)
        segs = Ev.huelle(Ev.bau_welt(seed, p))
        assert len(segs) == len(zeile["segs"]), (seed, p)
        for s, t in zip(segs, zeile["segs"]):
            assert s.x == pytest.approx(t[0], abs=1e-4) and s.pg == pytest.approx(t[1], abs=1e-5) and s.pz == pytest.approx(t[2], abs=1e-5)


def test_handbeispiel_der_treppe_steht_in_der_readme():
    im_text("genau zwei Knickstellen bei 11105/128 ≈ 86,76 und 1525/16 ≈ 95,31")
    assert f"{11105 / 128:.2f}" == "86.76" and f"{1525 / 16:.2f}" == "95.31"


# --- Wartetrick ------------------------------------------------------------------------------------------------------------------------------------

def test_wartetrick_in_den_tabellen():
    kreist = lambda p, X: int((T.gitter(p)["aus"][:, J[X]] == "k").sum())
    assert (kreist(0.1, 1000), kreist(0.2, 1000), kreist(0.2, 100), kreist(0.0, 1000), kreist(0.0, 100), kreist(0.1, 100)) == (184, 189, 135, 0, 0, 0)
    im_text(f"Bei *X* = 1000 kreist er in {kreist(0.1, 1000)} (*p* = 0,1) bzw. {kreist(0.2, 1000)} (*p* = 0,2) von 400 Labyrinthen, bei *X* = 100 und *p* = 0,2 in {kreist(0.2, 100)}",
            "bei *p* = 0 in keinem (bei *p* = 0,1 und *X* = 100 ebenfalls in keinem)")
    aufgabe = lambda p: int((T.gitter(p)["pz"][:, J[1000]] <= C.SCHWELLE_ZIEL).sum())
    assert (aufgabe(0.0), aufgabe(0.1), aufgabe(0.2)) == (0, 6, 11)
    im_text(f"in {aufgabe(0.1)} (*p* = 0,1) bzw. {aufgabe(0.2)} (*p* = 0,2) von 400 Labyrinthen, bei *p* = 0 in keinem")


def test_wartetrick_in_der_huelle():
    k = {(p, b): T.huelle_kennzahlen(p, b) for p in (0.1, 0.2) for b in C.BLOCKS}
    wt = lambda p, f: " / ".join(f(k[(p, b)]["x_wartetrick"][np.isfinite(k[(p, b)]["x_wartetrick"])]) for b in C.BLOCKS)
    anzahl = lambda p: " / ".join(str(int(np.isfinite(k[(p, b)]["x_wartetrick"]).sum())) for b in C.BLOCKS)
    median = lambda p: wt(p, lambda x: g1(np.median(x)))
    assert (median(0.1), median(0.2)) == ("314,3 / 325,7", "90,4 / 86,5") and (anzahl(0.1), anzahl(0.2)) == ("56 / 46", "56 / 48")
    im_text(f"im Median unter den Labyrinthen, die ihn bis 3000 haben, bei *X* = {median(0.1)} (*p* = 0,1; in {anzahl(0.1)} von 100 Labyrinthen bis 3000) bzw. {median(0.2)} (*p* = 0,2; in {anzahl(0.2)} von 100)")
    # über alle 100 Labyrinthe (kein Wartetrick bis 3000 zählt als „später“): unteres Viertel
    viertel = lambda p: " / ".join(g1(np.percentile(np.where(np.isfinite(k[(p, b)]["x_wartetrick"]), k[(p, b)]["x_wartetrick"], np.inf), 25)) for b in C.BLOCKS)
    assert (viertel(0.1), viertel(0.2)) == ("305,6 / 330,3", "87,8 / 86,8")
    im_text(f"liegt das untere Viertel bei {viertel(0.1)} (*p* = 0,1) bzw. {viertel(0.2)} (*p* = 0,2)")
    # letztes Segment vor dem Wartetrick: nur Labyrinthe MIT Wartetrick (ohne ihn ist es das letzte Segment überhaupt)
    mit = lambda p: " / ".join(de(np.mean(k[(p, b)]["pg_ziel_letzte"][np.isfinite(k[(p, b)]["x_wartetrick"])]), 3) for b in C.BLOCKS)
    assert (mit(0.1), mit(0.2)) == ("0,073 / 0,072", "0,153 / 0,147")
    im_text(f"In den Labyrinthen mit Wartetrick hat das letzte Segment davor (Ziel ohne Kreisen) im Mittel noch P(Gefahr) = {mit(0.1)} (*p* = 0,1) bzw. {mit(0.2)} (*p* = 0,2)")


def test_kreisende_wege_nach_art():
    """Wie die kreisenden Wege aussehen (Wand des Rasters, Regal, Hin und Her): direkt je Labyrinth gezählt (400 Labyrinthe)."""
    zahl = {}
    for p, X in ((0.1, 1000), (0.2, 1000)):
        z = {"rand": 0, "regal": 0, "pendeln": 0}
        for block in C.BLOCKS:
            for seed in range(block, block + C.N_PRO_BLOCK):
                w = Ev.bau_welt(seed, p)
                art = Ev.kreis_art(w, Ev.auswerten(w, X))
                if art:
                    z[art] += 1
        zahl[p] = z
    assert zahl == {0.1: {"rand": 77, "regal": 47, "pendeln": 60}, 0.2: {"rand": 77, "regal": 50, "pendeln": 62}}
    assert sum(zahl[0.1].values()) == 184 and sum(zahl[0.2].values()) == 189
    im_text(f"bleiben bei *p* = 0,1 / 0,2 {zahl[0.1]['rand']} / {zahl[0.2]['rand']} an der Wand des Rasters und {zahl[0.1]['regal']} / {zahl[0.2]['regal']} an einem Regal stehen, "
            f"{zahl[0.1]['pendeln']} / {zahl[0.2]['pendeln']} pendeln zwischen Zellen")
    assert "an einem Regal und" not in README and "gegen ein Regal und" not in README


def test_streuung_zwischen_den_bloecken():
    anteile = []
    for p in C.P_WERTE:
        a, b = (T.gitter(p, blk) for blk in C.BLOCKS)
        anteile.append((np.mean(a["gmin"][:, J[20]] <= 1), np.mean(b["gmin"][:, J[20]] <= 1)))
        anteile.append((np.mean(a["dmax"] <= 1), np.mean(b["dmax"] <= 1)))
        if p > 0:
            anteile.append((np.mean(a["bes20"] <= 1), np.mean(b["bes20"] <= 1)))
    abstand = max(abs(x - y) for x, y in anteile)
    assert round(100 * abstand) == 8
    za = {p: [int((T.gitter(p, blk)["pz"][:, J[1000]] <= C.SCHWELLE_ZIEL).sum()) for blk in C.BLOCKS] for p in (0.1, 0.2)}
    assert za == {0.1: [1, 5], 0.2: [3, 8]}
    im_text(f"unterscheiden sich zwischen Block A und B um bis zu {round(100 * abstand)} Prozentpunkte (Maximin-Abstand höchstens 1: 64 gegen 56 %)",
            f"bei *p* = 0,1 in {za[0.1][0]} / {za[0.1][1]} und bei *p* = 0,2 in {za[0.2][0]} / {za[0.2][1]} von 200 Labyrinthen (Block A / B)")


def test_knickzahl_haengt_an_der_luecke():
    import json
    daten = json.loads((ROOT / "sth_tabelle_luecke.json").read_text(encoding="utf-8"))
    assert daten["meta"]["luecken"] == list(C.LUECKEN) == [1e-3, 1e-5, 1e-7, 1e-9] and daten["meta"]["n_je_block"] == C.N_LUECKE == 20
    med, gross, stabil = {}, {}, {}
    for p in ("0.1", "0.2"):
        for b in ("5000", "8000"):
            z = daten["zeilen"][p][b]
            assert [r["seed"] for r in z] == list(range(int(b), int(b) + 20))
            kn, gr = np.array([r["knicke"] for r in z]), np.array([r["gross"] for r in z])
            med[(p, b)] = " / ".join(g1(v) for v in np.median(kn, axis=0))
            gross[(p, b)] = set(np.median(gr, axis=0))
            stabil[(p, b)] = (int((gr.min(axis=1) == gr.max(axis=1)).sum()), int((gr.max(axis=1) - gr.min(axis=1)).max()))
    assert med == {("0.1", "5000"): "9 / 11,5 / 13 / 13,5", ("0.1", "8000"): "9,5 / 13,5 / 15,5 / 17,5", ("0.2", "5000"): "11,5 / 14,5 / 15 / 15", ("0.2", "8000"): "11,5 / 17 / 20 / 20"}
    assert gross == {("0.1", "5000"): {4.0}, ("0.1", "8000"): {4.0}, ("0.2", "5000"): {7.0}, ("0.2", "8000"): {7.0}}
    assert sorted(v[0] for v in stabil.values()) == [16, 16, 17, 18] and max(v[1] for v in stabil.values()) == 1
    im_text(f"*p* = 0,1: {med[('0.1', '5000')]} (Block A) und {med[('0.1', '8000')]} (Block B); *p* = 0,2: {med[('0.2', '5000')]} und {med[('0.2', '8000')]}",
            "Median 4 bzw. 7 bei jeder Lücke; sie ändert sich in 16 bis 18 von 20 Labyrinthen je Block gar nicht und sonst um höchstens 1")
    # die Spalte der Lücke 1e-7 gleicht der Hüllen-Tabelle (dieselben Labyrinthe, dieselbe Funktion)
    for p in ("0.1", "0.2"):
        for b in ("5000", "8000"):
            for r, h in zip(daten["zeilen"][p][b], T.huelle_zeilen(float(p), int(b))[:20]):
                assert r["seed"] == h["seed"] and r["knicke"][2] == len(h["segs"]) - 1


def test_knickzahl_stichprobe_neu_gerechnet():
    for seed, p in ((8012, 0.1), (5000, 0.2)):
        import json
        daten = json.loads((ROOT / "sth_tabelle_luecke.json").read_text(encoding="utf-8"))
        zeile = next(r for r in daten["zeilen"][str(p)][str(5000 if seed < 8000 else 8000)] if r["seed"] == seed)
        assert Ev.luecken_zeile(seed, p) == zeile


def test_lage_der_knickstelle_haengt_an_der_luecke_beispiel():
    w = Ev.bau_welt(5099, 0.1)
    ist = {lu: Ev.huelle(w, luecke=lu) for lu in C.LUECKEN}
    letzte = " / ".join(de(ist[lu][-1].x, 1) for lu in C.LUECKEN)
    assert letzte == "9,0 / 885,1 / 496,1 / 491,6"
    im_text(f"letzte Knickstelle bei Lücke 1e-3 / 1e-5 / 1e-7 / 1e-9 bei {letzte}")


def test_formel_haengt_nur_an_n_minus_m():
    """X* = max(0, γ·S_k − 10·γ^k) mit k = n − m (gleich der Formel mit n und m einzeln, 100 Labyrinthe je Block)."""
    for block in C.BLOCKS:
        for seed in range(block, block + 100):
            w = Ev.bau_welt(seed, 0.0)
            xs, m, n = E.x_formel(w, C.GAMMA)
            k = n - m
            assert xs == pytest.approx(max(0.0, C.GAMMA * E.reihe(C.GAMMA, k) - 10 * C.GAMMA ** k), abs=1e-9), seed
    # Handbeispiel 8 x 8 (n = 14, m = 2) und Seed 5000 (n = 18, m = 6) haben dieselbe Differenz 12, also dieselbe Schwelle
    w = Ev.bau_welt(5000, 0.0)
    assert E.x_formel(w, C.GAMMA)[1:] == (6, 18)
    assert E.x_formel(w, C.GAMMA)[0] == pytest.approx(2.384049, abs=1e-6)
    im_text("sie hängt nur an der Differenz *k* = *n* − *m*, es gilt *X*\\* = max(0, γ *S*ₖ − 10 γᵏ)")


def test_besuchsmass_haengt_an_der_schwelle():
    import sth_erweiterung as E2
    import sth_loeser as L2
    ergebnis = {}
    for p in (0.1, 0.2):
        z = {0.01: 0, 0.05: 0, 0.1: 0}
        for seed in range(5000, 5200):
            w = Ev.bau_welt(seed, p)
            man = E2.manhattan_gefahr(w)
            pi = L2.politik_iteration(w, Ev.bel(20)).pi
            for sch in z:
                z[sch] += int(Ev.besuchsabstand(w, pi, man, schwelle=sch) <= 1)
        ergebnis[p] = z
    assert ergebnis == {0.1: {0.01: 190, 0.05: 187, 0.1: 166}, 0.2: {0.01: 195, 0.05: 187, 0.1: 183}}
    t = {p: " / ".join(de(v / 2, 1) for v in ergebnis[p].values()) for p in ergebnis}
    im_text(f"bei Besuchszahl ≥ 0,01 / 0,05 / 0,10 sind es {t[0.1]} % (*p* = 0,1, Block A) und {t[0.2]} % (*p* = 0,2, Block A)")


# --- Regret ---------------------------------------------------------------------------------------------------------------------------------------

def test_regret_mittel():
    d = T.gitter(0.1, 5000)
    xs = (10, 20, 50, 100, 1000)
    r100 = " / ".join(de(d["r100"][:, J[X]].mean()) for X in xs)
    r20 = " / ".join(de(d["r20"][:, J[X]].mean()) for X in xs)
    assert (r100, r20) == ("3,298 / 0,665 / 0,060 / 0,000 / 9,624", "0,243 / 0,000 / 0,201 / 0,306 / 12,732")
    im_text(f"mittlerer Regret bei *X* = 10 / 20 / 50 / 100 / 1000: {r100}. Bei wahrer Strafe 20: {r20}")


def test_regret_spaetestens_ab():
    def zeile(xw, key):
        out = []
        for p in C.P_WERTE:
            sp = T.spaetestens(T.gitter(p)[key] <= 0.1, xw)
            assert np.isfinite(sp).all()
            out.append(f"*p* = {de(p, 0) if p == 0 else de(p, 1)}: " + " / ".join(g1(v) for v in (np.percentile(sp, 50), np.percentile(sp, 90), sp.max())))
        return ", ".join(out)
    z20, z100 = zeile(20, "r20"), zeile(100, "r100")
    assert z20 == "*p* = 0: 4 / 8 / 20, *p* = 0,1: 8 / 10 / 15, *p* = 0,2: 10 / 15 / 20"
    assert z100 == "*p* = 0: 4 / 8 / 20, *p* = 0,1: 50 / 50 / 100, *p* = 0,2: 40 / 100 / 100"
    im_text(f"wahre Strafe 20: {z20}; wahre Strafe 100: {z100}", "für alle größeren Gitterwerte **bis zur wahren Strafe** höchstens 0,1 beträgt")
    # die Bedingung ist nötig: über der wahren Strafe 20 steigt der mittlere Regret wieder an (p = 0,1, Block A: 0,306 bei X = 100)
    d = T.gitter(0.1, 5000)
    assert d["r20"][:, J[100]].mean() > 0.1 and d["r20"][:, J[1000]].mean() > 10


# --- Abstand zur Gefahr -------------------------------------------------------------------------------------------------------------------

def test_abstand_des_geplanten_weges():
    anteil = {}
    for p in C.P_WERTE:
        anteil[p] = " / ".join(de(int((T.gitter(p, b)["gmin"][:, J[20]] <= 1).sum()) / 2, 1) for b in C.BLOCKS)
    assert anteil == {0.0: "83,5 / 85,0", 0.1: "76,0 / 71,0", 0.2: "74,5 / 68,0"}
    im_text(f"*p* = 0: {anteil[0.0]} %; *p* = 0,1: {anteil[0.1]} %; *p* = 0,2: {anteil[0.2]} %")


def test_abstand_unter_geometrie():
    d = T.gitter(0.0)
    geometrie = " / ".join(de(int((T.gitter(0.0, b)["dmax"] <= 1).sum()) / 2, 0) for b in C.BLOCKS)
    assert geometrie == "64 / 56"
    im_text(f"höchstens 1 in {geometrie[:2]} % (Block A) bzw. {geometrie[-2:]} % (Block B)")
    assert int((d["dmax"] >= 2).sum()) == 160
    soll = {0.0: (63, 63, 63), 0.1: (106, 123, 123), 0.2: (115, 123, 124)}
    for p, werte in soll.items():
        dp = T.gitter(p)
        m = dp["dmax"] >= 2
        assert tuple(int((dp["gmin"][m, J[X]] >= 2).sum()) for X in (20, 50, 100)) == werte
    im_text("Unter den 160 von 400 Labyrinthen mit *D*max ≥ 2",
            "63 / 63 / 63 (*p* = 0), 106 / 123 / 123 (*p* = 0,1) und 115 / 123 / 124 (*p* = 0,2) von 160")


def test_dmax_ist_eine_obere_schranke_des_wegabstands():
    """Kein Weg kann durchgehend weiter weg bleiben als D_max: der kleinste Abstand des geplanten Weges ist höchstens D_max (außer Start/Ziel-Sonderfälle: dann ist D_max = 0)."""
    for p in C.P_WERTE:
        d = T.gitter(p)
        ok = d["gmin"] <= d["dmax"][:, None]
        # Endet der geplante Weg in der Gefahr, zählt die Gefahrzelle selbst nicht; auch dann gilt die Schranke nicht automatisch: wir prüfen nur Wege ins Ziel
        ziel = d["aus"] == "z"
        assert ok[ziel].all(), p


def test_zerlegung():
    d = T.gitter(0.1)
    j = J[100]
    mind2 = int((d["gmin"][:, j] >= 2).sum())
    geom = int((d["dmax"] <= 1).sum())
    preis = int(((d["gmin"][:, j] <= 1) & (d["dmax"] >= 2)).sum())
    assert (mind2, 400 - mind2, geom, preis) == (123, 277, 240, 37) and geom + preis == 400 - mind2
    im_text(f"Abstand mindestens 2 in {mind2} von 400, Abstand höchstens 1 in {400 - mind2}; davon {geom} wegen der Geometrie (*D*max ≤ 1) und {preis} wegen des Preises")


def test_besuchsmass():
    bes = {p: " / ".join(de(int((T.gitter(p, b)["bes20"] <= 1).sum()) / 2, 1) for b in C.BLOCKS) for p in (0.1, 0.2)}
    assert bes == {0.1: "95,0 / 93,0", 0.2: "97,5 / 98,0"}
    im_text(f"ist {bes[0.1]} % bei *p* = 0,1 und {bes[0.2]} % bei *p* = 0,2")


def test_gleichstandsregel():
    """p = 0, X = 20: Abstand höchstens 1 je nach Regel unter gleich guten Aktionen (kleinster bzw. größter Aktionsindex); direkt je Labyrinth gerechnet."""
    ergebnis = {}
    for block in C.BLOCKS:
        zahl = {"klein": 0, "gross": 0}
        for seed in range(block, block + C.N_PRO_BLOCK):
            w = Ev.bau_welt(seed, 0.0)
            g, man = E.gefahr_wegabstand(w), E.manhattan_gefahr(w)
            for wahl in zahl:
                weg, ausgang = Ev.weg_bei_gleichstand(w, 20, wahl)
                zahl[wahl] += int(E.weg_abstand(w, weg, ausgang, g, man)[0] <= 1)
        ergebnis[block] = zahl
    assert ergebnis == {5000: {"klein": 167, "gross": 176}, 8000: {"klein": 170, "gross": 167}}
    a, b = ergebnis[5000], ergebnis[8000]
    im_text(f"in {de(a['klein'] / 2, 1)} % bzw. {de(a['gross'] / 2, 1)} % (Block A) und {de(b['klein'] / 2, 1)} % bzw. {de(b['gross'] / 2, 1)} % (Block B)")
    # die Tabelle benutzt die Regel „kleinster Aktionsindex“
    assert int((T.gitter(0.0, 5000)["gmin"][:, J[20]] <= 1).sum()) == a["klein"]


# --- Weiterlauf -------------------------------------------------------------------------------------------------------------------------------

def test_weiterlauf_tabelle():
    soll = {0.0: "0,685 / 0,060 / 0,005 / 0,000 / 0,000 / 0,000 / 0,000", 0.1: "0,848 / 0,165 / 0,073 / 0,058 / 0,054 / 0,040 / 0,001", 0.2: "0,931 / 0,313 / 0,182 / 0,148 / 0,117 / 0,038 / 0,000"}
    for p, text in soll.items():
        e = T.weiter(p)
        assert e.shape == (200, len(C.WEITER_XS))
        assert " / ".join(de(float(np.nanmean(e[:, i]))) for i in range(len(C.WEITER_XS))) == text
        im_text(text)
    zaehl = {X: [int(np.isnan(T.weiter(p)[:, C.WEITER_XS.index(X)]).sum()) for p in C.P_WERTE] for X in C.WEITER_XS}
    assert zaehl == {0: [0, 0, 0], 1: [0, 0, 0], 3: [0, 0, 0], 5: [0, 0, 0], 20: [0, 0, 0], 100: [0, 7, 3], 1000: [0, 4, 4]}
    im_text("Bei *X* = 100 erreicht die beste Politik das Ziel vom Start aus nicht sicher in 0 / 7 / 3, bei *X* = 1000 in 0 / 4 / 4 von 200 Labyrinthen", "bei den kleineren Strafen der Tabelle in keinem")
    assert C.WEITER_XS == (0, 1, 3, 5, 20, 100, 1000)
    im_text("bei *X* = 0 / 1 / 3 / 5 / 20 / 100 / 1000")


def test_weiterlauf_stichprobe_neu_gerechnet():
    for seed, p in ((5000, 0.1), (5003, 0.2), (5005, 0.0)):
        zeile = next(z for z in T.weiter_zeilen(p) if z["seed"] == seed)
        neu = Ev.weiter_zeile(seed, p)["ein"]
        for a, b in zip(zeile["ein"], neu):
            assert (a is None) == (b is None) and (a is None or a == pytest.approx(b, abs=1e-5))


# --- Tabellen: Aufbau und Stichproben ----------------------------------------------------------------------------------------------------

def test_tabellen_aufbau():
    for p in C.P_WERTE:
        z = T.gitter_zeilen(p)
        assert len(z) == 2 * C.N_PRO_BLOCK
        assert [r["seed"] for r in z] == list(range(5000, 5200)) + list(range(8000, 8200))
        assert all(len(r["aus"]) == len(C.XS) and len(r["pz"]) == len(C.XS) for r in z)
        for blk in C.BLOCKS:
            assert [r["seed"] for r in T.huelle_zeilen(p, blk)] == list(range(blk, blk + C.N_HUELLE))
    assert len(C.XS) == 25
    im_text("über das Strafgitter 0 bis 1000 (25 Werte)")


def test_gitter_stichprobe_neu_gerechnet():
    for seed, p in ((5000, 0.1), (8012, 0.2), (5003, 0.0)):
        zeile = next(z for z in T.gitter_zeilen(p) if z["seed"] == seed)
        neu = Ev.gitter_zeile(seed, p)
        assert zeile["aus"] == neu["aus"] and zeile["gmin"] == neu["gmin"] and zeile["laenge"] == neu["laenge"]
        assert zeile["dmax"] == neu["dmax"] and zeile["gstart"] == neu["gstart"] and zeile["bes20"] == neu["bes20"]
        for k in ("pz", "pg", "r20", "r100"):
            assert zeile[k] == pytest.approx(neu[k], abs=1e-5)
        assert zeile["xz"] == pytest.approx(neu["xz"], abs=1e-5)


def test_readme_verweist_auf_alle_tests_der_tabelle():
    """Die Zuordnung „Zahl → Test“ der README nennt nur Tests, die es gibt."""
    import re
    namen = set(re.findall(r"^def (test_\w+)", Path(__file__).read_text(encoding="utf-8"), flags=re.M))
    genannt = set(re.findall(r"`(test_\w+)`", README))
    assert genannt and genannt <= namen, genannt - namen
