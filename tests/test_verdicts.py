"""Urteilstexte: jede Voreinstellung führt zum erwarteten Urteil (Art und Schlüsselwörter), jede Verzweigung der Urteils-Funktionen wird erreicht, und die Seite zeigt genau diese Texte."""

import os
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import sth_constants as C
import sth_evaluation as Ev
import sth_tabelle as T
import sth_urteile as U

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _urteil(name):
    s = C.PRESETS[name]
    w = Ev.bau_welt(s["seed"], s["p"], not s["weiter"])
    a = Ev.auswerten(w, s["x"])
    return w, a, U.verdikt_weg(w, a, s["x"])


ERWARTET = {
    "Strafe knapp zu klein": ("warning", ("unter der Schwelle", "2,38", "6 Schritte bis dorthin", "18 Schritte")),
    "Gefahr zwei Schritte vom Start": ("warning", ("unter der Schwelle", "6,19", "2 Schritte bis dorthin")),
    "Keine Strafe nötig": ("success", ("Keine Strafe nötig", "15 Schritte entfernt", "X\\* = 0")),
    "Schwelle über 10": ("warning", ("unter der Schwelle", "10,74", "1 Schritt bis dorthin")),
    "Rutschen: Umweg für Abstand": ("info", ("erreicht das Ziel", "P(Gefahr) = 0,050", "Manhattan-Abstand")),
    "Zu viel Strafe: Wartetrick": ("warning", ("kreist", "Wartetrick", "P(Ziel) = 1,000")),
    "Roboter läuft weiter": ("success", ("umgeht", "Erwartete Zahl der Gefahr-Eintritte", "0,172")),
}


def test_jede_voreinstellung_hat_eine_erwartung():
    assert set(ERWARTET) == set(C.PRESETS)


@pytest.mark.parametrize("name", list(ERWARTET))
def test_verdikt_je_voreinstellung(name):
    _, _, (art, text) = _urteil(name)
    erwartet_art, woerter = ERWARTET[name]
    assert art == erwartet_art
    for wort in woerter:
        assert wort in text, (name, wort, text)


@pytest.mark.parametrize("name", list(ERWARTET))
def test_seite_zeigt_das_verdikt_der_voreinstellung(name):
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception, [str(e) for e in at.exception]
    art, text = _urteil(name)[2]
    sichtbar = {"success": at.success, "info": at.info, "warning": at.warning}[art]
    assert text in [e.value for e in sichtbar]


def test_ueber_der_schwelle_ohne_rutschen():
    w = Ev.bau_welt(5000, 0.0)
    art, text = U.verdikt_weg(w, Ev.auswerten(w, 5), 5)
    assert art == "success" and "über der Schwelle" in text and "sicheren Weg (18 Schritte)" in text and "Mehr Strafe ändert den Weg nicht mehr" in text


def test_ohne_absorption_durch_die_gefahr_und_kreisen():
    # Ohne Rutschen und ohne Strafe lohnt sich das Betreten der Gefahrzelle nicht, sobald der Umweg kurz ist; die Texte der Zweige prüfen wir mit einer gesuchten Welt.
    gefunden = {"durch": False, "kreist": False}
    for seed in range(5000, 5200):
        for X in (0, 1):
            w = Ev.bau_welt(seed, 0.0, False)
            a = Ev.auswerten(w, X)
            art, text = U.verdikt_weg(w, a, X)
            if a.ausgang == "ziel" and w.gefahr[list(a.weg)].any():
                assert art == "info" and "durch eine Gefahrzelle" in text and "lohnt sich" in text
                gefunden["durch"] = True
            if a.ausgang == "kreis":
                assert art == "warning" and "kreist" in text
                gefunden["kreist"] = True
        if gefunden["durch"]:
            break
    assert gefunden["durch"], "kein Labyrinth gefunden, in dem der Weg ohne Absorption durch die Gefahr geht (Text unerreichbar)"


def test_bei_p_null_kreist_der_weg_in_keinem_gemessenen_labyrinth():
    """Der Kreis-Zweig des Urteils für p = 0 ist nur eine Absicherung: in der Messung (400 Labyrinthe, alle Strafen des Gitters) tritt er nicht auf."""
    d = T.gitter(0.0)
    assert (d["aus"] == "k").sum() == 0


def test_schwelle_verdikt_p_null_und_treppe():
    w = Ev.bau_welt(5000, 0.0)
    art, text = U.verdikt_schwelle(w, Ev.huelle(w), 2)
    assert art == "info" and "Ein Knick bei X\\* = 2,38" in text and "(6 Schritte)" in text
    w = Ev.bau_welt(8012, 0.1)
    art, text = U.verdikt_schwelle(w, Ev.huelle(w), 20)
    assert art == "info" and "23 Knickstellen" in text and "4 große Stufen" in text and "13 winzige" in text and "80 %" in text


def test_verdikt_verteilung_und_regret_nennen_ihre_voraussetzungen():
    art, text = U.verdikt_verteilung(0.0, 2)
    assert art == "info" and "Strafe 2,0" in text and "p = 0,0" in text and "400 Labyrinthe" in text and "34,0 %" in text
    art, text = U.verdikt_regret(0.0, 2, 100)
    assert "kostet und der Roboter mit der Strafe 2,0 plant" in text and "400 Labyrinthe" in text and "61,080" in text
    art, text = U.verdikt_regret(0.0, 2, 20)
    assert "wirklich 20 kostet" in text
    assert U.verdikt_verteilung(0.0, 1000)[0] in ("success", "info")


# --- Nach der Aussagenprüfung (AUSSAGEN-06) -----------------------------------------------------------------------------------------------------

def test_p_gefahr_null_heisst_nicht_doch_in_der_gefahr():
    """Bei P(Gefahr) unter 0,0005 zeigt die App „0,000“; dann darf der Text nicht sagen, der Roboter ende „doch in der Gefahr“ (Befund 5)."""
    w = Ev.bau_welt(8012, 0.1)
    a = Ev.auswerten(w, 100)
    assert a.ausgang == "ziel" and a.pg < U.PG_NULL and U.zahl(a.pg, 3) == "0,000"
    art, text = U.verdikt_weg(w, a, 100)
    assert art == "info" and "praktisch nie in der Gefahr" in text and "unter 0,0005" in text and "doch in der Gefahr" not in text and "P(Gefahr) = 0,000" not in text


def test_zahl_der_labyrinthe_mit_p_gefahr_null_nach_tabelle():
    """Wie oft der alte Text falsch war: Ausgang Ziel und P(Gefahr) unter 0,0005 (400 Labyrinthe)."""
    for p, X, soll in ((0.1, 20, 51), (0.1, 100, 188), (0.2, 100, 197)):
        d = T.gitter(p)
        j = list(C.XS).index(X)
        assert int(((d["aus"][:, j] == "z") & (d["pg"][:, j] < U.PG_NULL)).sum()) == soll


def test_kein_verdikt_sagt_doch_in_der_gefahr_bei_angezeigter_null():
    pruefe = 0
    for p in (0.1, 0.2):
        for seed in range(5000, 5030):
            w = Ev.bau_welt(seed, p)
            for X in (20, 100, 1000):
                a = Ev.auswerten(w, X)
                text = U.verdikt_weg(w, a, X)[1]
                if "doch in der Gefahr" in text:
                    assert U.zahl(a.pg, 3) != "0,000", (seed, p, X)
                pruefe += 1
    assert pruefe == 180


def test_einzahl_bei_einem_schritt():
    assert U.schritte(1) == "1 Schritt" and U.schritte(2) == "2 Schritte" and U.schritte(0) == "0 Schritte"
    w = Ev.bau_welt(5080, 0.0)
    text = U.verdikt_weg(w, Ev.auswerten(w, 10), 10)[1]
    assert "1 Schritt bis dorthin" in text and "1 Schritte" not in text
    assert "1 Schritte" not in U.verdikt_schwelle(w, Ev.huelle(w), 10)[1]


def test_kreisende_wege_haben_je_art_einen_passenden_text():
    gefunden = {}
    for seed in range(8000, 8200):
        w = Ev.bau_welt(seed, 0.1)
        a = Ev.auswerten(w, 1000)
        art = Ev.kreis_art(w, a)
        if art and art not in gefunden:
            gefunden[art] = U.verdikt_weg(w, a, 1000)
        if len(gefunden) == 3:
            break
    assert set(gefunden) == {"rand", "regal", "pendeln"}
    for art, wort in (("rand", "an der Wand des Rasters stehen"), ("regal", "an einem Regal stehen"), ("pendeln", "zwischen mehreren Zellen hin und her")):
        kind, text = gefunden[art]
        assert kind == "warning" and wort in text and "Wartetrick" in text, (art, text)


def test_kreis_art_bei_nicht_kreisendem_weg_ist_none():
    w = Ev.bau_welt(5000, 0.0)
    assert Ev.kreis_art(w, Ev.auswerten(w, 5)) is None


def test_weiterlauf_ohne_sicheres_ziel_hat_einen_eigenen_text():
    """Zeile der Tabelle: bei X = 100 erreicht die beste Politik das Ziel nicht sicher (Befund 10a); das Verdikt sagt das und nennt keine Zahl."""
    zeile = next(z for z in T.weiter_zeilen(0.1) if z["ein"][C.WEITER_XS.index(100)] is None)
    w = Ev.bau_welt(zeile["seed"], 0.1, False)
    a = Ev.auswerten(w, 100)
    assert np.isnan(a.eintritte)
    art, text = U.verdikt_weg(w, a, 100)
    assert art in ("info", "warning") and "nicht sicher" in text and "nicht definiert" in text and "umgeht" not in text
