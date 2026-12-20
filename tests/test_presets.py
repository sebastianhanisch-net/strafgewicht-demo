"""Voreinstellungen, Permalink (Begrenzen, Einrasten) und der Schalter für hohe Strafen."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import sth_constants as C
import sth_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def test_jedes_preset_setzt_jeden_regler_in_den_grenzen():
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert name in C.PRESET_HELP and C.PRESET_HELP[name], name
        assert preset["x"] in C.XS and preset["p"] in C.P_WERTE and preset["xw"] in C.XW_WERTE
        assert C.SEED_MIN <= preset["seed"] <= C.SEED_MAX
        assert preset["hoch"] == (preset["x"] > C.X_GRENZE_NORMAL), name      # eine Strafe über 100 gibt es nur mit dem Schalter


def test_die_presets_sind_verschieden_und_das_erste_ist_der_standard():
    werte = [tuple(sorted(p.items())) for p in C.PRESETS.values()]
    assert len(set(werte)) == len(werte)
    erstes = next(iter(C.PRESETS.values()))
    assert (erstes["x"], erstes["p"], erstes["seed"], erstes["xw"], erstes["hoch"], erstes["weiter"]) == (
        C.DEFAULT_X, C.DEFAULT_P, C.DEFAULT_SEED, C.DEFAULT_XW, False, False)


@pytest.mark.parametrize("roh,soll", [("2.4", 2), ("2.6", 3), ("0", 0), ("-5", 0), ("1000", 1000), ("99999", 1000), ("0.3", 0.5), ("0.2", 0), ("7.1", 8)])
def test_x_rastet_auf_das_gitter_ein(roh, soll):
    """Der Strafregler kennt nur die Werte des Messgitters: der nächste gilt (0,2 liegt näher an 0 als an 0,5, 0,3 näher an 0,5)."""
    assert P.SETTING_SPECS["x_slider"].caster(roh) == soll


def test_gleichstand_beim_einrasten_nimmt_den_kleineren_wert():
    assert P.SETTING_SPECS["x_slider"].caster("7") == 6      # 7 liegt gleich weit von 6 und 8
    assert P.SETTING_SPECS["p_select"].caster("0.16") == 0.2 and P.SETTING_SPECS["p_select"].caster("0.14") == 0.1
    assert P.SETTING_SPECS["xw_select"].caster("60") == 20 and P.SETTING_SPECS["xw_select"].caster("61") == 100


def test_unsinnige_werte_werden_abgelehnt():
    for key in ("x_slider", "p_select", "xw_select"):
        for roh in ("abc", "nan", "inf"):
            with pytest.raises(ValueError):
                P.SETTING_SPECS[key].caster(roh)
    for key in ("hoch_toggle", "weiter_toggle"):
        with pytest.raises(ValueError):
            P.SETTING_SPECS[key].caster("vielleicht")
    assert P.SETTING_SPECS["hoch_toggle"].caster("ja") is True and P.SETTING_SPECS["weiter_toggle"].caster("0") is False


def _app(**params):
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    for k, v in params.items():
        at.query_params[k] = str(v)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_permalink_setzt_die_regler():
    at = _app(x=5, p=0.2, seed=8012, xw=20, weiter=1)
    assert at.sidebar.select_slider(key="x_slider").value == 5
    assert at.sidebar.select_slider(key="p_select").value == 0.2
    assert at.sidebar.number_input(key="seed_input").value == 8012
    assert at.sidebar.select_slider(key="xw_select").value == 20
    assert at.sidebar.toggle(key="weiter_toggle").value is True and at.sidebar.toggle(key="hoch_toggle").value is False


def test_permalink_begrenzt_und_rastet_ein():
    at = _app(x=99999, p=0.14, seed=-5, xw=61)
    assert at.sidebar.select_slider(key="x_slider").value == 1000 and at.sidebar.toggle(key="hoch_toggle").value is True
    assert at.sidebar.select_slider(key="p_select").value == 0.1
    assert at.sidebar.number_input(key="seed_input").value == C.SEED_MIN
    assert at.sidebar.select_slider(key="xw_select").value == 100


def test_strafe_ueber_100_aus_der_adresse_schaltet_den_schalter_ein():
    at = _app(x=200, hoch=0)
    assert at.sidebar.toggle(key="hoch_toggle").value is True
    assert at.sidebar.select_slider(key="x_slider").value == 200


def test_regler_zeigt_nur_bis_100_solange_der_schalter_aus_ist():
    at = _app()
    assert len(at.sidebar.select_slider(key="x_slider").options) == len(C.X_REGLER)
    at.sidebar.toggle(key="hoch_toggle").set_value(True).run()
    assert not at.exception
    assert len(at.sidebar.select_slider(key="x_slider").options) == len(C.XS)


def test_schalter_ausschalten_setzt_eine_hohe_strafe_auf_100():
    at = _app()
    at.sidebar.button(key="preset_Zu viel Strafe: Wartetrick").click().run()
    assert at.sidebar.select_slider(key="x_slider").value == 1000 and at.sidebar.toggle(key="hoch_toggle").value is True
    at.sidebar.toggle(key="hoch_toggle").set_value(False).run()
    assert not at.exception
    assert at.sidebar.select_slider(key="x_slider").value == 100


def test_apply_preset_ueberschreibt_alle_regler():
    at = _app()
    at.sidebar.select_slider(key="p_select").set_value(0.2).run()
    at.sidebar.toggle(key="weiter_toggle").set_value(True).run()
    erstes = next(iter(C.PRESETS))
    at.sidebar.button(key=f"preset_{erstes}").click().run()
    assert at.sidebar.select_slider(key="p_select").value == 0.0 and at.sidebar.toggle(key="weiter_toggle").value is False
