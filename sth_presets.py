"""Permalink (Begrenzen, Einrasten), Voreinstellungen und Zufalls-Button (Standardmuster aus dem Demo-Portfolio).

Alle Regler stehen immer in der Seitenleiste (keiner wird ausgeblendet), das KEPT-Muster ist deshalb nicht nötig. Der Strafregler zeigt die Werte bis 100; die Werte 150 bis 1000
(Wartetrick) schaltet ein eigener Schalter in den weiteren Einstellungen frei. Ein Wert über 100 aus Permalink oder Voreinstellung schaltet ihn mit ein."""

import math
import random
from dataclasses import dataclass
from typing import Callable

import streamlit as st

import sth_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: Callable
    default: object
    lo: float | None = None
    hi: float | None = None


def _naechster(werte):
    """Auf den nächsten erlaubten Wert einrasten (kleinerer Wert bei Gleichstand); der Rückgabewert ist ein Element von `werte`."""
    def cast(value):
        x = float(value)
        if not math.isfinite(x):
            raise ValueError(value)
        return min(werte, key=lambda w: (abs(w - x), w))
    return cast


def _ja_nein(value):
    text = str(value).strip().lower()
    if text in ("1", "true", "ja"):
        return True
    if text in ("0", "false", "nein"):
        return False
    raise ValueError(value)


SETTING_SPECS = {
    "x_slider": SettingSpec("x", _naechster(C.XS), C.DEFAULT_X, C.XS[0], C.XS[-1]),
    "p_select": SettingSpec("p", _naechster(C.P_WERTE), C.DEFAULT_P, C.P_WERTE[0], C.P_WERTE[-1]),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, C.SEED_MIN, C.SEED_MAX),
    "xw_select": SettingSpec("xw", _naechster(C.XW_WERTE), C.DEFAULT_XW, C.XW_WERTE[0], C.XW_WERTE[-1]),
    "hoch_toggle": SettingSpec("hoch", _ja_nein, False),
    "weiter_toggle": SettingSpec("weiter", _ja_nein, False),
}
PRESET_KEYS = {"x": "x_slider", "p": "p_select", "seed": "seed_input", "xw": "xw_select", "hoch": "hoch_toggle", "weiter": "weiter_toggle"}


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt; eine Strafe über 100 schaltet den Schalter für hohe Strafen ein."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            if spec.lo is not None:
                value = max(spec.lo, value)
            if spec.hi is not None:
                value = min(spec.hi, value)
            st.session_state[state_key] = value
    if st.session_state.get("x_slider", 0) > C.X_GRENZE_NORMAL:
        st.session_state["hoch_toggle"] = True
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            if isinstance(value, bool):
                value = int(value)
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = C.PRESETS[name][key]


def hoch_geaendert():
    """Schalter für hohe Strafen ausgeschaltet: eine Strafe über 100 fällt auf 100 zurück (der Regler kennt sie dann nicht mehr)."""
    if not st.session_state.get("hoch_toggle") and st.session_state.get("x_slider", 0) > C.X_GRENZE_NORMAL:
        st.session_state["x_slider"] = C.X_GRENZE_NORMAL


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None (zustandslos, über alle Regler aus SETTING_SPECS)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(st.session_state.get(state_key, SETTING_SPECS[state_key].default) == preset[preset_key_of[state_key]] for state_key in SETTING_SPECS):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispiel laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(C.SEED_MIN, C.SEED_MAX)
