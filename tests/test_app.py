"""End-to-end Smoke-Test über Streamlits AppTest: Standard, jeder Button, jeder Regler an Minimum und Maximum, jede Voreinstellung, beide Gefahr-Arten, der teuerste Randfall (Laufzeit)."""

import os
import time
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import sth_constants as C

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "600"))


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _titel(at):
    return [s.value for s in at.subheader] + [m.value for m in at.markdown if m.value.startswith("## ")]


def test_die_seite_zeigt_alle_abschnitte_metriken_und_verdikte():
    at = _fresh_app()
    titel = _titel(at)
    for t in ("## 1️⃣ Ein Labyrinth, ein Weg", "🔬 Wo liegt die Schwelle?", "🗺️ Alle Labyrinthe", "⚖️ Wenn die wahre Strafe anders ist", "🚧 Wo die Annahmen enden"):
        assert t in titel, t
    assert len(at.metric) == 4
    assert len(at.success) + len(at.info) + len(at.warning) >= 4
    assert len(at.dataframe) == 2                       # Regret-Tabelle und Tabelle zum Weiterlaufen
    labels = [e.label for e in at.expander]
    for t in ("So ist die Demo aufgebaut", "🧮 Beispiel von Hand: die Schwelle und die Treppe", "📐 Mathematische Formulierung"):
        assert t in labels, t


def test_jeder_button_laeuft_durch():
    labels = [b.label for b in _fresh_app().button]
    assert labels
    for index, label in enumerate(labels):
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


@pytest.mark.parametrize("key,wert", [("x_slider", 0), ("x_slider", 100), ("p_select", 0.0), ("p_select", 0.2), ("xw_select", 20), ("xw_select", 100)])
def test_stufenregler_an_den_grenzen(key, wert):
    at = _fresh_app()
    at.sidebar.select_slider(key=key).set_value(wert).run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]


@pytest.mark.parametrize("seed", [C.SEED_MIN, C.SEED_MAX])
@pytest.mark.parametrize("p", [0.0, 0.2])
def test_seed_an_den_grenzen(seed, p):
    at = _fresh_app()
    at.sidebar.select_slider(key="p_select").set_value(p).run(timeout=TIMEOUT)
    at.sidebar.number_input(key="seed_input").set_value(seed).run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]


def test_sehr_hohe_strafen_jede_gitterstufe_ueber_100():
    at = _fresh_app()
    at.sidebar.toggle(key="hoch_toggle").set_value(True).run(timeout=TIMEOUT)
    for x in [v for v in C.XS if v > C.X_GRENZE_NORMAL]:
        at.sidebar.select_slider(key="x_slider").set_value(x).run(timeout=TIMEOUT)
        assert not at.exception, (x, [str(e) for e in at.exception])


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jede_voreinstellung(name):
    at = _fresh_app()
    at.sidebar.button(key=f"preset_{name}").click().run(timeout=TIMEOUT)
    assert not at.exception, (name, [str(e) for e in at.exception])
    assert len(at.metric) == 4


@pytest.mark.parametrize("p", C.P_WERTE)
def test_weiterlaufen_an_und_aus(p):
    at = _fresh_app()
    at.sidebar.select_slider(key="p_select").set_value(p).run(timeout=TIMEOUT)
    at.sidebar.toggle(key="weiter_toggle").set_value(True).run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert any(i.value.startswith("Die Schwelle und die Wertkurve gelten für **absorbierende** Gefahr") for i in at.info)
    assert [m.label for m in at.metric][2] == "Gefahr-Eintritte"
    at.sidebar.toggle(key="weiter_toggle").set_value(False).run(timeout=TIMEOUT)
    assert not at.exception and [m.label for m in at.metric][2] == "P(Gefahr)"


def test_zufalls_button_setzt_den_seed_und_die_seite_rechnet_weiter(monkeypatch):
    monkeypatch.setattr("random.randint", lambda a, b: 4242)
    at = _fresh_app()
    assert at.sidebar.number_input(key="seed_input").value == C.DEFAULT_SEED
    labels = [b.label for b in at.sidebar.button]
    at.sidebar.button[labels.index("🎲 Anderes Labyrinth")].click().run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert at.sidebar.number_input(key="seed_input").value == 4242
    assert any(c.value.startswith("Labyrinth 4242:") for c in at.caption)


def test_teuerster_randfall_unter_zwei_minuten():
    """Alle Regler am teuersten Rand: Rutschen 0,2, Strafe 1000, Seed am Maximum, Regret-Kurve für das Labyrinth, Wertkurve bis 3000: unter 120 s."""
    at = _fresh_app()
    t0 = time.perf_counter()
    at.sidebar.select_slider(key="p_select").set_value(0.2).run(timeout=TIMEOUT)
    at.sidebar.toggle(key="hoch_toggle").set_value(True).run(timeout=TIMEOUT)
    at.sidebar.select_slider(key="x_slider").set_value(1000).run(timeout=TIMEOUT)
    at.sidebar.number_input(key="seed_input").set_value(C.SEED_MAX).run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert time.perf_counter() - t0 < 120
