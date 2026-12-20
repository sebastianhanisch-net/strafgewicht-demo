"""Die Kern-Kopien (`sth_rng.py`, `sth_welt.py`, `sth_loeser.py`, `sth_erweiterung.py`) sind wortgleich zum Kern des Reward-Design-Reihe bis auf die Importe; die Labyrinthe sind bitgleich.

* Prüfsummen der vier Dateien: ändert jemand die Logik in einer Kopie, schlägt der Test an (Textkorrekturen in kopierten Hilfsmodulen vermeiden, DEMO-PLAYBOOK §11a Punkt 11).
* SplitMix64 gegen eine reine Python-Ganzzahlrechnung und gegen die Referenzwerte des Kerns.
* Labyrinth, Gefahrzellen und Schwelle der Voreinstellungs-Seeds (festgehalten bei der Messreihe 16).
* Liegt der Kern-Ordner der Planung auf dem Rechner (nur lokal), ist die Kopie zusätzlich textgleich bis auf die Importzeilen."""

import hashlib
from pathlib import Path

import numpy as np
import pytest

import sth_constants as C
import sth_erweiterung as E
import sth_evaluation as Ev
import sth_rng as R

ROOT = Path(__file__).resolve().parent.parent

SHA256 = {
    "sth_rng.py": "76eb2bca74ed0acf557f780937f4f2bf8b07178ec9a36f6b27da0f28e8cdd186",
    "sth_welt.py": "8e076f0fb53865362d167e1554b49de59dc8909ec27241afbef23bfe7fd6eebe",
    "sth_loeser.py": "28c2d8fc8e62516730e822d7a0f43f2177e245672cb0c9bfcda387629584c642",
    "sth_erweiterung.py": "074db8643d1826fc2a07a2f04fa49e74629562dfc7740fc1582c243e4fedcd30",
}


@pytest.mark.parametrize("datei", sorted(SHA256))
def test_pruefsumme_der_kopie(datei):
    assert hashlib.sha256((ROOT / datei).read_bytes()).hexdigest() == SHA256[datei]


def _splitmix_python(seed, i):
    """SplitMix64, Wert Nummer i (ab 0), mit Python-Ganzzahlen (unabhängig von numpy)."""
    m = (1 << 64) - 1
    z = (seed + (i + 1) * 0x9E3779B97F4A7C15) & m
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & m
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m
    return z ^ (z >> 31)


def test_splitmix_gegen_ganzzahlrechnung_und_referenz():
    assert tuple(int(x) for x in R.splitmix_u64(0, [0, 1, 2])) == R.REFERENZ_SEED0
    for seed in (0, 1234567, 5777, 2 ** 63 + 5):
        werte = R.splitmix_u64(seed, np.arange(50))
        assert [int(x) for x in werte] == [_splitmix_python(seed, i) for i in range(50)]


def test_zaehlerbasiert_reihenfolge_egal():
    a = R.uniform(5000, R.STROM_WAND, 0, np.arange(100))
    b = R.uniform(5000, R.STROM_WAND, 0, np.arange(100)[::-1])[::-1]
    assert (a == b).all() and ((0 <= a) & (a < 1)).all()


LABYRINTH_PRUEFSUMMEN = {
    5000: ("ef94f36e92fc53e5e4d21c474bb675bfa0636c63f1bc9bcbf9b1756fe762dcd4", 71, 4, 2.384049),
    5003: ("056e207d951bf1f88c8d9369e43a21220b2830159962bbf9944d07b5ddc1bc81", 80, 4, 6.191103),
    5005: ("290699d28d7ae132e3ace209ab20f99542ed601dbf9ed33d2df8bd1228102461", 65, 3, 0.0),
    5080: ("3393ba1398cfe190a0757caad82d445ab524a907bd4f3e0b7e851d1987275a84", 71, 4, 10.739662),
    8012: ("12b2ee5eef41b1c9999dd529d894bef875c9496b426fd03ba3a0ecee945644e7", 81, 4, 3.350208),
    8000: ("331835c71293be816ec18aaeeca4c1a730bd160f9776d9556c69509e9d2601f7", 77, 4, 1.408130),
}


@pytest.mark.parametrize("seed", sorted(LABYRINTH_PRUEFSUMMEN))
def test_labyrinth_bitgleich_zu_den_festgehaltenen_seeds(seed):
    """Regale, Gefahrzellen (Rangschlüssel, Gefahr-Seed = Seed + 777) und Zellenzahl: die Prüfsumme über die Wand-Matrix und die Gefahrzellen ändert sich nur, wenn die Erzeugung sich ändert."""
    summe, n, k, xstern = LABYRINTH_PRUEFSUMMEN[seed]
    w = Ev.bau_welt(seed, 0.0)
    daten = bytes(np.packbits(w.wand.astype(np.uint8))) + bytes(sorted(int(i) for i in np.flatnonzero(w.gefahr)))
    assert hashlib.sha256(daten).hexdigest() == summe
    assert w.n == n and int(w.gefahr.sum()) == k
    assert E.x_formel(w, C.GAMMA)[0] == pytest.approx(xstern, abs=1e-5)


def _ohne_importe(text):
    return "\n".join(z for z in text.splitlines() if not z.lstrip().startswith(("import ", "from ")))


@pytest.mark.parametrize("kopie,original", [("sth_rng.py", "rw_rng.py"), ("sth_welt.py", "rw_welt.py"), ("sth_loeser.py", "rw_loeser.py")])
def test_textgleich_zum_kern_wenn_vorhanden(kopie, original):
    kern = ROOT.parent / "reward-planung" / "kern" / original
    if not kern.exists():
        pytest.skip("Kern-Ordner der Planung liegt nicht auf diesem Rechner (nur lokal prüfbar)")
    assert _ohne_importe((ROOT / kopie).read_text(encoding="utf-8")) == _ohne_importe(kern.read_text(encoding="utf-8"))
    assert (ROOT / kopie).read_text(encoding="utf-8").count("\n") == kern.read_text(encoding="utf-8").count("\n")


def test_erweiterung_textgleich_wenn_vorhanden():
    erw = ROOT.parent / "reward-planung" / "kern_erweiterung_stueck6.py"
    if not erw.exists():
        pytest.skip("Erweiterung der Planung liegt nicht auf diesem Rechner (nur lokal prüfbar)")
    assert _ohne_importe((ROOT / "sth_erweiterung.py").read_text(encoding="utf-8")) == _ohne_importe(erw.read_text(encoding="utf-8"))
