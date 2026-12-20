"""Die vorgerechneten Tabellen lesen und zusammenfassen (erzeugt von `tools/sth_tabellen.py` mit den Funktionen aus `sth_evaluation.py`).

Gitter: je Rutschwahrscheinlichkeit p und Labyrinth eine Zeile über das Strafgitter C.XS (400 Labyrinthe je p, zwei Blöcke). Hülle: die exakte Wertkurve bis X = 3000
für 100 Labyrinthe je Block. Weiter: nicht absorbierende Gefahr (Block 5000, 200 Labyrinthe)."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

import sth_constants as C
import sth_evaluation as Ev

HIER = Path(__file__).resolve().parent


@lru_cache(maxsize=None)
def _lade(name):
    return json.loads((HIER / name).read_text(encoding="utf-8"))


def gitter_zeilen(p, block=None):
    """Zeilen (Dicts) des Gitters für die Rutschwahrscheinlichkeit p; block None: beide Blöcke hintereinander (Block 5000 zuerst)."""
    z = _lade("sth_tabelle_gitter.json")["zeilen"][str(float(p))]
    return z[str(block)] if block is not None else z[str(C.BLOCKS[0])] + z[str(C.BLOCKS[1])]


def huelle_zeilen(p, block=None):
    z = _lade("sth_tabelle_huelle.json")["zeilen"][str(float(p))]
    return z[str(block)] if block is not None else z[str(C.BLOCKS[0])] + z[str(C.BLOCKS[1])]


def weiter_zeilen(p):
    return _lade("sth_tabelle_weiter.json")["zeilen"][str(float(p))]


def _nan(liste):
    return np.array([np.nan if x is None else x for x in liste], dtype=float)


@lru_cache(maxsize=None)
def gitter(p, block=None):
    """Arrays über (Labyrinth, Strafgitter) für p: aus (Zeichen z/g/k), pz, pg, r20, r100, gmin, laenge; je Labyrinth xz, xform, dmax, gstart, bes20, seed."""
    zeilen = gitter_zeilen(p, block)
    n = len(zeilen)
    d = {k: np.array([z[k] for z in zeilen], dtype=float) for k in ("pz", "pg", "r20", "r100", "gmin", "laenge")}
    d["aus"] = np.array([list(z["aus"]) for z in zeilen])
    for k in ("xz", "xform"):
        d[k] = _nan([z[k] for z in zeilen])
    for k in ("dmax", "gstart", "bes20", "seed"):
        d[k] = np.array([z[k] for z in zeilen])
    d["n"] = n
    return d


def spalte(X):
    """Index von X im Strafgitter."""
    return list(C.XS).index(X)


def anteile(d, X):
    """Anteil der Labyrinthe, deren geplanter Weg bei X im Ziel / in der Gefahr / im Kreis endet."""
    j = spalte(X)
    return {a: float(np.mean(d["aus"][:, j] == a)) for a in "zgk"}


def spaetestens(wahr, bis, xs=C.XS):
    """Je Labyrinth (Zeile von `wahr`, bool über das Strafgitter): kleinster Gitterwert X, ab dem die Aussage für ALLE Gitterwerte bis `bis` gilt; nan, wenn sie bei `bis` nicht gilt."""
    n = max(k for k, X in enumerate(xs) if X <= bis) + 1
    out = np.full(wahr.shape[0], np.nan)
    for i, zeile in enumerate(wahr[:, :n]):
        if not zeile[-1]:
            continue
        j = n - 1
        while j > 0 and zeile[j - 1]:
            j -= 1
        out[i] = xs[j]
    return out


@lru_cache(maxsize=None)
def huelle_kennzahlen(p, block=None):
    """Kennzahlen der Hüllen (`Ev.treppe_kennzahlen`) als Arrays über die Labyrinthe."""
    zeilen = huelle_zeilen(p, block)
    ks = [Ev.treppe_kennzahlen(Ev.segs_aus_zeile(z)) for z in zeilen]
    return {k: np.array([x[k] for x in ks], dtype=float) for k in ks[0]}


@lru_cache(maxsize=None)
def weiter(p):
    """Erwartete Zahl der Gefahr-Eintritte (nicht absorbierende Gefahr) über (Labyrinth, WEITER_XS); nan: das Ziel wird vom Start aus nicht sicher erreicht."""
    return np.array([_nan(z["ein"]) for z in weiter_zeilen(p)])
