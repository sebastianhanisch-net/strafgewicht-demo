"""Gemeinsame Pfade, BLAS auf einem Thread (vor dem ersten numpy-Import) und die Mini-Instanzen, an denen jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import sth_erweiterung as E  # noqa: E402
import sth_welt as W  # noqa: E402


def leere_welt(zeilen, spalten, p=0.0, gefahr=()):
    """Raster ohne Regale; Start unten links, Ziel oben rechts; Gefahrzellen als Liste (Zeile, Spalte), absorbierend."""
    w = W.baue_welt(np.zeros((zeilen, spalten), dtype=bool), p=p)
    return E.setze_gefahr(w, list(gefahr)) if gefahr else w


@pytest.fixture
def welt_8x8():
    """8 x 8 leer, Gefahrzelle (6,1) zwei Schritte vom Start (7,0): sicherer Weg n = 14, Weg zur Gefahr m = 2 (Handrechnung in test_algorithm.py)."""
    return leere_welt(8, 8, 0.0, [(6, 1)])


@pytest.fixture
def welt_2x3():
    """2 x 3, Gefahr (0,1), Ziel (0,2), Start (1,0), p = 0,2: die Welt mit den exakten Brüchen 26540/5329 und den Knickstellen 11105/128 und 1525/16."""
    return leere_welt(2, 3, 0.2, [(0, 1)])
