"""Erzeugt die vorgerechneten Tabellen der Demo (Aufruf aus dem Demo-Ordner: python tools/sth_tabellen.py [gitter|huelle|weiter|luecke|alle]).

* sth_tabelle_gitter.json: je Rutschwahrscheinlichkeit p und Block (Seeds 5000..5199, 8000..8199) und Labyrinth eine Zeile über das Strafgitter XS
  (`sth_evaluation.gitter_zeile`): Ausgang des geplanten Weges, P(Ziel), P(Gefahr), Regret unter den wahren Strafen 20 und 100, Wegabstand, Schwelle.
* sth_tabelle_huelle.json: je p und Block die exakte Wertkurve V*(X) bis X = 3000 für die ersten 100 Labyrinthe (`huelle_zeile`).
* sth_tabelle_luecke.json: Zahl der Knickstellen und großen Stufen je Lücke der Hülle (`luecken_zeile`), je p und Block die ersten 20 Labyrinthe.
* sth_tabelle_weiter.json: nicht absorbierende Gefahr, Block 5000, 200 Labyrinthe, erwartete Zahl der Gefahr-Eintritte (`weiter_zeile`).

Die Tests rechnen Stichproben dieser Zeilen mit denselben Funktionen nach. Ein Prozess, BLAS auf einem Thread."""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import sth_constants as C  # noqa: E402
import sth_evaluation as Ev  # noqa: E402


def schreibe(name, daten):
    (ROOT / name).write_text(json.dumps(daten, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


def meta(zusatz):
    return {"gamma": C.GAMMA, "schritt": C.SCHRITT, "ziel": C.ZIEL, "raster": C.RASTER, "gefahr_anteil": C.GEFAHR_ANTEIL, "wand_anteil": C.WAND_ANTEIL, "xs": list(C.XS),
            "blocks": list(C.BLOCKS), **zusatz}


def gitter():
    t0 = time.time()
    daten = {"meta": meta({"n_pro_block": C.N_PRO_BLOCK, "rutschen": "quer"}), "zeilen": {}}
    for p in C.P_WERTE:
        daten["zeilen"][str(p)] = {str(b): [Ev.gitter_zeile(b + i, p) for i in range(C.N_PRO_BLOCK)] for b in C.BLOCKS}
        print(f"gitter p = {p}: {time.time() - t0:.0f} s", flush=True)
    schreibe("sth_tabelle_gitter.json", daten)


def huelle():
    t0 = time.time()
    daten = {"meta": meta({"n_huelle": C.N_HUELLE, "xmax": C.XMAX_HUELLE, "luecke": C.HUELLE_LUECKE}), "zeilen": {}}
    for p in C.P_WERTE:
        daten["zeilen"][str(p)] = {str(b): [Ev.huelle_zeile(b + i, p) for i in range(C.N_HUELLE)] for b in C.BLOCKS}
        print(f"huelle p = {p}: {time.time() - t0:.0f} s", flush=True)
        schreibe("sth_tabelle_huelle.json", daten)


def weiter():
    t0 = time.time()
    daten = {"meta": meta({"block": C.WEITER_BLOCK, "weiter_xs": list(C.WEITER_XS), "n": C.N_PRO_BLOCK}), "zeilen": {}}
    for p in C.P_WERTE:
        daten["zeilen"][str(p)] = [Ev.weiter_zeile(C.WEITER_BLOCK + i, p) for i in range(C.N_PRO_BLOCK)]
        print(f"weiter p = {p}: {time.time() - t0:.0f} s", flush=True)
    schreibe("sth_tabelle_weiter.json", daten)


def luecke():
    t0 = time.time()
    daten = {"meta": meta({"luecken": list(C.LUECKEN), "n_je_block": C.N_LUECKE, "xmax": C.XMAX_HUELLE}), "zeilen": {}}
    for p in (0.1, 0.2):
        daten["zeilen"][str(p)] = {str(b): [Ev.luecken_zeile(b + i, p) for i in range(C.N_LUECKE)] for b in C.BLOCKS}
        print(f"luecke p = {p}: {time.time() - t0:.0f} s", flush=True)
        schreibe("sth_tabelle_luecke.json", daten)


if __name__ == "__main__":
    teil = sys.argv[1] if len(sys.argv) > 1 else "alle"
    for name, f in (("gitter", gitter), ("weiter", weiter), ("huelle", huelle), ("luecke", luecke)):
        if teil in (name, "alle"):
            f()
