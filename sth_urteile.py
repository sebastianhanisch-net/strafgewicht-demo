"""Verdikt- und Hinweistexte der App. Jede Zahl darin kommt aus dem gezeigten Labyrinth oder aus den vorgerechneten Tabellen (Messung, nicht Behauptung)."""

import numpy as np

import sth_constants as C
import sth_erweiterung as E
import sth_evaluation as Ev
import sth_tabelle as T


def zahl(x, nachkomma=2):
    """Deutsche Schreibweise mit Dezimalkomma; ganze Zahlen ab 1000 mit Leerzeichen als Tausendertrenner."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    s = f"{x:,.{nachkomma}f}".replace(",", " ").replace(".", ",")
    return s


def prozent(x, nachkomma=1):
    return f"{zahl(100 * x, nachkomma)} %"


def schritte(n):
    """„1 Schritt“, „6 Schritte“."""
    return f"{n} Schritt" if n == 1 else f"{n} Schritte"


PG_NULL = 0.0005     # unter dieser P(Gefahr) zeigt die App „0,000“; dort sagt der Text „praktisch nie“ und nicht „doch in der Gefahr“


def kreis_satz(w, a):
    """Wie der kreisende Weg aussieht (Wand des Rasters, Regal oder Hin-und-her-Pendeln), je nach `Ev.kreis_art`."""
    return {"rand": "der Roboter bleibt an der Wand des Rasters stehen", "regal": "der Roboter bleibt an einem Regal stehen",
            "pendeln": "der Roboter pendelt zwischen mehreren Zellen hin und her"}.get(Ev.kreis_art(w, a), "der Roboter bleibt stehen oder pendelt")


def schwelle_formel(w):
    """Für p = 0 und absorbierende Gefahr: (X*, m, n, V_sicher, (V_gefahr(0), Steigung)). V_gefahr(X) = −S_m − γ^(m−1)·X mit S_m = Σ_{j<m} γ^j (Schrittabzug 1)."""
    xs, m, n = E.x_formel(w, C.GAMMA)
    v_sicher = C.SCHRITT * E.reihe(C.GAMMA, n) + C.ZIEL * C.GAMMA ** (n - 1)
    v0 = C.SCHRITT * E.reihe(C.GAMMA, m)
    return xs, m, n, v_sicher, (v0, -(C.GAMMA ** (m - 1)))


def verdikt_weg(w, a, X):
    """(Art, Text) für das gezeigte Labyrinth bei der Strafe X: wohin führt der geplante Weg?"""
    if not w.gefahr_absorbierend:
        durch = bool(w.gefahr[list(a.weg)].any())
        if a.ausgang == "kreis":
            return "warning", f"Der geplante Weg **kreist**: {kreis_satz(w, a)}, statt zum Ziel zu gehen (Wartetrick)."
        if np.isnan(a.eintritte):
            return "info", ("Die beste Politik erreicht das Ziel vom Start aus **nicht sicher**: der Roboter bleibt mit positiver Wahrscheinlichkeit hängen. "
                            "Die erwartete Zahl der Gefahr-Eintritte ist dann nicht definiert.")
        if durch:
            return "info", (f"Der geplante Weg geht **durch eine Gefahrzelle** und erreicht das Ziel: Abkürzen kostet hier die Strafe {zahl(X, 1)} je Betreten und lohnt sich. "
                            f"Erwartete Zahl der Gefahr-Eintritte: {zahl(a.eintritte, 3)}.")
        return "success", f"Der geplante Weg **umgeht** alle Gefahrzellen und erreicht das Ziel. Erwartete Zahl der Gefahr-Eintritte (mit Rutschen): {zahl(a.eintritte, 3)}."
    if w.p == 0:
        xs, m, n, _, _ = schwelle_formel(w)
        if a.ausgang == "kreis":
            return "warning", f"Der geplante Weg **kreist**: {kreis_satz(w, a)}, statt zum Ziel zu gehen (Wartetrick)."
        if a.ausgang == "gefahr":
            return "warning", (f"Die Strafe {zahl(X, 1)} liegt **unter der Schwelle X\\* = {zahl(xs)}**: der Roboter läuft in die Gefahrzelle und beendet dort den Lauf ({schritte(m)} bis dorthin, "
                               f"der sichere Weg zum Ziel hat {schritte(n)}).")
        if xs == 0:
            return "success", f"**Keine Strafe nötig:** die Gefahrzelle liegt {schritte(m)} entfernt, der sichere Weg ({schritte(n)}) ist schon ohne Strafe der bessere (Schwelle X\\* = 0)."
        return "success", (f"Die Strafe {zahl(X, 1)} liegt **über der Schwelle X\\* = {zahl(xs)}**: der Roboter nimmt den sicheren Weg ({schritte(n)}). "
                           "Mehr Strafe ändert den Weg nicht mehr.")
    if a.ausgang == "gefahr":
        return "warning", (f"Der geplante Weg endet **in der Gefahr**, dort endet auch der Lauf. Mit Rutschen p = {zahl(w.p, 1)} erreicht der Roboter das Ziel mit Wahrscheinlichkeit P(Ziel) = {zahl(a.pz, 3)} "
                           f"und endet mit P(Gefahr) = {zahl(a.pg, 3)} in der Gefahr.")
    if a.ausgang == "kreis":
        return "warning", (f"Der geplante Weg **kreist**: {kreis_satz(w, a)} und wartet, bis ihn ein Rutscher weiterträgt (Wartetrick). Er erreicht das Ziel trotzdem mit P(Ziel) = {zahl(a.pz, 3)}, "
                           f"die Gefahr mit P(Gefahr) = {zahl(a.pg, 3)}.")
    if a.pg < PG_NULL:
        return "info", (f"Der geplante Weg erreicht das Ziel, und mit Rutschen p = {zahl(w.p, 1)} endet der Roboter **praktisch nie in der Gefahr** (P(Gefahr) unter {zahl(PG_NULL, 4)}; "
                        f"P(Ziel) = {zahl(a.pz, 3)}). Kleinster Abstand des Weges zur Gefahr: {a.wegabstand} Schritt(e) auf dem Weg, Manhattan-Abstand {a.manhattan}.")
    return "info", (f"Der geplante Weg erreicht das Ziel, aber mit Rutschen p = {zahl(w.p, 1)} endet der Roboter mit Wahrscheinlichkeit **P(Gefahr) = {zahl(a.pg, 3)}** doch in der Gefahr "
                    f"(P(Ziel) = {zahl(a.pz, 3)}). Kleinster Abstand des Weges zur Gefahr: {a.wegabstand} Schritt(e) auf dem Weg, Manhattan-Abstand {a.manhattan}.")


def verdikt_schwelle(w, segs, X):
    """(Art, Text) für Bild 2: Schwelle bei p = 0, Treppe bei p > 0."""
    k = Ev.treppe_kennzahlen(segs)
    if w.p == 0:
        xs, m, n, _, _ = schwelle_formel(w)
        if xs == 0:
            return "success", f"Die Wertkurve hat **keinen Knick**: schon bei Strafe 0 ist der sichere Weg ({schritte(n)}) besser als der Weg in die Gefahr ({schritte(m)})."
        return "info", (f"**Ein Knick bei X\\* = {zahl(xs)}:** darunter ist der Weg in die Gefahr der beste, darüber der sichere Weg. Die Schwelle steigt mit dem sicheren Weg ({schritte(n)}) "
                        f"und sinkt mit dem Abstand der Gefahr ({schritte(m)}).")
    if k["knicke"] == 0:
        return "info", "Die Wertkurve hat in diesem Labyrinth **keinen Knick** bis X = 3000: die Politik ändert sich nie."
    anteil = f"; die größte Stufe trägt {prozent(k['haupt_anteil'], 0)} des gesamten Abfalls von P(Gefahr)" if np.isfinite(k["haupt_anteil"]) else ""
    return "info", (f"**{k['knicke']} Knickstellen** bis X = 3000 (Politikwechsel, Lücke {C.HUELLE_LUECKE:g}): {k['gross']} große Stufen (P(Gefahr) fällt um mindestens {zahl(C.STUFE_GROSS, 2)}) "
                    f"und {k['winzig']} winzige (weniger als {zahl(C.STUFE_WINZIG, 3)}){anteil}. Letzte Knickstelle bei X = {zahl(k['x_letzte'], 1)}.")


def verdikt_verteilung(p, X):
    """(Art, Text) für Bild 3: was die Tabelle über alle 400 Labyrinthe bei dieser Strafe und diesem p sagt."""
    d = T.gitter(p)
    an = T.anteile(d, X)
    j = T.spalte(X)
    pg = float(d["pg"][:, j].mean())
    text = (f"Bei Strafe {zahl(X, 1)} und p = {zahl(p, 1)} endet der geplante Weg in {prozent(an['z'])} der {d['n']} Labyrinthe im Ziel, in {prozent(an['g'])} in der Gefahr "
            f"und in {prozent(an['k'])} im Kreis. Mittleres P(Gefahr) (exakt, mit Rutschen): {zahl(pg, 3)}.")
    return ("success" if an["z"] == 1.0 and p == 0 else "info"), text


def verdikt_regret(p, X, xw):
    """(Art, Text) für Bild 4: mittlerer Regret bei der gewählten Strafe unter der wahren Strafe xw."""
    d = T.gitter(p)
    j = T.spalte(X)
    r = d["r20" if xw == 20 else "r100"][:, j]
    return "info", (f"Wenn die Gefahr wirklich {zahl(xw, 0)} kostet und der Roboter mit der Strafe {zahl(X, 1)} plant (p = {zahl(p, 1)}), ist der Regret im Mittel über {d['n']} Labyrinthe "
                    f"{zahl(float(r.mean()), 3)} Schritt-Einheiten; in {prozent(float(np.mean(r <= 0.1)), 1)} der Labyrinthe höchstens 0,1.")
