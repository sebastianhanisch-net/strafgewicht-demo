"""Erweiterung des Kerns für Stück 6 (strafhoehe-demo): Wegabstand zur Gefahr, geplanter Weg, Formel der Schwelle, Maximin-Abstand, Mini-Welt.
Der Kern (kern/rw_*.py) bleibt unverändert; diese Datei benutzt ihn nur (Wunsch an den Kern: siehe PLAN-06, Abschnitt "Wünsche an den Kern")."""
from collections import deque
from dataclasses import replace

import numpy as np

import sth_loeser as L
import sth_welt as W

BIG = 10 ** 6


def gefahr_wegabstand(welt):
    """g[s] = kleinste Schrittzahl, bis der Roboter (bei gewählten, nicht abgelenkten Schritten) eine Gefahrzelle betritt; Gefahrzellen selbst 0; ohne Gefahr BIG.
    Rückwärts-Breitensuche über die Geometrie (Regale und Rand sperren)."""
    S = welt.n
    pred = [[] for _ in range(S)]
    for s in range(S):
        for d in range(4):
            t = int(welt.geometrie[s, d])
            if t != s:
                pred[t].append(s)
    g = np.full(S, BIG, dtype=np.int64)
    q = deque()
    for h in np.flatnonzero(welt.gefahr):
        g[h] = 0
        q.append(int(h))
    while q:
        x = q.popleft()
        for y in pred[x]:
            if g[y] == BIG and not welt.gefahr[y]:
                g[y] = g[x] + 1
                q.append(y)
    return g


def manhattan_gefahr(welt):
    """Manhattan-Abstand jeder Zelle zur nächsten Gefahrzelle (Regale zählen nicht; Maß der Messreihe 4)."""
    z = np.array(welt.zellen)
    gz = z[welt.gefahr]
    if len(gz) == 0:
        return np.full(welt.n, BIG)
    return np.abs(z[:, None, :] - gz[None, :, :]).sum(2).min(1)


def _bfs(welt, quelle, sperre=None, ziel=None):
    """Schrittzahl von `quelle` zu allen Zuständen über die Geometrie; `sperre` (bool, S): diese Zustände werden nicht betreten."""
    S = welt.n
    d = np.full(S, -1, dtype=np.int64)
    d[quelle] = 0
    q = deque([quelle])
    while q:
        x = q.popleft()
        for k in range(4):
            y = int(welt.geometrie[x, k])
            if y != x and d[y] < 0 and (sperre is None or not sperre[y]):
                d[y] = d[x] + 1
                q.append(y)
    return d


def sicher_laenge(welt):
    """n: Länge des kürzesten Weges Start -> Ziel, der keine Gefahrzelle betritt (-1 wenn es keinen gibt)."""
    return int(_bfs(welt, welt.start, sperre=welt.gefahr)[welt.ziel])


def gefahr_entfernungen(welt):
    """Liste der Schrittzahlen m_h vom Start bis zum Betreten der Gefahrzelle h, auf Wegen, die keine andere Gefahrzelle betreten."""
    out = []
    for h in np.flatnonzero(welt.gefahr):
        sp = welt.gefahr.copy()
        sp[h] = False
        d = _bfs(welt, welt.start, sperre=sp)
        if d[h] > 0:
            out.append(int(d[h]))
    return out


def reihe(gamma, k):
    """sum_{j<k} gamma^j"""
    return float(k) if gamma == 1.0 else (1.0 - gamma ** k) / (1.0 - gamma)


def x_formel(welt, gamma=0.99, schritt=-1.0, ziel=10.0):
    """Schwelle X* (p = 0, absorbierende Gefahr): kleinste Strafe, ab der der sichere Weg optimal ist: max über Gefahrzellen h von
    (schritt * (sum_n - sum_m) + ... ) aufgelöst aus V_sicher = schritt*S(n) + ziel*gamma^(n-1) und V_Gefahr(h) = schritt*S(m_h) - gamma^(m_h-1) * X.
    Gibt (X*, m_min, n) zurück; X* >= 0."""
    n = sicher_laenge(welt)
    ms = gefahr_entfernungen(welt)
    v_sicher = schritt * reihe(gamma, n) + ziel * gamma ** (n - 1)
    xs = [(schritt * reihe(gamma, m) - v_sicher) / gamma ** (m - 1) for m in ms]
    return max(0.0, max(xs)), min(ms), n


def geplanter_weg(welt, pi, maximal=2000):
    """Weg, den die Politik bei gewählten (nicht abgelenkten) Schritten geht: (Zustandsliste, Ausgang 'ziel' | 'gefahr' | 'kreis')."""
    s = welt.start
    weg = [s]
    gesehen = {s}
    for _ in range(maximal):
        if welt.endzustand[s]:
            return weg, ("ziel" if s == welt.ziel else "gefahr")
        s = int(welt.bewegung[s, int(pi[s])])
        weg.append(s)
        if s in gesehen and not welt.endzustand[s]:
            return weg, "kreis"
        gesehen.add(s)
    return weg, "kreis"


def weg_abstand(welt, weg, ausgang, g, man):
    """(kleinster Wegabstand g, kleinster Manhattan-Abstand) über die Zellen des geplanten Weges; endet er in der Gefahr, ohne diese letzte Zelle."""
    z = weg[:-1] if ausgang == "gefahr" else weg
    if not z:
        return BIG, BIG
    z = np.array(z)
    return int(g[z].min()), int(man[z].min())


def maximin_abstand(welt, g):
    """Größtes k, für das ein Weg Start -> Ziel nur über Zellen mit Wegabstand g >= k führt (Start und Ziel eingeschlossen); 0 wenn schon g[Start] oder g[Ziel] = 0."""
    best = 0
    k = 1
    while True:
        sp = g < k
        if sp[welt.start] or sp[welt.ziel]:
            return best
        d = _bfs(welt, welt.start, sperre=sp)
        if d[welt.ziel] < 0:
            return best
        best = k
        k += 1
        if k > 60:
            return best


def setze_gefahr(welt, zellen, absorbierend=True):
    """Kopie der Welt mit Gefahrzellen aus der Liste (Zeile, Spalte) statt der gezogenen (für Mini-Instanzen und Tests)."""
    gef = np.zeros(welt.n, dtype=bool)
    for z in zellen:
        gef[welt.zustand(z)] = True
    end = np.zeros(welt.n, dtype=bool)
    end[welt.ziel] = True
    if absorbierend:
        end |= gef
    bew = welt.geometrie.copy()
    bew[end, :] = np.flatnonzero(end)[:, None]
    return replace(welt, gefahr=gef, gefahr_absorbierend=bool(absorbierend), endzustand=end, bewegung=bew, P=W._uebergang(bew, welt.W))


def eintritte(welt, pi):
    """Erwartete Zahl der Gefahr-Eintritte (ohne Abzinsung) bei nicht absorbierender Gefahr, exakt: lineares System nur auf den vom Start erreichbaren Zuständen
    (unerreichbare Zustände dürfen eine uneigentliche Politik haben); nan, wenn die Politik vom Start aus nicht sicher ein Ziel erreicht."""
    S = welt.n
    pm = L._politik_matrix(pi, S)
    Ppi = np.einsum("sa,sat->st", pm, welt.P)
    ein = welt.betreten(welt.gefahr)                   # (S, 4) je tatsächlicher Richtung
    r = np.einsum("sa,sa->s", pm, welt.erwartet(ein))  # erwartete Eintritte je Schritt aus s bei gewählter Aktion
    gesehen = np.zeros(S, dtype=bool)
    gesehen[welt.start] = True
    q = deque([welt.start])
    while q:
        x = q.popleft()
        if welt.endzustand[x]:
            continue
        for y in np.flatnonzero(Ppi[x] > 1e-15):
            if not gesehen[y]:
                gesehen[y] = True
                q.append(int(y))
    idx = np.flatnonzero(gesehen & ~welt.endzustand)
    M = np.eye(len(idx)) - Ppi[np.ix_(idx, idx)]
    try:
        v = np.linalg.solve(M, r[idx])
        bes = np.linalg.solve(M, np.ones(len(idx)))
    except np.linalg.LinAlgError:
        return float("nan")
    if not np.all(np.isfinite(bes)) or bes.min() < -1e-7 or bes.max() > 1e9:
        return float("nan")
    return float(v[list(idx).index(welt.start)])


def gefaehrdete_schritte(welt, weg, pi):
    """Zahl der Schritte (Zelle, gewählte Aktion) des geplanten Weges, bei denen eine Ablenkung (Rutschen) direkt in eine Gefahrzelle führen kann (Erstordnungs-Risiko)."""
    n = 0
    for s in weg[:-1]:
        if welt.endzustand[s]:
            break
        a = int(pi[s])
        for d in range(4):
            t = int(welt.geometrie[s, d])
            if d != a and welt.W[a, d] > 0 and t != s and welt.gefahr[t]:
                n += 1
                break
    return n
