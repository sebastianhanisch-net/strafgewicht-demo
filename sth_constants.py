"""Feste Annahmen, Reglergrenzen, Voreinstellungen und Farben der Demo „Wie hoch muss die Strafe sein?“ (strafgewicht-demo, Präfix sth_)."""

# --- Das Vehikel (feste Annahmen; alle Zahlen der Demo gelten nur dafür) -------------------------------------------------------------------------
RASTER = 10               # 10 x 10 Zellen
WAND_ANTEIL = 0.22        # Regale auf etwa 22 % der Zellen
GEFAHR_ANTEIL = 0.05      # Gefahrzellen: 5 % der vom Start erreichbaren Zellen (ohne Start und Ziel), das Ziel bleibt ohne Gefahr erreichbar
GAMMA = 0.99
SCHRITT = -1.0            # Belohnung je Schritt (auch der Schritt ins Ziel)
ZIEL = 10.0               # Zusatz beim Betreten des Ziels (netto +9 mit dem Schrittabzug)
GEFAHR_SEED_VERSATZ = 777  # Gefahr-Seed = Labyrinth-Seed + 777 (so zieht `neue_welt` ihn)

# --- Regler -------------------------------------------------------------------------------------------------------------------------------------
# Strafgitter der Messung; der Regler zeigt nur bis 100, die höheren Werte stehen hinter dem Schalter in den weiteren Einstellungen (Wartetrick).
XS = (0, 0.5, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80, 100, 150, 200, 300, 500, 1000)
X_REGLER = tuple(x for x in XS if x <= 100)
X_GRENZE_NORMAL = 100
P_WERTE = (0.0, 0.1, 0.2)
XW_WERTE = (20, 100)          # wahre Strafe für den Regret
SEED_MIN, SEED_MAX = 0, 99999
DEFAULT_X, DEFAULT_P, DEFAULT_SEED, DEFAULT_XW = 2, 0.0, 5000, 100

# --- Messung (vorgerechnete Tabellen und ihre Stichproben) ---------------------------------------------------------------------------------------
BLOCKS = (5000, 8000)      # Labyrinth-Seeds 5000..5199 und 8000..8199
N_PRO_BLOCK = 200
N_HUELLE = 100             # Labyrinthe je Block für die exakte Wertkurve (Hülle): Seeds block..block+99
XMAX_HUELLE = 3000.0
HUELLE_LUECKE = 1e-7       # ein Knick zählt, wenn V*(X') die Gerade um mehr als diesen Betrag übersteigt
STUFE_GROSS = 0.01         # „große Stufe“: P(Gefahr) fällt um mindestens so viel
STUFE_WINZIG = 0.001       # „winzige Stufe“: P(Gefahr) fällt um weniger als das
SCHWELLE_ZIEL = 0.5        # „das Ziel wird erreicht“ heißt P(Ziel) > 0,5
BESUCH_SCHWELLE = 0.01     # Besuchsmaß: Zellen mit erwarteter Besuchszahl >= 0,01 (400 Schritte)
BESUCH_X = 20
WEITER_XS = (0, 1, 3, 5, 20, 100, 1000)     # Gitter der Messung „Roboter läuft nach der Gefahr weiter“
WEITER_BLOCK = 5000
UNEIGENTLICH_X = 1000

# --- Voreinstellungen: die Seeds sind an die Labyrinth-Erzeugung (Kern-Kopie sth_welt.py) gebunden -----------------------------------------------------
# x: Strafe, p: Rutschen, seed: Labyrinth, xw: wahre Strafe, hoch: Strafen über 100 freischalten, weiter: Roboter läuft nach der Gefahr weiter
PRESETS = {
    "Strafe knapp zu klein": dict(x=2, p=0.0, seed=5000, xw=100, hoch=False, weiter=False),
    "Gefahr zwei Schritte vom Start": dict(x=5, p=0.0, seed=5003, xw=100, hoch=False, weiter=False),
    "Keine Strafe nötig": dict(x=0, p=0.0, seed=5005, xw=100, hoch=False, weiter=False),
    "Schwelle über 10": dict(x=10, p=0.0, seed=5080, xw=100, hoch=False, weiter=False),
    "Rutschen: Umweg für Abstand": dict(x=20, p=0.1, seed=8012, xw=100, hoch=False, weiter=False),
    "Zu viel Strafe: Wartetrick": dict(x=1000, p=0.1, seed=8000, xw=100, hoch=True, weiter=False),
    "Roboter läuft weiter": dict(x=1, p=0.1, seed=5000, xw=100, hoch=False, weiter=True),
}
PRESET_HELP = {
    "Strafe knapp zu klein": "Ohne Rutschen, Strafe 2 bei Schwelle 2,38: der Roboter läuft in die Gefahrzelle und beendet dort den Lauf, statt den längeren sicheren Weg zum Ziel zu nehmen.",
    "Gefahr zwei Schritte vom Start": "Die Gefahrzelle liegt nur zwei Schritte vom Start entfernt: der Umweg kostet viel, die Schwelle ist hoch (6,19).",
    "Keine Strafe nötig": "Die nächste Gefahrzelle liegt so weit weg, dass der sichere Weg auch ohne Strafe der bessere ist (Schwelle 0).",
    "Schwelle über 10": "Eine Gefahrzelle direkt neben dem Start: auch die Strafe 10, so hoch wie die Zielbelohnung, genügt nicht.",
    "Rutschen: Umweg für Abstand": "Mit Rutschen (p = 0,1) hält der Weg bei Strafe 20 nur einen Schritt Abstand; erst bei 100 nimmt er einen Umweg mit Abstand 2.",
    "Zu viel Strafe: Wartetrick": "Strafe 1000 bei Rutschen p = 0,1: der Weg kreist, der Roboter wartet an einer Wand oder pendelt, bis ihn ein Rutscher weiterträgt.",
    "Roboter läuft weiter": "Die Gefahrzelle beendet den Lauf nicht, sie kostet nur die Strafe: der Roboter kann hineinrutschen und trotzdem weiterlaufen. Gezählt werden die Eintritte.",
}

# --- Farben ---------------------------------------------------------------------------------------------------------------------------------------
FARBE_WAND = "#4b5563"
FARBE_GEFAHR = "#d62728"
FARBE_ZIEL = "#2ca02c"
FARBE_START = "#1f77b4"
FARBE_WEG = "#111827"
FARBE_FREI = "#f3f4f6"
FARBE_AUSGANG = {"ziel": "#2ca02c", "gefahr": "#d62728", "kreis": "#ff7f0e"}
FARBE_LINIE = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd")
AUSGANG_NAMEN = {"ziel": "Ziel", "gefahr": "Gefahr", "kreis": "kreist"}

# Lücken der Hülle für die Messung „Wie hängt die Knickzahl an der Lücke?“ (Labyrinthe je Block: die ersten N_LUECKE)
LUECKEN = (1e-3, 1e-5, 1e-7, 1e-9)
N_LUECKE = 20
