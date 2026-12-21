# Wie hoch muss die Strafe sein? – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-strafgewicht-demo.streamlit.app/)** · [GitHub](https://github.com/sebastianhanisch-net/strafgewicht-demo)

*Hinweis: Die Live- und die GitHub-Adresse stehen schon vor dem Anlegen und Deployen hier; bis dahin führen sie ins Leere.*

Sechstes Stück der Reihe „Reward Design: Die Belohnung ist die Stellschraube“ in der „Konzepte“-Linie der Website „Sebastian Hanisch – Operations Research und Machine Learning“.
Das Vehikel ist ein Lagerroboter im Labyrinth; die Demo steht für sich. Verwandt: [Value Iteration](https://sebastianhanisch-value-iteration-demo.streamlit.app/) (dieselbe exakte Lösung),
[Hart gegen weich](https://sebastianhanisch-hart-gegen-weich-demo.streamlit.app/) (eine Strafe auf einer Zeitsumme), [Bandit mit Budget](https://sebastianhanisch-bandit-budget-demo.streamlit.app/) und
[Goodhart-Kurve](https://sebastianhanisch-goodhart-kurve-demo.streamlit.app/). Das folgende Stück „Strafe oder Grenze“ (`strafe-oder-grenze-demo`) stellt die harte Grenze der Strafe gegenüber.

## Warum dieses Problem

Gefahr steht in der Praxis selten als Verbot im Modell, sondern als **Strafe** in der Belohnung. Dann ist die Strafhöhe eine Stellschraube, und zwei Ratschläge stehen im Raum: „macht sie hoch genug“ und „mehr ist sicherer“.
Die Demo fragt, wie hoch „hoch genug“ ist, ob es darüber noch etwas bringt und ob zu viel schaden kann. Sie rechnet exakt (kein Lernverfahren), damit man sieht, was die Belohnung **bestellt**, und nicht, was ein Verfahren zufällig findet.

## Modell

* **Welt:** Raster 10 × 10 mit Regalen (22 %) und 5 % Gefahrzellen; Start unten links, Ziel oben rechts, das Ziel ist ohne Gefahrzelle erreichbar. Aktionen Norden, Osten, Süden, Westen.
* **Belohnung:** −1 je Schritt, +10 beim Betreten des Ziels, −*X* beim Betreten einer Gefahrzelle; Ziel und Gefahr beenden den Lauf (Regler „Roboter läuft nach der Gefahr weiter“: Gefahr beendet den Lauf nicht). Abzinsung γ = 0,99.
* **Rutschen** *p* ∈ {0; 0,1; 0,2}: mit Wahrscheinlichkeit *p* wird der Roboter quer zur gewählten Richtung abgelenkt (je *p*/2 nach links und rechts), nie rückwärts.
* **Der Roboter plant optimal** (Politik-Iteration, bei Gleichstand der kleinste Aktionsindex). P(Ziel) und P(Gefahr) werden exakt über die Absorptionswahrscheinlichkeiten berechnet.
* **Labyrinthe:** Zufalls-Seeds 5000 bis 5199 (Block A) und 8000 bis 8199 (Block B), die Gefahrzellen entstehen aus dem Zufalls-Seed + 777. Die Hüllen der Wertkurve sind für die ersten 100 Labyrinthe je Block gerechnet.

## Methodik

* Zufallsquelle SplitMix64, zählerbasiert und vektorisiert; die Labyrinth-Erzeugung ist eine **wortgleiche Kopie** des gemeinsamen Kerns der Reihe (`sth_rng.py`, `sth_welt.py`, `sth_loeser.py`, `sth_erweiterung.py`); `tests/test_kern_kopie.py` prüft Prüfsummen und die Labyrinthe der Voreinstellungen.
* **Schwelle ohne Rutschen** (eigene Herleitung, keine Fundstelle; sie hängt nur an der Differenz *k* = *n* − *m*, es gilt *X*\* = max(0, γ *S*ₖ − 10 γᵏ)): *X*\* = max(0, (*S*ₙ − 10 γⁿ⁻¹ − *S*ₘ) / γᵐ⁻¹) mit *S*ₖ = Σⱼ<ₖ γʲ, *n* = Länge des kürzesten sicheren Weges, *m* = Schritte bis zur nächsten Gefahrzelle.
* **Wertkurve** *V*\*(*X*) = max über Politiken von *V*π(0) − *D*G(π) *X*: Maximum von Geraden, also konvex und stückweise linear; *D*G ist die **abgezinste** Gefahrwahrscheinlichkeit. Die Knickstellen werden per Bisektion gesucht; ein Knick zählt, wenn die Kurve die Gerade um mehr als 1e-7 übersteigt (die Zahl der Knicke hängt an dieser Lücke; die Kurve wird bis *X* = 3000 gerechnet).
* **Regret** unter der wahren Strafe *X*w ∈ {20, 100}: Wert der besten Politik für *X*w minus Wert der bei *X* optimalen Politik, bewertet mit *X*w.
* **Tabellen** (`tools/sth_tabellen.py`): 400 Labyrinthe je *p* über das Strafgitter 0 bis 1000 (25 Werte), Hüllen bis 3000 für 100 Labyrinthe je Block und *p*, der Weiterlauf für Block A.
* **Wegabstand:** kleinste Zahl von Schritten bis zur nächsten Gefahrzelle über die Zellen des geplanten Weges. **Maximin-Wegabstand** *D*max: der größte Abstand, den ein Weg vom Start zum Ziel durchgehend halten kann (Geometrie, nicht Strafe).

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen beziehen sich auf dieses Vehikel (10 × 10, 5 % Gefahr, Schritt −1, Ziel +10, γ = 0,99, Rutschen nur `quer`); `tests/test_claims.py` rechnet jede Zahl mit denselben Funktionen wie die App neu.

### Ohne Rutschen gibt es eine Schwelle, und man kann sie ausrechnen

* **Die Formel gilt nur für:** absorbierende Gefahr, *p* = 0, Schritt −1, Ziel +10, γ ≤ 1. Es zählt **nur die nächste** Gefahrzelle, nicht ihre Zahl. Sie stimmt in 400 von 400 Labyrinthen mit der Bisektion überein (größte Abweichung unter 1e-5).
* **Wie hoch ist die Schwelle?** *X*\* hat den Median 3,35 und das 90. Perzentil 7,12; das Maximum ist 10,74 (Block A) bzw. 16,74 (Block B). Zahl der Labyrinthe mit *X*\* ≤ 2 / 5 / 10 / 20: 136 / 279 / 397 / 400 von 400.
* **Darüber ändert mehr Strafe nichts:** der geplante Weg bei *X*\* + 0,001, + 1, + 10, + 50 und bei 1000 ist gleich in 200 von 200 Labyrinthen (Block A).
* **Mittleres P(Ziel) bei *X* = 2 / 5 / 10 / 20 / 50 / 100 (400 Labyrinthe):** *p* = 0: 0,340 / 0,698 / 0,993 / 1,000 / 1,000 / 1,000; *p* = 0,1: 0,237 / 0,490 / 0,921 / 0,949 / 0,962 / 0,964; *p* = 0,2: 0,120 / 0,301 / 0,693 / 0,893 / 0,922 / 0,966.
* **Handbeispiel:** Raster 8 × 8, eine Gefahrzelle zwei Schritte vom Start: *X*\* = 2 für γ = 1 und 2,384049 für γ = 0,99 (`tests/test_algorithm.py`).

### Mit Rutschen gibt es keine Schwelle, sondern eine Treppe

* **Die Strafe sättigt nicht bei 10:** mittleres P(Gefahr) bei *X* = 10 / 20 / 50 / 100: *p* = 0,1: 0,079 / 0,051 / 0,038 / 0,036; *p* = 0,2: 0,307 / 0,107 / 0,078 / 0,034.
* **Knickstellen** der exakten Wertkurve bis *X* = 3000 (Lücke 1e-7, je 100 Labyrinthe): bei *p* = 0 höchstens einer (200 von 200 Labyrinthen); Median 13,5 (Block A) bzw. 16 (Block B) bei *p* = 0,1 und 17 bzw. 19 bei *p* = 0,2; Spannweite 4 bis 54.
* **Viele Stufen, eine trägt den größten Teil:** Von allen Stufen sind 25,5 / 25,3 % (*p* = 0,1) bzw. 36,0 / 36,7 % (*p* = 0,2) groß (Abfall von P(Gefahr) mindestens 0,01) und 48,0 / 46,8 % bzw. 38,6 / 38,8 % winzig (unter 0,001), Block A / B. Median der großen Stufen (P(Gefahr) fällt um mindestens 0,01) 4 / 4 bei *p* = 0,1 und 7 / 7 bei *p* = 0,2 (Block A / B), der winzigen (unter 0,001) 6 / 7 bzw. 7 / 6. Die größte Stufe trägt im Median 80 / 78 % (*p* = 0,1) bzw. 62 / 57 % (*p* = 0,2) des gesamten Abfalls von P(Gefahr).
* **Letzte Knickstelle** (danach ändert sich die Politik bis 3000 nicht mehr): Median 307 / 312,7 bei *p* = 0,1 und 86,8 / 87,5 bei *p* = 0,2; nur 17 / 21 % (*p* = 0,1) bzw. 59 / 63 % (*p* = 0,2) der Labyrinthe haben sie bei *X* ≤ 100.
* **Handbeispiel:** Raster 2 × 3, *p* = 0,2, γ = 1: genau zwei Knickstellen bei 11105/128 ≈ 86,76 und 1525/16 ≈ 95,31 (`tests/test_algorithm.py`, `tests/test_oracle_strafhoehe.py`).

### Zu viel Strafe schadet (Wartetrick)

* Bei sehr hoher Strafe bleibt der Roboter an einer Wand (Rand des Rasters oder Regal) stehen oder pendelt zwischen Zellen und **wartet**, bis ihn ein Rutscher weiterträgt. Der geplante Weg kreist dann. Bei *X* = 1000 kreist er in 184 (*p* = 0,1) bzw. 189 (*p* = 0,2) von 400 Labyrinthen, bei *X* = 100 und *p* = 0,2 in 135, bei *p* = 0 in keinem (bei *p* = 0,1 und *X* = 100 ebenfalls in keinem). Von den kreisenden Wegen bei *X* = 1000 bleiben bei *p* = 0,1 / 0,2 77 / 77 an der Wand des Rasters und 47 / 50 an einem Regal stehen, 60 / 62 pendeln zwischen Zellen.
* **Ziel-Aufgabe:** bei *X* = 1000 erreicht der Roboter das Ziel mit höchstens der halben Wahrscheinlichkeit in 6 (*p* = 0,1) bzw. 11 (*p* = 0,2) von 400 Labyrinthen, bei *p* = 0 in keinem.
* In der exakten Wertkurve beginnt der Wartetrick (Weg kreist, P(Ziel) über 0,5) im Median unter den Labyrinthen, die ihn bis 3000 haben, bei *X* = 314,3 / 325,7 (*p* = 0,1; in 56 / 46 von 100 Labyrinthen bis 3000) bzw. 90,4 / 86,5 (*p* = 0,2; in 56 / 48 von 100). Über alle 100 Labyrinthe gerechnet (ohne Wartetrick bis 3000 zählt als später) liegt das untere Viertel bei 305,6 / 330,3 (*p* = 0,1) bzw. 87,8 / 86,8 (*p* = 0,2).
* In den Labyrinthen mit Wartetrick hat das letzte Segment davor (Ziel ohne Kreisen) im Mittel noch P(Gefahr) = 0,073 / 0,072 (*p* = 0,1) bzw. 0,153 / 0,147 (*p* = 0,2): die „beste“ Strafe vor dem Wartetrick ist nicht gefahrlos.

### Wenn die wahre Strafe anders ist (Regret)

* *p* = 0,1, Block A, wahre Strafe 100, mittlerer Regret bei *X* = 10 / 20 / 50 / 100 / 1000: 3,298 / 0,665 / 0,060 / 0,000 / 9,624. Bei wahrer Strafe 20: 0,243 / 0,000 / 0,201 / 0,306 / 12,732.
* **Zu wenig Strafe ist teuer, mäßig zu viel kostet wenig, weit zu viel ist wieder teuer** (Wartetrick-Bereich). Bei *p* = 0 und den wahren Strafen 20 und 100 reicht jede Strafe ab *X*\* (der Regret ist dort 0).
* „Regret höchstens 0,1 spätestens ab *X*“ (kleinster Gitterwert, ab dem der Regret für alle größeren Gitterwerte **bis zur wahren Strafe** höchstens 0,1 beträgt; Median / 90. Perzentil / Maximum der Gitterwerte, 400 Labyrinthe): wahre Strafe 20: *p* = 0: 4 / 8 / 20, *p* = 0,1: 8 / 10 / 15, *p* = 0,2: 10 / 15 / 20; wahre Strafe 100: *p* = 0: 4 / 8 / 20, *p* = 0,1: 50 / 50 / 100, *p* = 0,2: 40 / 100 / 100. Gemessen sind nur die wahren Strafen 20 und 100.

### Der Abstand zur Gefahr bleibt klein, aber nicht allein wegen der Strafe

* **Geplanter Weg** (Block A / B), Abstand höchstens 1 bei *X* = 20: *p* = 0: 83,5 / 85,0 %; *p* = 0,1: 76,0 / 71,0 %; *p* = 0,2: 74,5 / 68,0 %.
* **Geometrie:** der Maximin-Wegabstand ist höchstens 1 in 64 % (Block A) bzw. 56 % (Block B) der Labyrinthe: dort kann der Roboter gar nicht weiter weg bleiben.
* **Unter den 160 von 400 Labyrinthen mit *D*max ≥ 2** hat der geplante Weg bei *X* = 20 / 50 / 100 den Abstand mindestens 2 in 63 / 63 / 63 (*p* = 0), 106 / 123 / 123 (*p* = 0,1) und 115 / 123 / 124 (*p* = 0,2) von 160.
* **Zerlegung für *p* = 0,1, *X* = 100** (direkt je Labyrinth gezählt): Abstand mindestens 2 in 123 von 400, Abstand höchstens 1 in 277; davon 240 wegen der Geometrie (*D*max ≤ 1) und 37 wegen des Preises (der Umweg lohnt nicht).
* **Zwei verschiedene Maße:** das Besuchsmaß (Zellen, die der Roboter **mit Rutschen** mit erwarteter Besuchszahl ≥ 0,01 betritt, Abstand höchstens 1 bei *X* = 20) ist 95,0 / 93,0 % bei *p* = 0,1 und 97,5 / 98,0 % bei *p* = 0,2. Es beantwortet „gerät der Roboter mit Rutschen in die Nähe?“, der geplante Weg „wie nah liegt der gewählte Weg?“. Das Besuchsmaß hängt an seiner Schwelle: bei Besuchszahl ≥ 0,01 / 0,05 / 0,10 sind es 95,0 / 93,5 / 83,0 % (*p* = 0,1, Block A) und 97,5 / 93,5 / 91,5 % (*p* = 0,2, Block A).
* **Bei *p* = 0 hängt das Maß an der Gleichstandsregel:** unter gleich guten Wegen gewählt wird der kleinste (so rechnet die App) bzw. der größte Aktionsindex; Abstand höchstens 1 bei *X* = 20 in 83,5 % bzw. 88,0 % (Block A) und 85,0 % bzw. 83,5 % (Block B). Die Zahl hängt also am Tie-Break.

### Wenn der Roboter nach der Gefahr weiterläuft (Block A, 200 Labyrinthe)

* Erwartete Zahl der Gefahr-Eintritte (ohne Abzinsung) bei *X* = 0 / 1 / 3 / 5 / 20 / 100 / 1000: *p* = 0: 0,685 / 0,060 / 0,005 / 0,000 / 0,000 / 0,000 / 0,000; *p* = 0,1: 0,848 / 0,165 / 0,073 / 0,058 / 0,054 / 0,040 / 0,001; *p* = 0,2: 0,931 / 0,313 / 0,182 / 0,148 / 0,117 / 0,038 / 0,000.
* Bei *X* = 100 erreicht die beste Politik das Ziel vom Start aus nicht sicher in 0 / 7 / 3, bei *X* = 1000 in 0 / 4 / 4 von 200 Labyrinthen (*p* = 0 / 0,1 / 0,2), bei den kleineren Strafen der Tabelle in keinem. Bei *X* = 1000 erreicht die beste Politik das Ziel vom Start aus nicht sicher in 0 / 4 / 4 von 200 Labyrinthen (*p* = 0 / 0,1 / 0,2); solche Labyrinthe fehlen im jeweiligen Mittelwert.

| Zahl | Test in `tests/test_claims.py` |
|---|---|
| Schwelle, Anteile, Maximum | `test_schwelle_ohne_rutschen`, `test_formel_gleich_bisektion`, `test_ueber_der_schwelle_aendert_sich_der_weg_nicht` |
| P(Ziel), P(Gefahr) | `test_mittleres_p_ziel_und_p_gefahr` |
| Knickstellen, Stufen, letzte Knickstelle, Lücke | `test_treppe_knickstellen_und_stufen`, `test_letzte_knickstelle`, `test_knickzahl_haengt_an_der_luecke`, `test_formel_haengt_nur_an_n_minus_m` |
| Wartetrick, Ziel-Aufgabe | `test_wartetrick_in_den_tabellen`, `test_wartetrick_in_der_huelle`, `test_kreisende_wege_nach_art`, `test_streuung_zwischen_den_bloecken` |
| Regret | `test_regret_mittel`, `test_regret_spaetestens_ab` |
| Abstand, Geometrie, Besuchsmaß, Tie-Break | `test_abstand_des_geplanten_weges`, `test_abstand_unter_geometrie`, `test_zerlegung`, `test_besuchsmass`, `test_besuchsmass_haengt_an_der_schwelle`, `test_gleichstandsregel` |
| Weiterlauf | `test_weiterlauf_tabelle` |

## Ehrliche Grenzen

* **Ein Vehikel:** 10 × 10, 22 % Regale, 5 % Gefahrzellen, γ = 0,99, Schritt −1, Ziel +10, Rutschen nur `quer`; 400 Labyrinthe je *p* (Hüllen 100 je Block). Für andere Rastergrößen, Gefahrdichten und Abzinsungen ist in dieser Demo **nichts gemessen**.
* **Die Formel** gilt für absorbierende Gefahr, *p* = 0 und die genannte Belohnung; mit Rutschen gibt es keine.
* **Die wahre Strafe** ist nur mit 20 und 100 getestet; das Strafgitter reicht bis 1000, die Hülle bis 3000.
* **Der Abstand** ist ein Maß für den **geplanten** (wahrscheinlichsten) Weg, nicht für alle Läufe; das Besuchsmaß misst etwas anderes und liegt höher.
* **Der Weiterlauf** ist nur für Block A gemessen und nur für die Erwartung der Eintritte; die Schwellen-Aussagen gelten dort nicht.
* **Die Knickzahl hängt an der Lücke der Hülle** (Demo: 1e-7): Median der Knickstellen bei Lücke 1e-3 / 1e-5 / 1e-7 / 1e-9 (je 20 Labyrinthe je Block): *p* = 0,1: 9 / 11,5 / 13 / 13,5 (Block A) und 9,5 / 13,5 / 15,5 / 17,5 (Block B); *p* = 0,2: 11,5 / 14,5 / 15 / 15 und 11,5 / 17 / 20 / 20. Auch Anteile winziger Stufen und die Lage der Knickstellen sind nur auf die Lücke genau (Beispiel Zufalls-Seed 5099, *p* = 0,1: letzte Knickstelle bei Lücke 1e-3 / 1e-5 / 1e-7 / 1e-9 bei 9,0 / 885,1 / 496,1 / 491,6). Stabiler ist die Zahl der großen Stufen: Median 4 bzw. 7 bei jeder Lücke; sie ändert sich in 16 bis 18 von 20 Labyrinthen je Block gar nicht und sonst um höchstens 1.
* **Streuung zwischen den Blöcken:** die getrennt genannten Anteile unterscheiden sich zwischen Block A und B um bis zu 8 Prozentpunkte (Maximin-Abstand höchstens 1: 64 gegen 56 %). Seltene Ereignisse sind nur Größenordnungen: die Ziel-Aufgabe bei *X* = 1000 tritt bei *p* = 0,1 in 1 / 5 und bei *p* = 0,2 in 3 / 8 von 200 Labyrinthen (Block A / B) auf. Auf anderen Labyrinthen können die Anteile anders liegen.
* **Exakt geplant, nicht gelernt:** ein lernender Roboter ist nicht untersucht; ob er den Wartetrick findet, ist offen.
* **Die Strafe ist ein Gewicht:** die harte Grenze ist ein eigenes Thema (folgendes Stück der Reihe).
* **Eigene Herleitungen:** Schwellenformel, Konvexität und Steigung der Wertkurve sind eigene Herleitungen für dieses Vehikel, keine Fundstellen.

## Quellen

* Achiam, Held, Tamar, Abbeel (2017), Constrained Policy Optimization, Experiment `8.3` (gelesen): in ihrer Umgebung führte eine feste Strafe 1 zu massiven Verletzungen, 5 zu Politiken ohne gelernte Belohnung. Nur Kontext, belegt keine Zahl hier.
* Tessler, Mankowitz, Mannor (2019), Reward Constrained Policy Optimization, Abschnitt 5.2.4 (gelesen): ein fester Strafkoeffizient verhält sich je nach Umgebung sehr unterschiedlich. Nur Kontext.
* Randløv, Alstrøm (1998), Learning to Drive a Bicycle using Reinforcement Learning and Shaping: eine positive Belohnung wog die Strafe auf. Parallele zu „Strafe zu klein gegen den Schrittabzug“, nur Kontext.

## Verifikation

Die Suite hat 344 Tests (`pytest --collect-only -q tests`), alle bestanden auf Windows mit Python 3.14; die Linux-CI läuft mit Python 3.12 und war für den ersten veröffentlichten Stand grün.

* **Handrechnung** (`tests/test_algorithm.py`): Schwelle 2 bzw. 2,384049 im 8 × 8-Raster; im 2 × 3-Raster mit exakten Brüchen (26540/5329, 721/5329, zwei Knickstellen, Wert −125/16, alle 234 eigentlichen Politiken); SplitMix64.
* **Orakel** (`tests/test_oracle_strafhoehe.py`): eine unabhängige Modellfassung, alle deterministischen Politiken durchprobiert (3 × 3 und 4 × 4), vergleicht Wertkurve und Schwelle mit der Politik-Iteration und der Formel; die Formel gegen eine unabhängige Breitensuche für 40 Labyrinthe.
* **Eigenschaften** (`tests/test_eigenschaften.py`): Plateau über der Schwelle, Konvexität, Steigung −*D*G, monotones *D*G, Regret nie negativ und 0 bei der wahren Strafe, nicht absorbierende Gefahr.
* **Zahlen der README und der App** (`tests/test_claims.py`): jede Zahl wird aus den Tabellen mit denselben Funktionen neu abgeleitet, Stichproben der Tabellen werden neu gerechnet; `tests/test_kern_kopie.py` sichert die Kern-Kopie.
* **Oberfläche:** AppTest (jeder Button, jeder Regler an Minimum und Maximum, jede Voreinstellung, beide Gefahr-Arten, teuerster Fall unter zwei Minuten), Verdikte, Voreinstellungen, Layout, Footer, Laufzeit-Importe.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `sth_constants.py` | Regler-Grenzen, feste Annahmen, Strafgitter, Voreinstellungen |
| `sth_rng.py`, `sth_welt.py`, `sth_loeser.py` | Kern-Kopie: SplitMix64, Labyrinth, exakte Politik-Iteration |
| `sth_erweiterung.py` | Kern-Erweiterung: Formel, geplanter Weg, Wegabstand, Maximin |
| `sth_evaluation.py` | Auswertung, Regret, Hülle der Wertkurve, Tabellenzeilen |
| `sth_tabelle.py` | Lesen und Zusammenfassen der vorgerechneten Tabellen |
| `sth_urteile.py` | Verdikttexte |
| `sth_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `sth_layout.py` | Fester Kopf (Stylesheet) |
| `sth_presets.py` | Permalink (Begrenzen), Voreinstellungen, Zufalls-Seed-Button |
| `sth_tabelle_gitter.json`, `sth_tabelle_huelle.json`, `sth_tabelle_weiter.json`, `sth_tabelle_luecke.json` | Vorgerechnete Tabellen |
| `tools/sth_tabellen.py` | Erzeugt die Tabellen neu |
| `tests/` | Handrechnung, Orakel, Eigenschaften, Randfälle, Verdikte, Zahlen der README, Kern-Kopie, Voreinstellungen, Layout, Rauchtest, Footer, Laufzeit-Importe |
| `requirements.txt`, `requirements-dev.txt` | Laufzeit-Bibliotheken (ungepinnt), dazu pytest |
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |

## Bewusst nicht umgesetzt

* **Lernende Roboter** (Q-Lernen, Policy Gradient): hier steht die Frage nach dem Optimum, nicht nach dem Lernen.
* **Harte Grenze statt Strafe:** das folgende Stück der Reihe („Strafe oder Grenze“).
* **Andere Rutschregeln, Gefahrdichten, Rastergrößen, Abzinsungen:** nicht gemessen.
* **PDF-Export:** nicht vorhanden.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Die Tabellen neu erzeugen (viele Minuten, ein Prozess): `python tools/sth_tabellen.py alle`.

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
