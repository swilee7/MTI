# Coach sportif virtuel par estimation de posture

Application qui filme un utilisateur pendant un squat, une pompe ou une fente, **compte ses répétitions** et **signale en temps réel les mauvaises postures**, puis produit un **bilan de séance**.
Pipeline : OpenCV → MediaPipe Pose (33 points) → lissage → angles articulaires → machine à états → règles biomécaniques + classifieur ML → retour visuel → bilan CSV.

Projet académique – ENSA Kénitra, filière Génie Informatique, 2026–2027.
Encadrante : Pr. Aouatif Amine. Équipe : Amine Zaiou, Hicham Abrik, Zouhayr El Filali, Salah Eddine Lamjibbed.

> ⚠️ L'application donne des conseils d'exécution et **ne constitue pas un avis médical**. En cas de douleur, arrêtez l'exercice et consultez un professionnel de santé.

## Démarrage avec Docker (recommandé)

Prérequis : Docker Desktop (Windows / macOS) ou Docker Engine + Compose v2 (Linux).

```bash
docker compose up -d --build        # construit et démarre l'API et l'interface
```

Ouvrir **http://localhost:8501**. Pour arrêter : `docker compose down`.

### Architecture : 4 images

```
             Navigateur (caméra via getUserMedia)
                │ HTTP :8501          │ WebSocket :8000 (images JPEG ↔ images annotées)
                ▼                     ▼
   ┌──────────────────────┐  REST  ┌──────────────────────────────┐
   │ mti-web  (Streamlit) │──────▶ │ mti-api  (FastAPI+MediaPipe) │
   │ config, page live,   │        │ posture → angles → états →   │
   │ import vidéo, bilans │        │ règles + ML → bilan          │
   └──────────────────────┘        └───────────────┬──────────────┘
   ┌──────────────────────┐                        │
   │ mti-trainer (lots)   │──▶ volumes : models/  outputs/  data/  reports/
   └──────────────────────┘
   toutes construites sur  mti-core  (Python 3.11 + dépendances communes)
```

| Image | Rôle | Démarrage |
|---|---|---|
| `mti-core` | base commune (Python 3.11, numpy, pandas, pyyaml) | construite avec les autres ; seule : `docker compose --profile base build core` |
| `mti-api` | le seul service qui exécute MediaPipe : `POST /videos`, `WS /live`, `GET /sessions/{id}`… (doc interactive : http://localhost:8000/docs) | `docker compose up` |
| `mti-web` | interface Streamlit, sans calcul de posture ; appelle l'API | `docker compose up` |
| `mti-trainer` | jeu de données, entraînement, recette, tests | `docker compose run --rm trainer <tâche>` |

**Caméra en direct.** C'est le navigateur qui filme et qui envoie les images à l'API par WebSocket : aucun conteneur n'a besoin d'accéder à la webcam, et le mode direct fonctionne aussi sous Windows / macOS. Le navigateur n'envoie l'image suivante qu'après avoir reçu la précédente, ce qui adapte le débit à la machine.

**Confidentialité (ENF-07).** Les ports sont publiés uniquement sur `127.0.0.1`. L'API n'accepte la WebSocket que depuis l'interface (`ALLOWED_ORIGINS`). En direct, aucune image n'est écrite sur disque ; une vidéo importée est supprimée après l'analyse, et seuls la vidéo annotée et le bilan restent dans `outputs/`.

### Tâches par lots (`mti-trainer`)

```bash
docker compose run --rm trainer test                                              # tests unitaires
docker compose run --rm trainer dataset --manifest data/raw/manifest.csv --out data/processed
docker compose run --rm trainer train --data data/processed/squat_reps.csv --exercise squat --error-type
docker compose run --rm trainer analyze --video data/raw/ma_video.mp4 --exercise squat
docker compose run --rm trainer counting --manifest data/raw/counting_test.csv
docker compose run --rm trainer benchmark --video data/raw/test.mp4
```

Les vidéos se placent dans `data/raw/` (monté en lecture seule). Les modèles entraînés vont dans `models/` et sont pris en compte par l'API au démarrage suivant de chaque séance, sans reconstruire l'image.

## Installation locale (sans Docker)

Python **3.10 à 3.12** (MediaPipe 0.10.21 n'est pas publié pour 3.13+).

```bash
python -m venv .venv
# Windows : .venv\Scripts\activate    Linux / macOS : source .venv/bin/activate
pip install -r requirements.txt
uvicorn services.api.main:app --port 8000                # terminal 1 : API
streamlit run services/web/app.py                        # terminal 2 : interface
```

Dans la barre latérale : exercice, séries, répétitions, puis la source :
* **Caméra en direct** : « Démarrer la caméra », se placer corps entier dans le champ ; l'analyse démarre quand le cadrage est correct pendant 1 s. « Terminer la séance » affiche le résumé, puis « Afficher le bilan détaillé » donne les courbes et les exports.
* **Vidéo importée** (MP4, AVI, MOV, MKV) : « Analyser la vidéo », puis vidéo annotée, bilan et exports.

### Application de bureau (fenêtre OpenCV, hors Docker)

```bash
python -m coach.cli --mode direct --exercise squat --sets 3 --reps 12
python -m coach.cli --mode video --video ma_video.mp4 --exercise pushup
python -m coach.cli --mode video --video ma_video.mp4 --exercise lunge --no-display   # traitement par lot
```

Touches : `q` / Échap = terminer, espace = démarrer sans attendre le cadrage, `p` = pause (vidéo).
Options : `--lite` (modèle MediaPipe rapide), `--audio` (alertes sonores ; voix si `pyttsx3` est installé), `--no-ml`, `--camera N`.
Résultats dans `outputs/<date>_<exercice>/` : `annotated.mp4`, `reps.csv`, `frames.csv`, `summary.json`, `report.md`, `angles.png`.

### Placement de la caméra

| Exercice | Vue conseillée | Remarque |
|---|---|---|
| Squat | de profil | de face pour le contrôle des genoux (valgus) |
| Pompe | de profil, caméra au sol | |
| Fente | de profil | de face pour l'équilibre latéral |

Chaque règle déclare la vue dans laquelle elle est fiable (`view: side|front`). La vue est détectée automatiquement (largeur des épaules / longueur du torse) et une règle n'est évaluée que dans sa vue.

## Organisation du code

```
coach/
  acquisition/    sources caméra / vidéo, vérification du cadrage, export vidéo
  pose/           MediaPipe Pose, indices des points, lissage
  angles/         géométrie (arccos), métriques articulaires
  state_machine/  machine à états HAUT → DESCENTE → BAS → REMONTÉE, mémoire de répétition
  rules/          moteur de règles déclaratives (anti-rebond, agrégats par répétition)
  ml/             caractéristiques, extraction du jeu de données, entraînement, classifieur
  ui/             surimpression, alertes sonores (application de bureau)
  evaluation/     recette : précision du comptage, FPS et latence
  pipeline.py     enchaînement image par image (diagramme de séquence)
  correction.py   décision règles + ML
  session.py      séries, historique, bilan, score
  report.py       exports CSV / JSON / Markdown / courbe
  cli.py          application de bureau
services/
  api/            mti-api : FastAPI, WebSocket /live, analyse vidéo, séances
  web/            mti-web : Streamlit + composant caméra (HTML/JS)
  trainer/        mti-trainer : point d'entrée des tâches par lots
docker/Dockerfile Dockerfile multi-étapes (core → api / web / trainer)
docker-compose.yml
requirements/     dépendances par image (core, api, web, trainer)
config/exercises/ un fichier YAML par exercice (seuils, règles, messages)
tests/            tests unitaires (pytest), squelettes synthétiques, tests de l'API
```

## Ajouter ou régler un exercice (EF-19)

Tout est dans `config/exercises/<nom>.yaml` : métrique principale, seuils de la machine à états, règles et messages, caractéristiques ML. Exemple de règle :

```yaml
- id: trunk_forward
  label: "Buste trop penché"          # nom de l'erreur dans le bilan
  message: "Redresse le buste"         # message affiché
  scope: frame                         # frame = immédiat ; rep = sur la répétition
  states: [DESCENTE, BAS, REMONTEE]
  view: side
  when:
    - {metric: trunk_inclination, op: ">", value: 45}
  min_frames: 3                        # anti-rebond (≈ 100 ms à 30 FPS)
  critical: true                       # critique = répétition marquée incorrecte
```

Métriques disponibles : `knee`, `hip`, `elbow`, `shoulder`, `alignment` (et leurs variantes `_left` / `_right`), `trunk_inclination`, `hip_offset`, `knee_valgus_ratio`, `heel_lift`, `front_knee`, `back_knee`, `front_knee_over_toe`, `lateral_tilt`, `frontal_ratio`. Le fichier est validé au chargement (métrique inconnue, seuils incohérents…).

Les seuils actuels sont des valeurs de départ issues du cahier des charges et de la littérature. Ils **doivent être ajustés sur les vidéos de test et validés avec un professionnel du sport** (analyse des risques).

## Comptage et décision

* Une répétition n'est comptée que si l'état **BAS** a été atteint et qu'elle dure au moins `min_rep_duration`.
* Un retour en HAUT sans passer par BAS est une **tentative incomplète** : non comptée (EF-09), message (« Descends plus bas ») et erreur « Descente insuffisante » au bilan.
* Une répétition est **incorrecte** si une règle critique a été violée pendant la répétition **ou** si le classifieur la juge mauvaise. Sans modèle entraîné, seules les règles décident.
* Score global = 100 × (0,7 × taux de bonne exécution + 0,3 × part de l'objectif réalisée) ; en mode vidéo, la part de l'objectif n'est pas prise en compte.

## Données et apprentissage

1. Filmer des volontaires **consentants** (consentement écrit), bonnes exécutions et erreurs simulées, en variant éclairage, angle de vue et morphologie. Ranger les vidéos dans `data/raw/` (jamais versionné).
2. Décrire les vidéos dans un manifeste (voir `data/manifest.example.csv`) :
   `video,person_id,exercise,label,error_type`
3. Extraire le jeu de données (livrable L2). Seuls les points du squelette sont conservés :
   ```bash
   python -m coach.ml.dataset --manifest data/manifest.csv --out data/processed
   ```
4. Entraîner et comparer les modèles (régression logistique, Random Forest, SVM, XGBoost). La répartition 70/15/15 et la validation croisée à 5 plis sont **séparées par personne**, avec une graine fixée :
   ```bash
   python -m coach.ml.train --data data/processed/squat_reps.csv --exercise squat --error-type
   ```
   Le modèle est enregistré dans `models/<exercice>.pkl` et utilisé automatiquement ; le rapport va dans `reports/train_<exercice>.json`. Le notebook `notebooks/evaluation.ipynb` présente les résultats (livrable L4).
5. Supprimer les vidéos brutes à la fin du projet, sauf accord explicite.

## Recette (section 14)

```bash
python -m pytest                                                     # tests unitaires (ou : docker compose run --rm trainer test)
python -m coach.evaluation.counting --manifest data/counting_test.csv   # comptage ≥ 95 %
python -m coach.evaluation.benchmark --video data/raw/test.mp4          # ≥ 20 FPS, alerte ≤ 500 ms
```

`data/counting_test.example.csv` montre le format du manifeste de comptage (`video,exercise,expected_reps`).

## Correspondance avec le cahier des charges

| Exigence | Implémentation |
|---|---|
| EF-00 à EF-02 | `services/web` « Source », `WS /live` et `POST /videos` de `services/api`, `acquisition/sources.py` |
| EF-03 | `acquisition/framing.py` (visibilité > 0,5, distance, luminosité) |
| EF-04, EF-05 | `pose/estimator.py`, `pose/smoothing.py` (EMA sur les points + moyenne glissante sur 5 images) |
| EF-06, EF-07 | `angles/metrics.py` |
| EF-08, EF-09 | `state_machine/machine.py` (hystérésis, durée minimale, demi-répétitions) |
| EF-10 | `rules/engine.py` + `config/exercises/*.yaml` |
| EF-11, EF-12 | `ml/train.py`, `ml/classifier.py` (`--error-type` pour le multi-classes) |
| EF-13, EF-14 | `ui/overlay.py` |
| EF-15 | synthèse vocale du navigateur (page live), `ui/audio.py` (CLI `--audio`) |
| EF-16 à EF-18 | `session.py`, `report.py`, `GET /sessions/{id}/files/…`, téléchargements de l'interface |
| EF-19 | fichiers YAML validés par `config.py` |
| ENF-07 | traitement local, ports sur `127.0.0.1`, origines WebSocket filtrées, vidéos brutes supprimées |
| ENF-08 | images Docker (Linux), utilisables sous Windows / macOS / Linux |
| ENF-09, ENF-10 | tests `pytest`, `requirements/` figés, graine 42, images Docker reproductibles |

## Limites connues

* Caméra 2D unique : la profondeur est estimée. Le valgus et l'équilibre latéral ne sont mesurables que de face ; la hauteur des talons, le genou avant et la position des coudes seulement de profil.
* La règle « coudes trop ouverts » (pompe) est une approximation 2D, marquée non critique.
* Les tests unitaires utilisent des squelettes synthétiques : ils vérifient la logique mais **pas** la précision sur de vraies vidéos. Les objectifs O1 à O3 se mesurent avec les scripts de recette, sur les données réelles de l'équipe.
