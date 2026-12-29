# Guide de test complet du déploiement (WSL Ubuntu)

Ce guide teste chaque brique du déploiement, dans l'ordre du cours, avec la commande à taper, ce que tu dois voir et
quoi faire si ça ne marche pas. Toutes les commandes se lancent **dans le dossier `deployment/`**, venv activé.

Temps total : environ 1 h la première fois (installation comprise), 15 min ensuite.

| Étape | Brique | Ce que tu prouves | Durée |
|---|---|---|---|
| 0 | Environnement | le projet s'installe | 10 min |
| 1 | Notebook (IV.1–IV.10) | les 18 modèles sortent du notebook, identiques | 5 min |
| 2 | Pipeline modulaire | les 5 fonctions marchent sur les 18 datasets | 2 min |
| 3 | Les gardiens | Black, Flake8, Bandit, 122 tests | 2 min |
| 4 | FastAPI | /health, /predict, 422, 403, /explain, /report | 10 min |
| 5 | Streamlit | un médecin utilise l'outil sans JSON | 5 min |
| 6 | MLflow | 18 runs, registre, @champion | 10 min |
| 7 | Prefect | flows, planification Africa/Tunis | 10 min |
| 8 | Webhook GitHub + ngrok | un push lance le flow `code` | 10 min |
| 9 | Monitoring | log sans identifiant, drift | 5 min |
| 10 | Docker + Jenkins | 3 conteneurs, smoke test | 15 min |

---

## 0. Préparer l'environnement

```bash
cd ~/Synaptix_4DAS_I14          # le dépôt cloné (git clone https://github.com/hayfatouzi/Synaptix_4DAS_I14.git)
unzip ~/Downloads/deployment.zip  # dossier téléchargé par la cellule IV.10 du notebook (ou déjà dans le dépôt)
cd deployment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt   # 3 à 5 min
python -c "import sklearn, catboost, fastapi, prefect, mlflow; print('OK')"
```

**Tu dois voir** `OK`. Le dossier contient `catalog.json`, `data/` (36 fichiers CSV) et `reports/`.

**Si erreur** : `python3 --version` doit être ≥ 3.11 (`sudo apt install python3.12-venv` sinon).

---

## 1. Le notebook (sections IV et V)

Dans Colab, après les sections II et III (le cache des modèles rend ça rapide), exécute les cellules de IV.0 à IV.10.

| Cellule | Tu dois voir |
|---|---|
| IV.1 | 18 lignes `✔ Dk … status = …` ; D6 et D15 en `blocked` |
| IV.2 | colonne `max risk gap vs notebook` = 0 partout ; `17/18 reproduce the report's test predictions` (D17 seul diffère, statut inchangé) |
| IV.3 | Black/Flake8/Bandit muets, `122 passed` |
| IV.4 | 16 modèles avec `{'champion': '1'}`, D6 et D15 sans alias |
| IV.5 | `/health` 16 modèles, 422 sur γGT = 5000, 403 sur D6, un tableau avec 1 facteur (concave points) |
| IV.9 | `ok` pour la même population, `drift` pour la population décalée |
| IV.10 | `deployment.zip` téléchargé |

**Point d'oral** : « IV.2 prouve que ce qu'on déploie est exactement le modèle du rapport : même risque à 10⁻¹⁶ près. »

---

## 2. Le pipeline modulaire (Atelier 2)

```bash
python main.py --dataset all                  # prépare, entraîne, évalue et sauvegarde les 18 modèles (~40 s)
ls models/                                    # D1.joblib … D18.joblib
python main.py --dataset D5 --step evaluate   # recharge models/D5.joblib
python main.py --dataset D5 --step predict    # patient typique de D5
python main.py --dataset D6 --step predict    # dataset bloqué
python main.py --dataset D18 --step explain   # explication du 1er patient test de D18
```

**Tu dois voir**
- pour D5 : `"confusion": {"tp": 19, "fn": 1, "fp": 7, "tn": 42}`, les chiffres du rapport ;
- pour D6 : `"blocked": "D6 is blocked by the clinical review of step 3.8 …"` ;
- pour D18 : un risque, la réponse et 4 `factors` avec leurs noms cliniques.

---

## 3. Les gardiens du code

```bash
make check        # = make format-check lint security test
```

**Tu dois voir** Black `would be left unchanged`, Flake8 et Bandit sans message, puis `122 passed`.

Ce que les tests vérifient (à savoir expliquer) :

| Fichier | Normal | Cas limite |
|---|---|---|
| `test_model_pipeline.py` | chaque modèle redonne sa matrice de confusion (18 tests) | fichier absent, test à une seule classe, valeur hors bornes, catégorie inconnue, D6/D15 bloqués |
| `test_app.py` | /health, /datasets, /predict sur les 16 datasets servis | 422 (bornes, champ manquant, texte à la place d'un nombre, champ en trop), 403 même avec un corps faux, 404 |
| `test_monitoring.py` | pas de drift sur des patients comme ceux du train | drift détecté si glucose/IMC/âge +40 % ; aucune clé d'identifiant dans le log |
| `test_webhook.py` | push sur main → flow `code` | mauvaise signature → 401, autre branche ignorée |
| `test_mlflow.py` | 1re version → champion, mêmes scores → reste champion | D6 jamais champion |

**Si un test échoue** : relance seulement lui, par exemple `pytest -q tests/test_app.py -k 422`.

---

## 4. L'API FastAPI (Atelier 4)

Terminal A :

```bash
make api          # = uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

**Tu dois voir** `✔ 16 models loaded from file · missing: 0` une seule fois (le modèle n'est pas rechargé à chaque
requête).

Terminal B :

```bash
# 4.1 santé du service
curl -s http://127.0.0.1:8000/health
# → "status":"ok","models_loaded":16, "blocked":["D6","D15"]

# 4.2 les 18 outils et leur statut
curl -s http://127.0.0.1:8000/datasets | python -m json.tool | head -40

# 4.3 la fiche d'un outil : prédicteurs, bornes acceptées, exemple
curl -s http://127.0.0.1:8000/datasets/D5 | python -m json.tool | head -40

# 4.4 une prédiction valide (200)
curl -s -X POST http://127.0.0.1:8000/predict/D5 -H "Content-Type: application/json" \
     -d '{"mcv": 90, "alkphos": 68, "sgpt": 25, "sgot": 22, "gammagt": 25, "drinks": 2}'

# 4.5 valeur hors bornes (422) : γGT accepté jusqu'à 247 U/L
curl -s -w "\nHTTP %{http_code}\n" -X POST http://127.0.0.1:8000/predict/D5 -H "Content-Type: application/json" \
     -d '{"mcv": 90, "alkphos": 68, "sgpt": 25, "sgot": 22, "gammagt": 5000, "drinks": 2}'

# 4.6 champ manquant (422)
curl -s -w "\nHTTP %{http_code}\n" -X POST http://127.0.0.1:8000/predict/D5 -H "Content-Type: application/json" \
     -d '{"mcv": 90}'

# 4.7 dataset bloqué (403), même avec un corps vide
curl -s -w "\nHTTP %{http_code}\n" -X POST http://127.0.0.1:8000/predict/D6 -H "Content-Type: application/json" -d '{}'
curl -s -w "\nHTTP %{http_code}\n" -X POST http://127.0.0.1:8000/predict/D15 -H "Content-Type: application/json" -d '{}'

# 4.8 explication : les 4 valeurs qui ont le plus bougé le risque
curl -s -X POST http://127.0.0.1:8000/explain/D5 -H "Content-Type: application/json" \
     -d '{"mcv": 95, "alkphos": 90, "sgpt": 80, "sgot": 60, "gammagt": 200, "drinks": 10}' | python -m json.tool

# 4.9 dataset inconnu (404) et rapport clinicien (200)
curl -s -o /dev/null -w "HTTP %{http_code}\n" -X POST http://127.0.0.1:8000/predict/D99 -d '{}'
curl -s -o /dev/null -w "HTTP %{http_code}\n" http://127.0.0.1:8000/report
```

Puis dans le navigateur Windows : **http://127.0.0.1:8000/docs**. Chaque dataset a son groupe ; ouvre
`POST /predict/D18` → *Try it out* : l'exemple est déjà rempli (patient typique) → *Execute* → 200. Change une valeur
pour une valeur absurde → 422 avec le nom du champ fautif. Le rapport clinicien s'ouvre sur
http://127.0.0.1:8000/report.

**Si erreur**

| Symptôme | Cause | Solution |
|---|---|---|
| `missing` non vide dans /health | modèles pas entraînés | `make train` |
| `Address already in use` | ancien uvicorn | `pkill -f "uvicorn app:app"` |
| /docs inaccessible depuis Windows | pas de `--host 0.0.0.0` | utiliser `make api` |

---

## 5. L'interface Streamlit (Atelier 4 bis)

L'API du terminal A tourne toujours. Terminal B :

```bash
make ui           # = streamlit run streamlit_app.py → http://localhost:8501
```

Scénario à montrer :
1. Barre latérale : bandeau vert « API online · 16 tools served ».
2. Choisir **D18 · Breast cancer** : bandeau vert *Reliable both ways*, sensibilité et spécificité du test.
3. Onglet *One patient* : le formulaire est pré-rempli avec le patient typique ; mettre *Nucleus number of concave points,
   worst value* à 0.25 → *Estimate the risk* : le risque monte et ce facteur apparaît en premier.
4. Choisir **D6** : bandeau rouge *Blocked*, pas de formulaire.
5. Choisir **D17 · Parkinson** : 753 prédicteurs → message « use the CSV tab ». Onglet CSV : télécharger le modèle de
   fichier, le renvoyer → tableau des prédictions.
6. Arrêter l'API (Ctrl+C dans le terminal A) et recharger la page : bandeau rouge « API unreachable ».

---

## 6. MLflow (Atelier 5)

Terminal C :

```bash
make mlflow       # = mlflow server --backend-store-uri sqlite:///mlflow.db --host 0.0.0.0 --port 5000
curl http://127.0.0.1:5000/health   # OK
```

Terminal B :

```bash
make mlflow-register      # 18 runs : ✔ D1 run … → champion … ✔ D6 … → blocked
```

Dans http://127.0.0.1:5000 :
- **Experiments › synaptix-dso3** : 18 runs ; colonnes `balanced_accuracy`, `sensitivity` ; artefact `confusion.json` ;
  tag `git_commit`.
- **Models** : `synaptix_D1` … `synaptix_D18` ; 16 ont l'alias `@champion`, D6 et D15 ont le tag `status=blocked`.

Relance `make mlflow-register` : version 2 partout, mêmes scores → l'alias passe à la version 2 (règle : balanced
accuracy ≥ et sensibilité ≥ champion).

API branchée sur le registre au lieu des fichiers :

```bash
pkill -f "uvicorn app:app"
MODEL_SOURCE=mlflow MLFLOW_TRACKING_URI=http://127.0.0.1:5000 uvicorn app:app --host 0.0.0.0 --port 8000
curl -s http://127.0.0.1:8000/health      # "model_source":"mlflow","models_loaded":16
```

---

## 7. Prefect (Atelier 3)

### 7.1 Les flows à la main

```bash
python pipeline_prefect.py --flow prepare
python pipeline_prefect.py --flow evaluate --dataset D5     # D5: {'tp': 19, 'fn': 1, 'fp': 7, 'tn': 42}
python pipeline_prefect.py --flow code                      # git pull + Black + Flake8 + Bandit + Pytest
python pipeline_prefect.py --flow predict --demo D18        # dépose 20 patients test dans incoming/D18/
ls outputs/D18/                                             # demo_20_predictions.csv
python pipeline_prefect.py --flow all                       # code + préparation + entraînement + sauvegarde + évaluation
```

Le flow `train` (et donc `all`) enregistre aussi dans MLflow si le serveur de l'étape 6 tourne, sinon il l'écrit et
continue.

### 7.2 Les déploiements planifiés (3 terminaux)

```bash
# Terminal 1 — le cerveau
prefect server start                     # UI : http://localhost:4200
# Terminal 2 — le worker
make prefect-deploy                      # = prefect config set PREFECT_API_URL=… && python deploiement_prefect.py
# Terminal 3 — le déclencheur
prefect deployment ls
prefect deployment run 'evaluate/ml-pipeline-evaluate'
prefect deployment run 'all/ml-pipeline-all'
```

**Tu dois voir** dans l'UI, onglet *Deployments* : `ml-pipeline-all` (chaque jour 02:00), `ml-pipeline-train` (lundi
03:00), `ml-pipeline-predict` (toutes les heures), tous en **Africa/Tunis** ; `code`, `evaluate`, `install`, `clean`,
`test` sans planification (bouton *Run*).

---

## 8. Webhook GitHub + ngrok

```bash
# Terminal 4 — le récepteur (port 8001, l'API garde le 8000)
export GITHUB_WEBHOOK_SECRET="un-secret-long"     # le même que dans GitHub
make webhook                                      # = uvicorn webhook_receiver:app --host 127.0.0.1 --port 8001
curl -s http://127.0.0.1:8001/health              # "secret_configured": true
# Terminal 5 — le tunnel
ngrok http 8001                                   # note l'URL https://xxxx.ngrok-free.app
```

Dans GitHub › *Settings* › *Webhooks* › *Add webhook* :
- Payload URL : `https://xxxx.ngrok-free.app/webhook`
- Content type : `application/json`
- Secret : la même valeur que `GITHUB_WEBHOOK_SECRET`
- Events : *Just the push event*

**Tu dois voir** : le *ping* de GitHub reçoit `{"status":"pong"}` (onglet *Recent Deliveries*). Fais un petit commit
sur `main` et `git push` : le récepteur répond `"status":"started"`, et dans Prefect (http://localhost:4200) un run du
flow `code` apparaît, exécuté par le worker du terminal 2. Une requête sans la bonne signature reçoit 401.

---

## 9. Monitoring

```bash
tail -n 2 logs/predictions.jsonl     # une ligne JSON par prédiction : dataset, valeurs, risque, latence
grep -c '"patient_id"\|"name"\|"ip"' logs/predictions.jsonl   # 0 : aucun identifiant
make predict-demo                     # 20 patients D18 prédits + rapport de drift
make drift                            # statut par dataset : ok / drift / not enough data (< 30 prédictions)
cat outputs/drift_report.json | head -30
```

Le format JSON lignes est celui que Filebeat envoie à Elasticsearch : pour ELK, il suffit de pointer Filebeat sur
`logs/predictions.jsonl` (ou sur le volume `prediction-logs` en Docker).

---

## 10. Docker et Jenkins

```bash
make docker-build      # 3 images : synaptix/api, synaptix/ui, synaptix/mlflow (~5 min la première fois)
make docker-up         # docker compose up -d
docker compose ps      # api (healthy), ui, mlflow
curl -s http://localhost:8000/health
curl -s -o /dev/null -w "%{http_code}\n" -X POST http://localhost:8000/predict/D6 -d '{}'   # 403
```

Ouvre http://localhost:8501 (interface), http://localhost:8000/docs (API), http://localhost:5000 (MLflow).
Arrêt : `make docker-down`. Arrête d'abord les services lancés à la main aux étapes 4 à 6 (mêmes ports).

À savoir expliquer :
- les modèles sont entraînés **dans** l'image (`RUN python main.py …`) : mêmes bibliothèques à l'entraînement et au
  service ;
- l'API tourne avec un utilisateur non root ; `HEALTHCHECK` interroge `/health` ;
- `depends_on: condition: service_healthy` : l'interface attend que l'API soit prête ;
- `API_URL: http://api:8000` : dans le réseau compose, un service s'appelle par son nom.

Jenkins : créer un job *Pipeline* pointant sur le dépôt (Jenkinsfile à la racine de `deployment/`, ou copié à la
racine du dépôt). Les étapes : Checkout → Install → Black → Flake8 → Bandit → Pytest → Build images → Deploy + smoke
test (`/health` = 16 modèles, `/predict/D6` = 403).

---

## Questions probables à l'oral

| Question | Réponse courte |
|---|---|
| Pourquoi pas un seul modèle ? | 18 maladies, 18 jeux de prédicteurs différents ; chaque dataset a son modèle retenu en 3.3. |
| Pourquoi D6 et D15 sont refusés ? | Le rapport 3.8 : D6 rate 53 % des malades, D15 reconnaît moins de 50 % de 5 types de lésions sur 7. Les servir serait dangereux. |
| Pourquoi 422 hors bornes ? | Le modèle n'a jamais vu de telles valeurs : il extrapolerait. Bornes = plage d'entraînement + 10 %. |
| Pourquoi D17 diffère du rapport ? | Le réentraînement de CatBoost donne d'autres prédictions test que le run en cache ; même statut (second avis). Le test le vérifie. |
| Pourquoi un seuil par dataset ? | Choisi en 3.3 sur les prédictions hors-pli du train pour équilibrer cas manqués et fausses alertes. |
| Que contient le log ? | Les valeurs cliniques et la réponse, jamais d'identifiant : de quoi détecter un drift sans données personnelles. |
| Règle de promotion MLflow ? | Champion seulement si balanced accuracy ≥ et sensibilité ≥ : un nouveau modèle ne doit pas rater plus de malades. |
