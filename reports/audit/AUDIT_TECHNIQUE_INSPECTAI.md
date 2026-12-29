# Audit technique InspectAI

**Date :** 29 décembre 2026. **Version auditée :** branche `Abir`, commit `20b7097`, qui contient tout `main` (`714e98d`). **Poste :** Windows 10, Python 3.14.7, Node 26, Docker 29.8.2. Les tests ont aussi été rejoués sous Python 3.11, la version de la CI.

## 1. Synthèse

InspectAI fonctionne de bout en bout : une image envoyée depuis l'interface est analysée par YOLO, journalisée, puis prise en compte dans le calcul de dérive affiché à l'écran. Ce parcours a été vérifié dans Docker avec le vrai modèle.

L'audit a trouvé un défaut critique et trois défauts élevés dans le code livré. Ils sont corrigés et retestés. Deux autres défauts moyens du Monitoring sont corrigés aussi.

Trois points pèsent encore sur le projet :

1. **Le modèle manque environ deux défauts sur trois** (rappel des masques : 0,33 sur le test).
2. **L'entraînement n'est pas reproductible depuis le dépôt** : aucun script d'entraînement, et le dataset est absent du stockage DVC.
3. **Le Monitoring détecte la dérive mais n'agit pas** : ni serveur Prometheus, ni Grafana, ni alerte, ni réentraînement.

## 2. Méthode

- Lecture du dépôt et des 48 commits, toutes branches comprises, sans modification.
- Tests sur des ports séparés, avec des journaux dans un dossier temporaire. Les données de `data/production` n'ont pas été touchées.
- Corrections limitées aux défauts reproduits. Aucun commit, push, merge ni changement de branche.
- Aucun réentraînement. Les métriques de test sont celles enregistrées dans le dépôt, elles n'ont pas été recalculées.

## 3. Tests exécutés

| Test | Résultat |
|---|---|
| Tests backend, Python 3.14 et 3.11 | **Réussi** : 17 avant correction, 21 après |
| Couverture, commande de la CI (Python 3.14) | **Réussi** : 94,6 %, seuil 75 % |
| Tests Evidently, Python 3.14 et 3.11 | **Réussi** : 2 sur 2 |
| flake8, ESLint, build Vite | **Réussi** |
| Syntaxe des 3 workflows et des 2 fichiers Compose | **Réussi** |
| Chargement de `best.pt`, empreinte MD5 égale au pointeur DVC | **Réussi** |
| PyTorch contre ONNX, 39 images | **Réussi** : 19 détections chacun, IoU 1,0000 |
| Gradients Grad-CAM sur la couche 16 | **Réussi**, avec réserves (section 5) |
| Doublons du dataset entre train, val et test | **Réussi** : 5 354 contenus uniques, aucun doublon |
| Routes API, erreurs 400, 413, 422, 503 et CORS | **Réussi** |
| Construction Docker avant correction | **Échoué** : image frontend |
| Construction et démarrage Docker après correction | **Réussi** : backend `healthy` |
| Parcours navigateur : inspection, segmentation, historique, Monitoring | **Réussi** |
| Historique après rechargement de la page | **Échoué** : 0 enregistrement |
| Monitoring, 40 images normales | **Échoué** : fausse alerte |
| Monitoring, 200 images normales | **Réussi** : 0 variable sur 10 en dérive |
| Monitoring, 200 images dégradées | **Réussi** : 7 variables sur 10 en dérive |
| Blue/Green local (sans Docker) | **Réussi** |
| Blue/Green Docker avant correction | **Échoué** : proxy arrêté |
| Blue/Green Docker après correction, deux bascules | **Réussi** |
| Scripts MLflow, copie isolée | **Partiel** : l'enregistrement fonctionne, le script de registre échoue sans la base d'origine |
| API pendant les inférences avant correction, 8 clients | **Échoué** : `/health` prend 1 379 ms (médiane), 1 888 ms au plus |
| API pendant les inférences après correction, 8 clients | **Réussi** : `/health` prend 3 ms (médiane), 18 ms au plus |
| Même test avec 60 clients | **Réussi** : `/health` 3 ms (médiane), 112 ms au plus, aucune erreur ni ligne de journal perdue |

## 4. Problèmes et corrections

### Critique

| N° | Fichier | Problème et cause | Correction | Test de confirmation | État |
|---|---|---|---|---|---|
| C1 | `frontend/.dockerignore` (absent) | `docker compose up --build` échoue si `npm install` a été lancé sous Windows. `COPY . .` remplace les modules Linux par ceux de Windows (`node.exe: not found`). Le `.dockerignore` racine ne s'applique pas au contexte `./frontend`. | Exclure `node_modules` et `dist` | Construire l'image avec un `node_modules` local | **Corrigé** |

### Élevé

| N° | Fichier | Problème et cause | Correction | Test de confirmation | État |
|---|---|---|---|---|---|
| E1 | `scripts/deploy_bluegreen.ps1:34` | La bascule écrit `server backend-;` : PowerShell lit `$New:8000` comme un nom de variable. Nginx s'arrête, mais le script annonce un succès. | `${New}`, démarrage du proxy, arrêt en cas d'erreur Nginx | Deux bascules, puis `/health` via le proxy | **Corrigé** |
| E2 | `scripts/fill_monitoring.py:21`, `README.md` | L'essai conseillé (40 images, minimum abaissé à 20) recommande un réentraînement même avec des images normales. Le PSI sur 10 classes est trop bruité à cette taille. | 200 images, minimum inchangé | `python -m scripts.fill_monitoring --normal` | **Corrigé** |
| E3 | `backend/app/main.py:87,116` | L'inférence s'exécutait dans des routes `async` et bloquait tout le serveur, y compris `/health` et `/metrics`. | Un fil dédié au modèle, une prédiction à la fois. Le débit reste limité à une inférence à la fois. | Nouveau test unitaire, `/health` avec 8 clients | **Corrigé** |
| E4 | `data/processed/yolo_mvtec.dvc` | Le bucket DVC ne contient que `best.pt` (1 fichier, 6,04 Mo). `dvc pull` ne peut pas récupérer le dataset de 5,3 Go. | `dvc push` depuis le poste qui possède les données | `dvc pull` sur un clone neuf | À faire (Ghassen) |
| E5 | `src/data`, `src/models`, `src/utils` | Les 5 fichiers sont vides. L'entraînement a été fait sur Kaggle et son code n'est pas versionné. | Ajouter le notebook ou un script `train.py` | Relancer avec les mêmes paramètres | À faire (Ghassen) |

### Moyen

| N° | Fichier | Problème | Correction proposée | Test de confirmation | État |
|---|---|---|---|---|---|
| M1 | `backend/app/monitoring.py:79` | Si la référence contient surtout des confiances nulles, le passage de 0 à 0,9 donne un PSI de 0. | Une classe propre pour chaque valeur répétée | Nouveau test unitaire | **Corrigé** |
| M2 | `backend/app/server.py:47` | Chaque URL inconnue crée une série de métriques, ce qui fait grossir la mémoire sans limite. | Étiquette unique `unmatched` | Nouveau test unitaire | **Corrigé** |
| M3 | `monitoring.py`, `should_retrain` | La règle des 30 % ne sert à rien : une seule variable à PSI ≥ 0,2 suffit déjà. | Garder un seul critère, ou relever le seuil du PSI maximal | Test avec 1 variable sur 10 | Choix d'équipe |
| M4 | `monitoring.py:50-53` | `anomaly_score` copie `model_confidence` et compte double. `object_category` et `production_line` valent toujours `unknown`. | Retirer le doublon, transmettre la catégorie | Part de dérive sur un cas connu | À faire |
| M5 | `monitoring.py`, `log_prediction` | Le seuil choisi par l'utilisateur change la classe journalisée, sans être enregistré. La même image donne « defect » à 0,05 et « good » à 0,25. | Journaliser à seuil fixe, ou enregistrer le seuil | Même image, deux seuils | À faire |
| M6 | Projet | `/metrics` existe, mais aucun serveur Prometheus ne le lit. Pas de Grafana ni d'alerte. | Ajouter les deux services à Compose | Cible Prometheus à l'état `UP` | À faire |
| M7 | `server.py` | Pas de métrique du temps d'inférence, du nombre de défauts ni de la confiance. | Trois métriques Prometheus dédiées | Lecture de `/metrics` | À faire |
| M8 | `.github/workflows` | Aucun workflow ne se déclenche sur un push vers `Abir`. `tests/monitoring` et ESLint ne sont jamais exécutés en CI. | Ajouter la branche, un job Evidently et `npm run lint` | Exécution verte sur GitHub | À faire |
| M9 | `scripts/*mlflow*`, `*registry*` | La base MLflow n'est pas partagée et l'identifiant de run est écrit en dur. `verify_registry.py` affiche toujours `False` pour un chemin `file:`. | Partager la base, passer l'identifiant en paramètre | Scripts sur un clone neuf | À faire (Ghassen) |
| M10 | `frontend/src/App.jsx:54` | L'historique disparaît au rechargement et n'enregistre plus l'image, présente dans la version de Safwen (`4e1e963`). | Intégrer la branche locale `safouen` | Recharger la page | À faire |
| M11 | `backend/app/inference.py` | L'orientation EXIF est ignorée : une photo de téléphone est analysée couchée. | `ImageOps.exif_transpose`, déjà écrit sur `safouen` | Image EXIF 6, 640×480 | À faire |
| M12 | `scripts/validate_yolo_dataset.py` | Le script se termine sans code d'erreur même si des annotations sont invalides : le stage DVC ne peut pas échouer. | `SystemExit(1)`, puis `dvc repro` avec les données | Annotation invalide volontaire | À faire |
| M13 | `scripts/bluegreen_local.py` | Chaque couleur a son propre journal. Après une bascule, l'historique de dérive est coupé. | Fixer `MONITORING_DIR` commun | Bascule, puis lecture du journal | À faire |
| M14 | Branches | `safouen` et `Abir` sont en conflit sur 4 fichiers : `inference.py`, `App.jsx`, `App.css`, `SegmentationOverlay.jsx`. | Fusion manuelle à deux | `git merge-tree` | À faire |

### Faible

| N° | Fichier | Problème |
|---|---|---|
| F1 | `MonitoringPage.jsx:34` | L'onglet affiche « HTTP 503 » au lieu du message clair renvoyé par l'API. |
| F2 | `App.jsx:577` | Le badge « READY » est fixe : il reste affiché si le backend est arrêté. |
| F3 | `MonitoringPage.jsx`, `data/samples` | L'exemple annonce 12 variables, l'API en a 10. Les données simulées définissent `anomaly_score = 1 - confiance`, l'API utilise la confiance. |
| F4 | `App.jsx:156` | Deux inférences par inspection (`/predict` et `/predict/visual`). |
| F5 | `docker-compose.yml` | Le frontend n'attend pas que le backend soit `healthy`. |
| F6 | `requirements.txt` | Versions non figées. `mlflow`, `grad-cam` et `opencv` ne sont déclarés nulle part. |
| F7 | `dvc.lock` | L'empreinte du script correspond aux fins de ligne Windows : le stage paraît modifié sous Linux. |
| F8 | `models/best.onnx` | 11,6 Mo suivis directement par Git, alors que `best.pt` est sous DVC. |
| F9 | `src/monitoring/report.py` | La documentation cite `drift.py`, qui n'existe pas. |
| F10 | `frontend/src/mocks` | Prédictions fictives jamais importées : code mort, sans effet sur les résultats. |
| F11 | Dataset Hugging Face | `dataset.yaml` contient le chemin personnel d'un poste Windows. |
| F12 | Branche `safouen` | Six fichiers `.pyc` sont suivis par Git. |
| F13 | GitHub | Les branches `Sahar` et `sahar` se confondent sous Windows et font échouer `git fetch`. |
| F14 | `bluegreen_local.py` | La documentation annonce le port 8080, le code utilise 8088. |
| F15 | `predictions.csv` | Aucune rotation : le journal grossit sans limite. |

## 5. Constats par domaine

### Deep Learning
- Dataset publié : 5 354 images, 15 catégories, soit 3 929 train, 698 val et 727 test. Chaque image a son annotation. Les 1 258 images avec défaut ont une annotation non vide, les 4 096 images saines une annotation vide.
- 404 noms de fichiers sont communs à train et test, mais leurs contenus diffèrent : MVTec réutilise la même numérotation. **Ce n'est pas une fuite de données.**
- Les paramètres enregistrés dans `best.pt` confirment le rapport : 50 époques, image 640, lot 8, AdamW, taux 0,002, patience 10. Les 50 époques ont été exécutées.
- Les métriques de validation du checkpoint sont proches de celles du rapport (mAP50 des masques : 0,333 contre 0,334).

### ONNX
- Modèle valide, opset 12, entrée `[1, 3, 640, 640]`, sorties `[1, 37, 8400]` et `[1, 32, 160, 160]`, exécution CPU.
- Sur ce poste, l'inférence ONNX prend 110 ms contre 235 ms avec PyTorch (moyennes sur 39 images, mesure indicative faite en parallèle d'autres tests).
- Dans la comparaison d'origine, 14 images sur 25 n'ont aucune détection. L'équivalence repose donc sur 11 images et 15 détections. Notre test la confirme sur 39 images.

### Grad-CAM
- Le script de l'équipe n'a pas été exécuté : `grad-cam` et les images de test ne sont pas installés ici. Le même calcul (couche 16, score maximal de la classe) a été refait à la main et produit des gradients non nuls.
- Les cartes enregistrées sont diffuses et s'activent aussi sur des bouteilles saines. Le score expliqué est souvent sous le seuil : 0,076 pour `bottle__broken_large__003`. **Elles illustrent la méthode, elles ne prouvent pas que le modèle regarde le défaut.**
- Les 20 images sont toutes des bouteilles, car le script prend les premières par ordre alphabétique.

### DVC et MLflow
- Les pointeurs, le remote et `dvc.lock` sont cohérents : 10 709 fichiers, soit 5 354 images, 5 354 annotations et 1 YAML.
- Le bucket est lisible publiquement par le web, mais DVC exige des clés S3.
- MLflow a été rempli **après** l'entraînement à partir de valeurs saisies. Ce n'est pas un suivi en direct, et le backend ne charge pas son modèle depuis le registre.
- Aucun secret n'a été trouvé dans les fichiers de configuration examinés.

### CI/CD
- Les trois workflows sont verts sur `main` (`714e98d`). Aucune exécution n'apparaît pour `Abir` parmi les 30 plus récentes consultées.

## 6. Éléments non vérifiés

- Métriques de test recalculées : le dataset n'est pas présent sur ce poste.
- Base MLflow d'origine : absente du dépôt.
- `dvc pull` et `dvc push` : clés S3 non disponibles.
- Webcam physique : le code a été relu, pas testé avec une caméra.
- Workflows GitHub avec les corrections : rien n'a été poussé.
- Comportement avec de vraies images d'usine : seules des perturbations simulées ont été utilisées.
