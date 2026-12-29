# InspectAI : documentation du Monitoring

## 1. En bref

Le Monitoring répond à une question : **les images reçues ressemblent-elles encore à celles de référence ?** Il journalise chaque prédiction, compare les plus récentes à une référence, et affiche le résultat dans l'interface.

| Fonction | État |
|---|---|
| Journal des prédictions | Terminé, testé |
| Calcul de dérive (PSI, KS, chi²) | Terminé, testé, une correction appliquée |
| Route `/monitoring/status` et onglet React | Terminés, connectés, testés dans Docker |
| Rapport Evidently | Terminé, mais à lancer à la main |
| Métriques `/metrics` | Exposées, jamais collectées |
| Prometheus et Grafana (serveurs) | Absents |
| Alertes et réentraînement automatique | Absents |
| Qualité réelle du modèle en production | Absente : aucun label n'est collecté |

## 2. Pourquoi surveiller

Un modèle ne tombe pas en panne comme un serveur. Si l'éclairage baisse ou si la caméra se dérègle, l'API répond toujours 200, mais les prédictions deviennent fausses.

Notre essai le montre. Sur 200 images de référence, le modèle signale 33 images avec défaut. Sur 200 variantes assombries et floues des mêmes images, il n'en signale plus **aucune**. Sans surveillance, ce résultat passerait pour une excellente production.

## 3. Architecture

![Architecture du Monitoring](figures/monitoring.svg)

*Les blocs en pointillés n'existent pas dans le projet.*

| Fichier | Rôle | Auteur |
|---|---|---|
| `backend/app/monitoring.py` | Journal, PSI, tests, statut | Abir |
| `backend/app/server.py` | `/metrics` et CORS | Sahar |
| `backend/app/server.py` | `/monitoring/status` | Abir |
| `frontend/src/components/MonitoringPage.jsx` | Onglet Monitoring | Abir |
| `src/monitoring/report.py` | Rapport Evidently | Abir |
| `scripts/fill_monitoring.py` | Essai complet avec de vraies prédictions | Abir |
| `scripts/build_reference.py` | Création de la référence | Abir |
| `scripts/demo_drift.py`, `make_sample_data.py` | Démonstration sur données simulées | Abir |

**Dépendances :** `prometheus-client`, `scipy`, `numpy` et `onnxruntime` dans `requirements.txt`. `evidently` et `pandas` sont à part dans `requirements-monitoring.txt`.

## 4. Parcours d'une requête

1. L'utilisateur envoie une image. React appelle `/api/predict` et `/api/predict/visual`.
2. Nginx (ou Vite) retire `/api` et transmet à FastAPI.
3. FastAPI vérifie le type, la taille (10 Mo au plus) et le seuil, puis lance YOLO.
4. `log_prediction` ajoute une ligne à `data/production/predictions.csv`. Une erreur d'écriture est consignée dans les logs, sans bloquer la réponse. Seul `/predict` écrit, donc une inspection donne bien une ligne.
5. Le middleware met à jour le compteur et la latence dans `/metrics`.
6. À l'ouverture de l'onglet, `/monitoring/status` compare `reference.csv` aux 500 dernières lignes et enregistre `drift_status.json`.
7. React affiche les cartes, une jauge par variable et la recommandation.

L'image elle-même n'est pas conservée, seulement ses mesures.

## 5. Ce qui est mesuré

### Métriques du service (`/metrics`)

| Métrique | Contenu |
|---|---|
| `inspectai_requests_total` | Requêtes par route et code HTTP, donc succès et erreurs |
| `inspectai_request_latency_seconds` | Histogramme du temps de réponse par route |

Le processeur et la mémoire ne sont pas mesurés sous Windows. Sous Linux, donc dans Docker, la bibliothèque Prometheus ajoute normalement des métriques de processus. Le temps d'inférence est renvoyé dans la réponse, mais n'est pas exposé dans `/metrics`.

### Variables suivies pour la dérive

| Variable | Calcul | Utilité |
|---|---|---|
| `brightness_mean` | Moyenne des niveaux de gris | Éclairage |
| `contrast` | Écart-type des niveaux de gris | Exposition |
| `sharpness` | Variance des gradients | Flou, mise au point |
| `noise_level` | Médiane des écarts entre pixels voisins | Bruit du capteur |
| `saturation_mean` | Saturation moyenne | Couleur |
| `model_confidence` | Confiance maximale, 0 sans détection | Comportement du modèle |
| `anomaly_score` | **Copie de la confiance** | Aucune à ce jour |
| `predicted_class` | `defect` ou `good` | Taux de défauts |
| `object_category`, `production_line` | **Toujours `unknown`** | Aucune à ce jour |

Les images sont réduites à 256 pixels au plus avant ces calculs.

## 6. Calcul de la dérive

Le PSI compare deux répartitions, classe par classe :

`PSI = somme de (a - e) × ln(a / e)`

`e` est la proportion de référence et `a` la proportion actuelle. Les classes numériques viennent des déciles de la référence.

- Une variable dérive si son PSI atteint 0,2, un seuil d'usage courant.
- Le réentraînement est recommandé si 30 % des variables dérivent **ou** si le PSI maximal atteint 0,2.
- Les p-values de Kolmogorov-Smirnov et du chi² sont renvoyées par l'API à titre indicatif.

**La règle des 30 % est sans effet.** Dès qu'une variable dérive, son PSI atteint 0,2 et la seconde condition est remplie. Une seule variable suffit donc toujours.

### Pourquoi 200 observations

Avec peu d'images, les proportions varient au hasard et le PSI monte sans raison. Nous avons simulé 150 comparaisons **sans aucune dérive** pour chaque taille :

| Référence / actuel | Fausses recommandations |
|---|---|
| 20 / 20 | 100 % |
| 40 / 40 | 100 % |
| 100 / 100 | 89 % |
| 200 / 200 | 5 % |
| 200 / 500 | 1 % |
| 500 / 500 | 0 % |

Le minimum de 200 est donc justifié. Il ne faut pas l'abaisser pour une démonstration.

## 7. Tests réels

Ces essais passent par l'API et le vrai modèle, avec des variantes des 6 images de `reports/visual_checks`.

| Essai | Variables en dérive | PSI maximal | Recommandation |
|---|---|---|---|
| 40 normales contre 40 normales | 3 / 10 | 1,89 | Réentraîner : **fausse alerte** |
| 200 normales contre 200 normales | 0 / 10 | 0,14 | Stable |
| 200 normales contre 200 dégradées | 7 / 10 | 18,42 | Réentraîner |

Evidently, qui utilise d'autres tests statistiques, arrive au même résultat sur les essais à 200 images : 0 sur 10, puis 7 sur 10.

**Dans Docker :** une inspection faite depuis le navigateur a bien créé une ligne dans le journal et incrémenté les compteurs. L'onglet a affiché l'erreur 503 sans données, puis 70 % de variables en dérive après chargement du jeu dégradé.

**À noter :** les variantes viennent de 6 images seulement. L'essai valide le mécanisme, pas la sensibilité en usine.

## 8. Corrections appliquées

| Problème | Avant | Après |
|---|---|---|
| Confiance nulle dans toute la référence, puis 0,9 | PSI de 0 | PSI de 18,4 |
| Essai avec 40 images | Fausse alerte | 200 images, stable en cas normal |
| URL inconnues dans `/metrics` | Une série par URL | Une seule étiquette `unmatched` |

Deux tests automatiques protègent la première et la troisième correction.

## 9. Trois notions à ne pas confondre

| Notion | Question | Dans InspectAI |
|---|---|---|
| Monitoring du service | L'API répond-elle, et vite ? | Mesuré, non collecté |
| Data drift | Les images ont-elles changé ? | Mesuré |
| Concept drift | Le lien entre image et défaut a-t-il changé ? | **Non mesuré** |

Une variation des prédictions n'est pas une preuve de concept drift : elle peut venir des images, du seuil ou d'une vraie hausse des défauts. Pour le prouver, il faut des labels vérifiés par un opérateur, puis recalculer la précision et le rappel.

De même, « Retraining recommended » veut dire « les données ont changé, vérifiez ». Si la caméra est sale, il faut la nettoyer, pas réentraîner.

## 10. Limites et suite

| Priorité | Amélioration |
|---|---|
| 1 | Journaliser à seuil fixe : aujourd'hui, le curseur de l'utilisateur modifie les données de dérive |
| 1 | Retirer `anomaly_score` et renseigner la catégorie et la ligne |
| 1 | Choisir une seule règle de réentraînement |
| 2 | Ajouter Prometheus et Grafana à Docker Compose |
| 2 | Exposer le temps d'inférence, le nombre de défauts et la confiance |
| 2 | Alerter sur les erreurs, la latence et la dérive |
| 3 | Recueillir l'avis d'un opérateur pour mesurer la qualité réelle |
| 3 | Comparer par catégorie : une bouteille et un tapis n'ont pas la même luminosité |

**Autre biais à connaître :** si la production reçoit plus de tapis que la référence, le PSI signalera une dérive alors que chaque produit est normal.
