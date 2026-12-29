# InspectAI : bilan pour les deux modules

**Document interne à l'équipe, à ne pas rendre aux enseignants**

## Verdict

**Le projet convient aux deux modules.** Il est solide en MLOps. En Deep Learning, il est présentable, mais il manque le code d'entraînement et une comparaison de modèles.

Avant la soutenance, corrigez surtout le premier point : un enseignant de Deep Learning demandera presque sûrement à voir le code d'entraînement.

## À compléter en priorité

| Priorité | Action | Module | Qui |
|---|---|---|---|
| 1 | Ajouter le notebook Kaggle d'entraînement au dépôt | Les deux | Ghassen |
| 2 | Décider en équipe de passer le seuil de l'application à 0,10 (voir le rapport) | Deep Learning | Équipe |
| 3 | Citer MVTec et sa licence CC BY-NC-SA 4.0 sur la page Hugging Face, qui n'a ni licence ni description | Les deux | Ghassen |
| 4 | Envoyer le dataset avec `dvc push` | MLOps | Ghassen |
| 5 | Partager la base MLflow ou une capture de son interface | MLOps | Ghassen |

## Adéquation aux deux modules

Cette évaluation s'appuie sur le guide de Deep Learning de l'équipe et sur les attentes habituelles d'un projet MLOps. Aucun barème officiel n'a été fourni : **comparez ces tableaux aux consignes de vos enseignants.**

### Module Deep Learning

| Attendu | État | Preuve ou manque |
|---|---|---|
| Problème et choix de la tâche | Couvert | Segmentation d'instances, une classe `defect` |
| Préparation des données | Couvert | `scripts/convert_mvtec_to_yolo.py` |
| Partitions sans fuite | Couvert | 5 354 contenus différents, aucun doublon |
| Architecture et transfer learning | Couvert | YOLO11n-Seg, poids pré-entraînés |
| Entraînement et courbes | Partiel | Courbes disponibles dans `best.pt`, **code d'entraînement absent** |
| Évaluation | Couvert | Précision, rappel, mAP sur validation et test |
| Analyse des erreurs | Couvert | Résultats par catégorie, par taille et par seuil (voir le rapport) |
| Comparaison de modèles | **Manquant** | Une seule expérience |
| Explicabilité | Partiel | 20 cartes Grad-CAM, uniquement des bouteilles |
| Export et parité | Couvert | ONNX identique à PyTorch sur les images comparées |

### Module MLOps

| Attendu | État | Preuve ou manque |
|---|---|---|
| Version du code | Couvert | Git, branches, pull requests |
| Version des données et du modèle | Partiel | DVC en place, dataset pas encore envoyé dans le stockage |
| Suivi des expériences | Partiel | MLflow rempli après l'entraînement, base non partagée |
| Registre de modèles | Partiel | Version 1 créée, l'API ne s'en sert pas |
| Pipeline automatisé | Partiel | Une seule étape DVC, entraînement hors pipeline |
| API et interface | Couvert | FastAPI et React |
| Tests et intégration continue | Couvert | 23 tests, 3 workflows réussis sur `main` |
| Conteneurs | Couvert | Images backend et frontend |
| Déploiement | Couvert | Blue/Green, lancé à la main |
| Monitoring | Partiel | Dérive détectée et `/metrics` exposé, sans serveur Prometheus, Grafana ni alerte |

## Corrections à apporter au guide

Le guide a été écrit à partir d'une description, sans lecture du code. Ces points sont donc à corriger **avant de l'apprendre**.

| Page | Le guide dit | La réalité du projet |
|---|---|---|
| 22, 40, 47 | Seed 42 pour l'entraînement | **42 sert au découpage des données.** L'entraînement utilise la seed 0 |
| 23, 40, 44 | Entraînement avec deux GPU T4 | Le réglage enregistré est `device: 0` : **un seul GPU a servi** |
| 16, 35, 39 | Pipeline DVC en trois étapes | `dvc.yaml` contient **une seule étape**, `validate_dataset`. Les deux autres sont des scripts lancés à la main |
| 33, 41, 46, 48 | Parité ONNX non démontrée | **Démontrée** : 25 images par l'équipe, puis 39 pendant l'audit, avec les mêmes détections |
| 21, 48 | Latence non mesurée | Mesure indicative sur un PC : 235 ms avec PyTorch, 110 ms avec ONNX |
| 22, 49 | Nombre d'époques réelles inconnu | **50 époques exécutées**, meilleur modèle à l'époque 46 |
| 23, 24 | Courbes et poids des pertes absents | Présents dans `best.pt` (voir le rapport) |
| 31, 41, 47 | 727 images analysées par Grad-CAM | 727 images disponibles, **20 analysées**. Ce sont les premières par ordre alphabétique, donc toutes des bouteilles |
| 35 | Entraînement suivi avec MLflow | Les valeurs ont été **enregistrées après** l'entraînement |
| 28, 49 | mAP50 de validation identique (0,334), à vérifier | Confirmé : 0,3337 pour les boîtes et 0,3334 pour les masques |

Le guide ne parle pas de l'API, de l'interface, de Docker, de la CI ni du Monitoring. Il ne suffit donc pas pour le module MLOps.

