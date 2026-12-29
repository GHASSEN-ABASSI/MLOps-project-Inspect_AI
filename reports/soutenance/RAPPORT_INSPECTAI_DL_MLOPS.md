# InspectAI : rapport de projet

**Un projet, deux modules : Deep Learning et MLOps**

Équipe : Ghassen Abessi, Sahar Tounsi, Abir Toukabri, Safwen Bensidhom. Décembre 2026.

*Les chiffres viennent du dépôt, du fichier `best.pt` ou de tests exécutés le 29 décembre 2026. Les métriques de test enregistrées par l'équipe ont été recalculées et confirmées à cette date.*

## 1. Résumé

InspectAI repère les défauts de pièces industrielles sur une photo, dessine leur contour et surveille la qualité des images reçues.

- **Deep Learning :** un modèle YOLO11n-Seg entraîné sur les 15 catégories de MVTec AD. Sur le test, son mAP50 est de 0,35 pour les boîtes et de 0,33 pour les masques. Il manque environ deux défauts sur trois, avec de grands écarts entre catégories : c'est une preuve de concept.
- **MLOps :** une API, une interface, des conteneurs, une intégration continue, un déploiement Blue/Green et une détection de dérive, testés avec le vrai modèle.

**Bilan.** Le point fort du projet est la chaîne complète. Ses points faibles sont le rappel du modèle et l'absence du code d'entraînement dans le dépôt.

## 2. Deep Learning

### Données

| Partition | Images | Saines | Avec défaut | Polygones |
|---|---|---|---|---|
| Entraînement | 3 929 | 3 080 | 849 | 1 271 |
| Validation | 698 | 549 | 149 | 225 |
| Test | 727 | 467 | 260 | 392 |
| **Total** | **5 354** | **4 096** | **1 258** | **1 888** |

**Conversion.** Pour chaque masque, le script extrait les contours extérieurs avec OpenCV, ignore ceux de moins de 5 pixels de surface, simplifie légèrement la forme, puis divise les coordonnées par la largeur et la hauteur. Les trous à l'intérieur d'un défaut ne sont pas conservés.

**Découpage.**

- Images saines d'entraînement de MVTec : 85 % en entraînement, 15 % en validation.
- Images saines de test de MVTec : toutes en test.
- Images avec défaut : environ 70/15/15 pour chaque type de défaut.

Ce protocole est supervisé, alors que MVTec est conçu pour apprendre uniquement à partir d'images saines. **Nos scores ne se comparent donc pas aux classements publiés.**

### Modèle et entraînement
YOLO11n-Seg prédit en un seul passage les boîtes, les scores et les masques. Chaque masque combine 32 formes de base, les prototypes, avec 32 coefficients propres à la détection. La version nano compte 2,86 millions de paramètres.

| Réglage | Valeur enregistrée dans `best.pt` |
|---|---|
| Départ | `yolo11n-seg.pt`, pré-entraîné sur COCO |
| Époques | 50, patience 10 |
| Image, lot | 640, 8 |
| Optimiseur | AdamW, taux initial 0,002, weight decay 0,0005 |
| Poids des pertes | boîte 7,5 ; classe 0,5 ; DFL 1,5 |
| Augmentations | mosaïque (arrêtée pour les 10 dernières époques), retournement horizontal, échelle, translation, couleurs |
| Matériel | un GPU sur Kaggle, environ 1 h 16 |

![Courbes d'entraînement réelles](figures/entrainement.svg)

**Lecture des courbes.** La perte de validation baisse encore à la fin : **aucun signe net de surapprentissage**. Le mAP progresse jusqu'aux dernières époques, avec des oscillations. Un entraînement plus long pourrait donc aider, ce qui reste à tester. La perte d'entraînement est plus haute, en partie parce que les augmentations rendent ces images plus difficiles.

### Résultats

| Métrique | Boîtes, validation | Masques, validation | Boîtes, test | Masques, test |
|---|---|---|---|---|
| Précision | 0,426 | 0,612 | 0,415 | 0,426 |
| Rappel | 0,316 | 0,276 | 0,360 | 0,332 |
| mAP50 | 0,334 | 0,334 | 0,351 | 0,328 |
| mAP50-95 | 0,179 | 0,161 | 0,170 | 0,147 |

- **Rappel de 0,33 :** environ deux défauts sur trois sont manqués. C'est la principale faiblesse.
- **mAP50 proche entre validation et test :** pas de chute nette sur des images nouvelles.
- **Baisse entre mAP50 et mAP50-95 :** les contours précis restent difficiles.

### Résultats par catégorie

Nous avons refait l'évaluation sur les 727 images de test. Les scores globaux enregistrés sont confirmés à 0,002 près. Le détail ci-dessous utilise le seuil de l'application, 0,25. Un défaut est « trouvé » si le masque prédit le recouvre avec un IoU d'au moins 0,5.

![Part des défauts trouvés par catégorie](figures/categories.svg)

| Catégorie | Défauts trouvés | Pièces défectueuses signalées | Pièces saines signalées à tort | mAP50 boîtes | mAP50 masques |
|---|---|---|---|---|---|
| Bois | 31 sur 39 | 13 sur 13 | 1 sur 19 | 0,77 | 0,70 |
| Fermeture éclair | 26 sur 35 | 24 sur 25 | 0 sur 32 | 0,79 | 0,85 |
| Cuir | 12 sur 20 | 16 sur 20 | 0 sur 32 | 0,65 | 0,53 |
| Tapis | 12 sur 21 | 17 sur 20 | 0 sur 28 | 0,72 | 0,62 |
| Carrelage | 10 sur 19 | 13 sur 18 | 0 sur 33 | 0,31 | 0,28 |
| Écrou | 9 sur 24 | 9 sur 17 | 0 sur 22 | 0,43 | 0,43 |
| Comprimé | 12 sur 55 | 13 sur 29 | 0 sur 26 | 0,36 | 0,34 |
| Bouteille | 2 sur 11 | 2 sur 11 | 0 sur 20 | 0,36 | 0,41 |
| Gélule | 2 sur 21 | 2 sur 19 | 0 sur 23 | 0,33 | 0,22 |
| Grille | 4 sur 44 | 7 sur 15 | 0 sur 21 | 0,16 | 0,15 |
| Noisette | 1 sur 28 | 2 sur 16 | 1 sur 40 | 0,28 | 0,22 |
| Câble | 0 sur 28 | 0 sur 21 | 0 sur 58 | 0,24 | 0,21 |
| Vis | 0 sur 27 | 0 sur 23 | 0 sur 41 | 0,18 | 0,19 |
| Transistor | 0 sur 9 | 0 sur 8 | 0 sur 60 | 0,04 | 0,05 |
| Brosse à dents | 0 sur 11 | 0 sur 5 | 0 sur 12 | 0,11 | 0,04 |
| **Total** | **121 sur 392** | **118 sur 260** | **2 sur 467** | **0,35** | **0,33** |

- **La moyenne cache de grands écarts.** Le bois, la fermeture éclair, le cuir et le tapis donnent de bons ou d'assez bons résultats. Pour le câble, la vis, la brosse à dents et le transistor, le modèle ne signale rien.
- **Le modèle est trop prudent.** Il signale 45 % des pièces défectueuses et seulement 0,4 % des pièces saines.
- **Les petits défauts sont les plus difficiles.** Il en trouve 18 % quand ils couvrent moins de 0,5 % de l'image (30 sur 166), contre 40 % pour les autres (91 sur 226).
- **Le nombre d'exemples n'explique pas tout.** La vis a 81 images défectueuses à l'entraînement et aucun défaut trouvé. Le bois en a 40, et 31 défauts trouvés sur 39.

**Choix du seuil de confiance**

Le seuil a été choisi sur la validation, avec une règle simple : signaler le plus de pièces défectueuses possible, avec au plus 1 % de pièces saines signalées à tort. Le résultat est **0,09**. Le curseur de l'application avance par pas de 0,05 : la valeur pratique est donc **0,10**.

| Seuil | Partition | Pièces défectueuses signalées | Pièces saines signalées à tort | Défauts trouvés | Contours corrects |
|---|---|---|---|---|---|
| 0,25, actuel | Validation | 67 sur 149 (45 %) | 0 sur 549 | 67 sur 225 | 67 sur 95 (71 %) |
| **0,10, proposé** | Validation | 92 sur 149 (62 %) | 2 sur 549 | 87 sur 225 | 87 sur 184 (47 %) |
| 0,25, actuel | Test | 118 sur 260 (45 %) | 2 sur 467 | 121 sur 392 | 121 sur 180 (67 %) |
| **0,10, proposé** | Test | **164 sur 260 (63 %)** | **3 sur 467** | 171 sur 392 | 171 sur 380 (45 %) |

- **Gain :** 46 pièces défectueuses de plus sont signalées sur le test, pour une seule fausse alerte de plus.
- **Coût :** plus de la moitié des contours dessinés ne correspondent pas assez bien à un défaut annoté. Le seuil de 0,10 convient donc pour trier les pièces, moins pour mesurer les défauts.
- **Précaution :** l'effet du seuil sur le test avait déjà été observé avant ce choix. La règle et le calcul n'utilisent cependant que la validation.
- **Mise en place :** l'application garde 0,25 pour l'instant. Changer ce seuil demande aussi de refaire la référence du Monitoring.

**Limites.** Certaines catégories comptent très peu de défauts : 9 pour le transistor, 11 pour la bouteille et la brosse à dents. Leurs résultats sont donc peu précis. Les résultats par catégorie et par taille sont reproductibles avec `scripts/evaluate_by_category.py`, et le choix du seuil avec `scripts/find_threshold.py`.

**Hypothèses à tester :** petits défauts réduits par le passage à 640 pixels, 15 produits réunis dans une seule classe, modèle nano, peu d'images avec défaut (849).

### Explicabilité

| Bouteille cassée | Bouteille saine |
|---|---|
| ![Grad-CAM, bouteille cassée](figures/bottle__broken_large__003_gradcam.jpg) | ![Grad-CAM, bouteille saine](figures/bottle__good__000_gradcam.jpg) |

Les cartes sont calculées sur la couche 16, à partir du meilleur score `defect`. Certaines sont diffuses et s'activent aussi sur la pièce saine et sur les bords de l'image.

Pour ne pas juger sur quelques images, nous avons mesuré les cartes des 260 pièces défectueuses du test. La question est simple : le point le plus chaud est-il sur le défaut, avec une marge de 15 pixels ?

| Pièces défectueuses du test | Point chaud sur le défaut | Au hasard |
|---|---|---|
| **Toutes (260)** | **168, soit 65 %** | **7 %** |
| Signalées, score d'au moins 0,25 (118) | 88, soit 75 % | 8 % |
| Non signalées, score inférieur à 0,25 (142) | 80, soit 56 % | 6 % |
| Vis (23) | 7, soit 30 % | 1 % |

- **Le modèle regarde souvent le défaut**, bien plus que le hasard, mais pas toujours.
- **Même sans alerte, il regarde souvent au bon endroit.** Son score est alors trop faible, ce qui confirme l'intérêt d'un seuil plus bas.
- **Limite :** Grad-CAM montre une influence, pas une cause.

![Trois cas réels : trouvé, sous le seuil, manqué](figures/analyse_visuelle.jpg)

Ces mesures sont reproductibles avec `scripts/gradcam_analysis.py`. Images : MVTec AD, licence CC BY-NC-SA 4.0.

### Export ONNX
Le modèle est exporté en opset 12. Sa première sortie, `(1, 37, 8400)`, contient 8 400 candidats de 37 valeurs : 4 pour la boîte, 1 score et 32 coefficients. La seconde, `(1, 32, 160, 160)`, contient les 32 prototypes. Les détections sont identiques à celles de PyTorch sur les images comparées.

## 3. MLOps

![Architecture générale](figures/architecture.svg)

### Versions et expériences

| Outil | Question | Dans le projet |
|---|---|---|
| Git | Quel code ? | Dépôt GitHub, une branche par membre |
| DVC | Quelles données, quel modèle ? | Pointeurs pour le dataset et `best.pt` |
| MLflow | Quels réglages, quels résultats ? | Un run et un modèle en version 1 |

**Reproductibilité :** l'application peut être relancée par un tiers. Le modèle ne peut pas être réentraîné à l'identique tant que le code d'entraînement et le dataset ne sont pas partagés.

### Application

| Route | Rôle |
|---|---|
| `POST /predict` | Détections en JSON |
| `POST /predict/visual` | Image annotée |
| `GET /health` | État du service |
| `GET /metrics` | Requêtes et temps de réponse, format Prometheus |
| `GET /monitoring/status` | État de la dérive |

Le modèle s'exécute dans un fil séparé. Avec 8 clients simultanés, `/health` répond en 3 ms (médiane), contre environ 1,4 seconde avant cette correction. Les images restent analysées une par une.

### Tests, intégration continue et déploiement
- **23 tests :** 21 pour l'API et 2 pour Evidently.
- **3 workflows GitHub Actions :** tests du backend, construction du frontend, images Docker. Ils réussissent sur `main`. Les 2 tests Evidently sont lancés à la main.
- **Blue/Green :** la nouvelle version démarre à côté de l'ancienne. Le trafic bascule après un contrôle de santé. L'ancienne reste allumée, donc on peut renvoyer le trafic vers elle. En revanche, relancer le script vers l'ancienne couleur la reconstruit avec le code et le modèle actuels.

La CI construit les images mais ne les publie pas et ne déploie rien. On parle donc d'**intégration continue**, pas de déploiement continu.

### Monitoring

![Architecture du Monitoring](figures/monitoring.svg)

Chaque prédiction ajoute une ligne à un journal : luminosité, contraste, netteté, bruit, saturation, confiance et classe. L'API compare ensuite les 500 dernières lignes à une référence avec le PSI, une mesure d'écart entre deux distributions. À partir de 0,2, la variable est jugée en dérive.

| Essai avec le vrai modèle | Variables en dérive | Images signalées défectueuses |
|---|---|---|
| 200 variantes normales | 0 sur 10 | 33 |
| 200 variantes assombries et floues | 7 sur 10 | **0** |

**C'est le résultat clé du projet :** avec des images dégradées, l'API répond toujours sans erreur, mais le modèle ne signale plus rien. Seul le Monitoring révèle le problème.

**Limites.** Les images dégradées sont artificielles et proviennent de 6 photos. La qualité réelle et le concept drift ne sont pas mesurés, car il faudrait des labels en production. Aucune alerte n'est envoyée.

## 4. Contributions

Cette répartition vient de l'historique Git.

| Membre | Contribution | Fichiers principaux |
|---|---|---|
| **Ghassen** | Données, entraînement, évaluation, Grad-CAM, ONNX, DVC, MLflow, API, Docker principal, CI, intégration | `convert_mvtec_to_yolo.py`, `gradcam_yolo.py`, `compare_pt_onnx.py`, `inference.py`, `main.py`, `docker-compose.yml` |
| **Sahar** | Tests de l'API, CI du backend, `/metrics`, CORS, Blue/Green, design final | `test_api.py`, `backend-tests.yml`, `server.py`, `deploy_bluegreen.ps1`, `bluegreen_local.py` |
| **Abir** | Journal des prédictions, calcul de dérive, onglet Monitoring, rapport Evidently, repli sur ONNX, documentation | `monitoring.py`, `MonitoringPage.jsx`, `report.py`, `demo_drift.py`, `README.md` |
| **Safwen** | Première interface React, première superposition des masques, historique, webcam, intégration finale | projet Vite, `SegmentationOverlay.jsx`, `WebcamCapture.jsx`, première version de `App.jsx` |

**Répartition de la présentation Deep Learning.** Le modèle a surtout été développé par Ghassen. Chaque membre est responsable d'une partie de l'étude :

| Membre | Partie Deep Learning |
|---|---|
| **Ghassen** | Dataset, préparation, architecture et entraînement de YOLO11n-Seg |
| **Sahar** | Courbes d'entraînement, métriques et analyse des performances |
| **Abir** | Évaluation des prédictions, segmentation et seuil de confiance |
| **Safwen** | Grad-CAM, interprétabilité et analyse des résultats visuels |

L'audit final a corrigé six problèmes, dont le build Docker sous Windows, la bascule Blue/Green et le blocage de l'API. Le détail est dans `reports/audit/AUDIT_TECHNIQUE_INSPECTAI.md`.

## 5. Limites et suite

| Limite | Prochaine étape |
|---|---|
| Rappel trop faible pour une usine | Passer le seuil à 0,10 dans l'application, puis tester des images de 960 pixels et YOLO11s-Seg, un changement à la fois |
| Une seule expérience | Plusieurs entraînements suivis en direct par MLflow |
| Aucune comparaison | Essayer PatchCore ou PaDiM, conçus pour ce type de données |
| Entraînement hors pipeline | Ajouter conversion, entraînement et évaluation à `dvc.yaml` |
| Monitoring sans réaction | Ajouter Prometheus, Grafana et des alertes |
| Historique perdu au rechargement | L'enregistrer côté serveur |
| Données non commerciales | Collecter des images d'usine autorisées |

## 6. Conclusion

InspectAI relie un modèle de segmentation à une application testée, déployable et surveillée. Le modèle reste une première référence, et ses limites sont mesurées. La suite est claire : l'améliorer là où il échoue, puis automatiser le chemin entre un nouvel entraînement et sa mise en service.
