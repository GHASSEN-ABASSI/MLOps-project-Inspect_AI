# InspectAI : rapport technique final

**Détection et segmentation de défauts industriels, avec une chaîne MLOps**

Équipe : Ghassen Abessi, Sahar Tounsi, Abir Toukabri, Safwen Bensidhom. Projet universitaire, décembre 2026.

*Les résultats cités viennent du dépôt ou de tests exécutés le 29 décembre 2026. Ce qui n'a pas été vérifié est signalé.*

## Partie 1 : Présentation générale

### Contexte et problématique
Dans l'industrie, le contrôle visuel est souvent fait par des opérateurs. Il est répétitif et sensible à la fatigue. L'automatiser pose deux questions :

1. Comment localiser un défaut, et pas seulement dire qu'il existe ?
2. Comment savoir, après la mise en service, que le modèle travaille encore dans de bonnes conditions ?

### Objectif et fonctionnalités
InspectAI analyse une photo de pièce, dessine les zones défectueuses et surveille les données reçues.

- Inspection d'une image importée ou prise à la webcam.
- Boîtes, masques, confiance et seuil réglable.
- Tableau de bord et historique de la session.
- Surveillance de la dérive des données.
- Déploiement Docker et bascule Blue/Green.

### Architecture générale

![Architecture générale](figures/architecture.svg)

## Partie 2 : Architecture technique

| Brique | Rôle dans le projet | État vérifié |
|---|---|---|
| Dataset MVTec AD | 5 354 images, 15 catégories | Publié sur Hugging Face, structure vérifiée |
| YOLO11n-Seg | Détection et segmentation, 2,86 M de paramètres | Fonctionne |
| MLflow | Paramètres, métriques, registre | Scripts présents, base d'origine non partagée |
| DVC | Version du dataset et du modèle | Modèle disponible, dataset absent du remote |
| Grad-CAM | Explication visuelle | 20 images produites, interprétation limitée |
| ONNX | Modèle portable | Équivalent à PyTorch |
| FastAPI | API de prédiction et de surveillance | Fonctionne |
| React et Vite | Interface | Fonctionne |
| Docker | Backend, frontend, Blue/Green | Fonctionne après deux corrections |
| GitHub Actions | Tests et constructions | Vert sur `main` |
| Monitoring | Journal, dérive, métriques | Fonctionne, sans alerte ni collecte |

### Routes de l'API

| Route | Rôle |
|---|---|
| `GET /health` | État du service |
| `POST /predict` | Détections en JSON |
| `POST /predict/visual` | Image annotée en PNG |
| `GET /monitoring/status` | État de la dérive |
| `GET /metrics` | Métriques au format Prometheus |

## Partie 3 : Travail de chaque membre

Cette répartition vient de l'historique Git.

| Membre | Commits hors fusions | Responsabilité principale |
|---|---|---|
| Ghassen | 12 | Données, modèle, DVC, MLflow, ONNX, Docker, intégration |
| Sahar | 4 | Tests API, CI backend, métriques, Blue/Green, design final |
| Abir | 5 | Monitoring complet, README et rapport LaTeX |
| Safwen | 16, dont 2 non poussés | Première interface, webcam, historique |

*Le nombre de commits ne mesure pas la quantité de travail.*

### Ghassen : données, modèle et intégration
- **Fichiers :** `scripts/convert_mvtec_to_yolo.py`, scripts de validation, `gradcam_yolo.py`, `compare_pt_onnx.py`, scripts MLflow, `dvc.yaml`, `inference.py`, `main.py`, `Dockerfile.backend`, `docker-compose.yml`, workflows CI et Docker.
- **Technologies :** Ultralytics, OpenCV, DVC, MLflow, ONNX Runtime, FastAPI, Docker.
- **Travail :** conversion des masques en polygones, modèle entraîné sur Kaggle, export ONNX, API, puis fusion et réparation des contributions de l'équipe.
- **Intégration :** son modèle et son API sont utilisés par toutes les autres parties.
- **Tests :** équivalence ONNX confirmée sur 39 images, dataset sans doublon.
- **À compléter :** code d'entraînement, envoi du dataset dans DVC, partage de la base MLflow.

### Sahar : qualité, déploiement et design
- **Fichiers :** `backend/tests/test_api.py`, `test_metrics.py`, `backend-tests.yml`, `server.py`, `docker-compose.bluegreen.yml`, `deploy_bluegreen.ps1`, `bluegreen_local.py`, version finale de `App.jsx` et `App.css`.
- **Technologies :** Pytest, prometheus-client, Nginx, PowerShell, GitHub Actions, React.
- **Travail :** tests avec un modèle simulé, CORS et `/metrics` ajoutés sans modifier `main.py`, bascule entre deux versions, design « Dark Premium ».
- **Intégration :** `server.py` est le point d'entrée en production et accueille la route de Monitoring.
- **Tests :** Blue/Green local validé. Deux corrections apportées pendant l'audit : la bascule Docker et les URL inconnues dans `/metrics`.
- **À savoir :** le `docker-compose.yml` principal est de Ghassen, le Compose Blue/Green est de Sahar.

### Abir : Monitoring
- **Fichiers :** `backend/app/monitoring.py`, `MonitoringPage.jsx`, `src/monitoring/report.py`, scripts de démonstration, tests associés, `README.md`, `docs/rapport.tex`.
- **Technologies :** NumPy, SciPy, Evidently, pandas, React.
- **Travail :** journal des prédictions, calcul de dérive, route API, onglet, rapport visuel, et utilisation d'ONNX si `best.pt` est absent.
- **Intégration :** relie le modèle de Ghassen, le serveur de Sahar et l'interface.
- **Tests :** chaîne complète validée dans Docker. Deux corrections apportées pendant l'audit : le calcul du PSI et la taille de l'essai.
- **À savoir :** `/metrics` a été créé par Sahar, avant la branche d'Abir.

### Safwen : interface utilisateur
- **Fichiers :** projet Vite initial, `WebcamCapture.jsx`, première version de `App.jsx`, historique et vue détaillée.
- **Technologies :** React, Vite, API webcam du navigateur.
- **Travail :** premières pages, prédictions simulées pour avancer sans backend, webcam, historique avec image.
- **Intégration :** la webcam est toujours utilisée. `App.jsx` a ensuite été largement réécrit : l'historique y est resté, mais sans l'image.
- **Travail non intégré :** sa branche locale contient un historique conservé après rechargement, un verdict PASS/FAIL et la correction de l'orientation des photos. Elle est en conflit avec `Abir` sur 4 fichiers.

### Points de rencontre

| Zone | Situation |
|---|---|
| `App.jsx`, `App.css` | Modifiés par les quatre membres ou presque : principal risque de conflit |
| `SegmentationOverlay.jsx` | Créé séparément par Safwen et Ghassen, puis fusionné |
| `inference.py` | Abir et Safwen ont chacun ajouté une façon d'utiliser ONNX |
| Workflows | Deux workflows vérifient le backend, l'un avec tests, l'autre pour la syntaxe |

## Partie 4 : Deep Learning

### Préparation des données
MVTec AD fournit des images saines et des images défectueuses avec un masque. Chaque masque est converti en polygones, avec une seule classe : `defect`.

| Ensemble | Images | Saines | Avec défaut |
|---|---|---|---|
| Entraînement | 3 929 | 3 080 | 849 |
| Validation | 698 | 549 | 149 |
| Test | 727 | 467 | 260 |
| **Total** | **5 354** | **4 096** | **1 258** |

Les images avec défaut sont réparties à environ 70/15/15 pour chaque type de défaut, avec une graine fixe. La comparaison des empreintes ne montre aucune image commune entre les ensembles.

### Entraînement

| Paramètre | Valeur |
|---|---|
| Modèle de départ | `yolo11n-seg.pt`, préentraîné |
| Époques | 50 demandées et exécutées |
| Taille d'image, lot | 640, 8 |
| Optimiseur, taux | AdamW, 0,002 |
| Patience | 10 |
| Matériel | GPU Kaggle, environ 1 h 16 |

Ces valeurs ont été relues dans `best.pt`.

### Résultats

| Métrique | Boîtes, validation | Masques, validation | Boîtes, test | Masques, test |
|---|---|---|---|---|
| Précision | 0,426 | 0,612 | 0,415 | 0,426 |
| Rappel | 0,316 | 0,276 | 0,360 | 0,332 |
| mAP50 | 0,334 | 0,334 | 0,351 | 0,328 |
| mAP50-95 | 0,179 | 0,161 | 0,170 | 0,147 |

**Lecture :** sur le test, environ une zone de défaut sur trois est retrouvée, et un peu moins d'une alerte sur deux est correcte. Le modèle est une preuve de concept, pas un outil de production.

Causes possibles, à vérifier : peu d'images avec défaut (849 en entraînement), défauts très petits, 15 produits différents réunis dans une classe, et plus petit modèle de la famille YOLO11.

### Explicabilité
Grad-CAM met en évidence les zones qui influencent un score. Nos cartes sont diffuses et s'activent aussi sur des pièces saines. Elles illustrent la méthode, sans prouver que le modèle regarde le défaut. Les masques prédits sont ici plus utiles pour localiser.

### Export ONNX
Sur 39 images, PyTorch et ONNX donnent les mêmes 19 détections, aux mêmes positions. ONNX a été environ deux fois plus rapide sur le processeur du poste de test (110 ms contre 235 ms, mesure indicative).

## Partie 5 : MLOps

| Besoin | Outil | Réalité du projet |
|---|---|---|
| Version du code | Git, GitHub | Branches par membre et pull requests |
| Version des données | DVC | Pointeurs corrects, dataset à envoyer |
| Suivi des expériences | MLflow | Rempli après l'entraînement |
| Registre de modèles | MLflow | Script présent, version 1, non relié à l'API |
| Pipeline | DVC | Une étape : validation du dataset |
| Conteneurs | Docker | Backend et frontend, contrôle de santé |
| Intégration continue | GitHub Actions | Tests, build frontend, images Docker |
| Déploiement | Blue/Green | Bascule validée, lancée à la main |

**Reproductibilité.** Le code, les paramètres et l'empreinte des données sont versionnés. Il manque le code d'entraînement et le dataset dans le remote DVC. Un autre étudiant peut donc relancer l'application, mais pas refaire le modèle à l'identique.

**Intégration continue.** La CI construit les images mais ne les publie pas, et elle ne déploie rien. On parle donc d'intégration continue, pas de déploiement continu.

## Partie 6 : Monitoring

### Pourquoi
Un modèle peut se tromper sans que rien ne tombe en panne. Dans notre essai, 200 images assombries et floues font passer le nombre d'images signalées de 33 à **0**, alors que l'API répond toujours normalement. Le Monitoring sert à voir ce type de situation.

### Outils réellement utilisés

| Outil | Usage | Présent |
|---|---|---|
| Journal CSV | Une ligne par prédiction | Oui |
| NumPy, SciPy | PSI, Kolmogorov-Smirnov, chi² | Oui |
| Evidently | Rapport HTML, à la demande | Oui |
| prometheus-client | Exposition de `/metrics` | Oui |
| Serveur Prometheus, Grafana | Collecte et tableaux de bord | **Non** |
| Alertes, réentraînement | Réaction automatique | **Non** |

### Architecture et parcours d'une requête

![Architecture du Monitoring](figures/monitoring.svg)

1. React envoie l'image à FastAPI, à travers Nginx ou Vite.
2. YOLO renvoie les détections.
3. L'API enregistre la luminosité, le contraste, la netteté, le bruit, la saturation, la confiance et la classe.
4. Le middleware compte la requête et sa durée.
5. `/monitoring/status` compare la référence aux 500 dernières prédictions.
6. L'onglet affiche la part de variables en dérive, le PSI maximal et une recommandation.

### Calcul et seuils
Le PSI mesure l'écart entre deux répartitions. À partir de 0,2, la variable est considérée en dérive. Il faut au moins 200 lignes de chaque côté. En dessous, le hasard suffit à déclencher l'alerte : 100 % de fausses alertes avec 40 images dans nos simulations, 5 % avec 200.

### Résultats des tests

| Essai avec le vrai modèle | Variables en dérive | Conclusion affichée |
|---|---|---|
| 200 images normales | 0 / 10 | Modèle stable |
| 200 images dégradées | 7 / 10 | Réentraînement recommandé |
| 40 images normales | 3 / 10 | Fausse alerte, corrigée |

Evidently confirme les deux premiers résultats. Le parcours complet a aussi été vérifié dans Docker, depuis le navigateur.

### Limites
- Le concept drift et la qualité réelle ne sont pas mesurés, faute de labels en production.
- Une variable est en double et deux sont toujours à `unknown`.
- Le seuil choisi par l'utilisateur influence le journal.
- La règle des 30 % est sans effet, car un seul PSI élevé suffit.
- Les essais utilisent des images dégradées artificiellement.

Le détail est dans `MONITORING_DEEP_DIVE.md`.

## Partie 7 : Résultats de l'audit

| Catégorie | Éléments |
|---|---|
| **Validé** | API, segmentation, ONNX, structure du dataset, interface, journal, dérive, Docker, Blue/Green, tests |
| **Partiel** | DVC, MLflow, Grad-CAM, historique, CI, métriques Prometheus |
| **Absent** | Code d'entraînement, serveur Prometheus, Grafana, alertes, réentraînement |
| **Non vérifié** | Métriques de test recalculées, base MLflow d'origine, webcam physique, accès S3 |

### Corrections effectuées

| Problème | Effet | Correction |
|---|---|---|
| `frontend/.dockerignore` absent | Build Docker impossible sous Windows | Fichier ajouté |
| Variable PowerShell mal écrite | Proxy Blue/Green arrêté | Script corrigé |
| Essai de dérive à 40 images | Fausse alerte systématique | 200 images |
| PSI insensible aux confiances nulles | Dérive invisible | Classes corrigées, test ajouté |
| Une métrique par URL inconnue | Mémoire non bornée | Étiquette unique, test ajouté |
| Inférence dans la boucle principale | API figée pendant chaque analyse | Fil dédié au modèle, test ajouté |

### Tests
21 tests backend et 2 tests Evidently réussissent, sous Python 3.11 et 3.14. Reste en échec : la conservation de l'historique.

La liste complète des problèmes est dans `AUDIT_TECHNIQUE_INSPECTAI.md`.

## Partie 8 : Guide de lancement

| Partie | Commande, depuis la racine |
|---|---|
| Installation | `python -m pip install -r requirements.txt` puis `npm --prefix frontend install` |
| Backend | `python -m uvicorn backend.app.server:app --port 8000` |
| Frontend | `npm --prefix frontend run dev`, puis http://127.0.0.1:5173 |
| Essai du Monitoring | `python -m scripts.fill_monitoring` |
| Démonstration simulée | `python -m scripts.demo_drift` |
| Docker Compose | `docker compose up --build`, puis http://localhost:5173 |
| Tests | `python -m pytest` et `python -m pytest tests/monitoring` |

Détails et dépannage : `GUIDE_LANCEMENT_INSPECTAI.md`.

## Partie 9 : Préparation à la soutenance

### Données et versionnement

**1. Quelle différence entre Git et DVC ?**
Git versionne le code et les petits fichiers texte. DVC versionne les gros fichiers : Git garde un pointeur avec une empreinte, et le fichier est stocké ailleurs. Ici, `best.pt.dvc` fait 95 octets et désigne un modèle de 6 Mo.

**2. Que se passe-t-il si je fais `dvc pull` aujourd'hui ?**
Avec les clés S3, le modèle peut être récupéré. Le dataset non : le remote ne contient pour l'instant que `best.pt`. Le dataset est publié séparément sur Hugging Face et doit encore être envoyé avec `dvc push`.

**3. Quelle différence entre DVC et MLflow ?**
DVC répond à « avec quelles données et quels fichiers ? ». MLflow répond à « avec quels paramètres et quels résultats ? ». Ils se complètent.

**4. Avez-vous suivi l'entraînement en direct avec MLflow ?**
Non. L'entraînement a eu lieu sur Kaggle, puis les paramètres et métriques ont été enregistrés après coup. Les paramètres ont été vérifiés dans `best.pt`. La prochaine étape est d'activer MLflow pendant l'entraînement.

**5. À quoi sert le Model Registry ?**
À donner un nom et une version à un modèle, et à savoir lequel est en service. Notre script crée la version 1, mais l'API charge encore le fichier local.

**6. Votre projet est-il reproductible ?**
L'application, oui. L'entraînement, partiellement : les paramètres et l'empreinte des données sont connus, mais le code d'entraînement n'est pas dans le dépôt.

**7. Y a-t-il une fuite entre entraînement et test ?**
Non détectée. Des noms de fichiers sont identiques, car MVTec réutilise sa numérotation, mais les 5 354 contenus sont tous différents.

### Modèle

**8. Pourquoi la segmentation plutôt que la classification ?**
La classification dit seulement qu'une pièce est défectueuse. La segmentation montre où et sur quelle surface. MVTec fournit les masques nécessaires.

**9. Pourquoi YOLO11n-Seg ?**
Il prédit boîtes et masques en un seul passage, il est léger et s'exécute sur un processeur. La contrepartie est une précision plus faible que celle d'un modèle plus grand.

**10. Pourquoi une seule classe ?**
Les types de défauts sont nombreux et ont peu d'exemples chacun. Une classe unique simplifie l'apprentissage, mais ne donne pas le type du défaut.

**11. Que signifient précision, rappel et mAP ?**
Précision : part des alertes correctes. Rappel : part des défauts retrouvés. mAP50 : qualité moyenne sur tous les seuils de confiance, avec un recouvrement d'au moins 50 %. mAP50-95 : même mesure, avec des recouvrements plus exigeants.

**12. Quelle métrique compte le plus ici ?**
Le rappel, car un défaut manqué part chez le client. Le nôtre est de 0,33 pour les masques.

**13. Pourquoi les résultats sont-ils faibles, et que feriez-vous ?**
Il y a peu d'exemples de défauts, souvent petits, sur 15 produits. Nous testerions une image plus grande, un modèle plus grand et un seuil choisi sur la validation, avec une analyse par catégorie. Une approche de détection d'anomalies, entraînée sur les pièces saines, serait aussi adaptée à MVTec.

**14. Baisser le seuil de confiance règle-t-il le problème ?**
Non. On retrouve plus de défauts, mais avec plus de fausses alertes. Le seuil déplace l'équilibre, il n'améliore pas le modèle.

**15. Que montre Grad-CAM ?**
Les zones qui influencent le score de la classe `defect`. Nos cartes sont diffuses : elles aident à discuter du modèle, elles ne constituent pas une preuve.

**16. Pourquoi ONNX, et comment l'avez-vous validé ?**
Pour exécuter le modèle sans dépendre de PyTorch. Nous avons comparé les deux versions sur les mêmes images : mêmes détections et mêmes positions sur 39 images.

### Application et déploiement

**17. Comment le frontend et le backend communiquent-ils ?**
React appelle `/api`. Vite en développement, ou Nginx dans Docker, retire ce préfixe et transmet à FastAPI. Le navigateur reste sur une seule adresse. CORS sert aux appels directs à l'API.

**18. Les résultats affichés sont-ils réels ?**
Oui, ils viennent de `/predict`. Le fichier de prédictions simulées des débuts n'est plus importé. Seul le bouton « Show example data » du Monitoring montre des valeurs fictives, avec un bandeau d'avertissement.

**19. Comment testez-vous l'API sans le modèle ?**
Pytest remplace YOLO par un objet simulé. Les tests sont rapides, mais ne vérifient pas la qualité des prédictions. L'audit a ajouté des essais avec le vrai modèle.

**20. Que fait votre CI/CD ?**
Elle lance les tests, construit le frontend et les images Docker. Elle ne déploie pas : la mise en service reste manuelle.

**21. Qu'est-ce que le Blue/Green ?**
Deux versions tournent en parallèle. On vérifie la nouvelle, puis Nginx lui envoie le trafic. En cas de problème, on revient à l'ancienne.

**22. Votre API tient-elle la charge ?**
Elle reste disponible, mais son débit est limité. Le modèle tourne dans un fil dédié : avec 8 clients, la réponse médiane de `/health` est de 3 ms, contre environ 1,4 seconde avant cette correction. En revanche, les images sont analysées une par une : avec 8 clients, chacun attend environ 1,7 seconde sur notre poste. Pour aller plus vite, il faudrait utiliser ONNX, un GPU ou plusieurs instances.

### Monitoring

**23. Quelle différence entre monitoring système et monitoring ML ?**
Le premier vérifie que le service répond : requêtes, erreurs, latence. Le second vérifie que les données et les prédictions restent normales. Un service peut répondre parfaitement et donner de mauvaises prédictions.

**24. Quelle différence entre data drift et concept drift ?**
Data drift : les images changent, par exemple un éclairage plus faible. Concept drift : la définition du défaut change, par exemple une rayure auparavant acceptée devient refusée. Nous mesurons le premier. Le second demande des labels.

**25. Qu'est-ce que le PSI ?**
Une mesure d'écart entre deux répartitions. On découpe la référence en classes et on compare les proportions. Au-dessous de 0,1, l'écart est faible. À partir de 0,2, il est jugé important.

**26. Pourquoi au moins 200 observations ?**
Avec 40 images, le hasard suffit à dépasser 0,2 : 100 % de fausses alertes dans nos simulations, contre 5 % avec 200.

**27. Une dérive oblige-t-elle à réentraîner ?**
Non. Il faut d'abord chercher la cause. Si la caméra est sale, il faut la nettoyer. L'interface recommande, l'humain décide.

**28. Comment fonctionnent Prometheus et Grafana, et les utilisez-vous ?**
Prometheus lit régulièrement `/metrics` et conserve l'historique. Grafana l'affiche et peut alerter. Notre API expose `/metrics`, mais ces deux serveurs ne sont pas installés. C'est une amélioration prévue.

**29. Pourquoi Evidently si vous calculez déjà le PSI ?**
Notre calcul alimente l'interface en direct. Evidently produit un rapport détaillé et sert de contrôle indépendant : les deux ont donné les mêmes conclusions sur nos essais à 200 images.

**30. Comment mesurer la qualité réelle en production ?**
En faisant vérifier un échantillon d'images par un opérateur, puis en recalculant précision et rappel. Cette collecte n'existe pas encore.

### Équipe

**31. Comment vos parties s'intègrent-elles ?**
Le modèle de Ghassen est servi par l'API. Le serveur de Sahar l'enveloppe avec les métriques. Le Monitoring d'Abir journalise chaque prédiction. L'interface, commencée par Safwen et redessinée par Sahar, affiche le tout.

**32. Quelle a été la principale difficulté d'intégration ?**
`App.jsx`, modifié par presque tous. Des fonctions de Safwen y ont été perdues ou attendent encore d'être intégrées. Des composants plus petits et des fusions plus fréquentes auraient limité les conflits.

## Partie 10 : Conclusion

InspectAI relie un modèle de segmentation, une API, une interface, des conteneurs et une surveillance des données. La chaîne complète a été vérifiée avec le vrai modèle.

**Points forts :** segmentation intégrée à une interface claire, export ONNX fidèle, dataset propre, tests automatiques, détection de dérive reliée à l'application.

**Limites :** rappel insuffisant pour l'industrie, entraînement non reproductible depuis le dépôt, surveillance sans alerte ni mesure de la qualité réelle.

**Priorités :**

1. Ajouter le code d'entraînement et envoyer le dataset dans DVC.
2. Améliorer le rappel, avec une analyse par catégorie.
3. Intégrer le travail de Safwen et augmenter le débit d'inférence.
4. Installer Prometheus et Grafana, puis définir des alertes.
5. Recueillir des labels en production pour mesurer la qualité réelle.
