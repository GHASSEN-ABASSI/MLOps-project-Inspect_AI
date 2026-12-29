# InspectAI : discours de soutenance

**Deux présentations en ligne : Deep Learning et MLOps**

## Mode d'emploi

Chaque membre a deux textes : un pour chaque module. En MLOps, chacun parle de son propre travail. En Deep Learning, le sujet est partagé en quatre parties : chacun explique la sienne et dit « nous » pour le travail de l'équipe.

| Membre | Deep Learning | MLOps |
|---|---|---|
| Ghassen | 2 min 45 | 3 min |
| Sahar | 3 min | 2 min 45 |
| Abir | 2 min 45 | 2 min 45 |
| Safwen | 3 min 15 | 2 min 30 |
| **Total** | **11 min 45** | **11 min** |
| *Sans les passages code* | *9 min 45* | *8 min* |

*Durées calculées à 130 mots par minute, sans les démonstrations. Si le temps est limité, retirez d'abord les passages marqués « Facultatif », puis les « Passage code ».*

**Pour une présentation en ligne :**

- Ghassen partage son écran pendant toute la présentation et lance les démonstrations. Il n'y a pas de diapositives : tout est montré dans l'interface, le code et le terminal. Les autres disent « Ghassen, la suite » pour changer d'écran.
- Coupez les micros, sauf celui de la personne qui parle.
- Ne lisez pas le texte mot à mot : gardez les idées et les chiffres.
- Prévoyez des captures d'écran en secours.

# Présentation 1 : Deep Learning

## Ghassen, dataset, préparation, architecture et entraînement (Deep Learning)

> **Affichez :** interface, page Dashboard, puis dans VS Code les images `demo/hazelnut__good__000.png` (saine) et `demo/hazelnut__hole__005.png` (défaut).

Bonjour à toutes et à tous. Nous vous présentons InspectAI. Notre question est simple : un réseau de neurones peut-il repérer un défaut sur la photo d'une pièce industrielle, et en dessiner le contour ?

Je présente les données et l'entraînement. Sahar analysera les courbes et les performances. Abir expliquera comment on évalue une prédiction et comment on choisit le seuil. Safwen montrera ce que le modèle regarde.

> **Affichez :** `scripts/convert_mvtec_to_yolo.py`, lignes 148 à 180 : la séparation des images.

Nous utilisons MVTec AD : quinze catégories industrielles et 5 354 images. Nous en avons 3 929 pour l'entraînement, 698 pour la validation et 727 pour le test. Seules 1 258 images montrent un défaut. Les autres apprennent au modèle à ne rien signaler.

MVTec est conçu pour apprendre uniquement sur des pièces saines. Nous l'utilisons autrement, de façon supervisée. Nos scores ne se comparent donc pas aux classements publiés.

> **Affichez :** `scripts/convert_mvtec_to_yolo.py`, lignes 35 à 86.

*Passage code :* MVTec fournit des masques, mais YOLO attend des polygones. `findContours` cherche les contours extérieurs : trois rayures donnent trois objets. Les contours de moins de cinq pixels sont ignorés. Puis `approxPolyDP` retire les points inutiles, avec une tolérance de 0,2 % du périmètre. Enfin, les coordonnées sont ramenées entre zéro et un, pour rester valables à toutes les tailles.

> **Affichez :** terminal, `python -m scripts.demo_dl model`.

Le modèle est YOLO11n-Seg. Le backbone extrait les caractéristiques. Le neck combine plusieurs échelles. La head prédit les boîtes, les scores et les masques. En bas, vous voyez sa sortie : 8 400 candidats de 37 valeurs, et 32 prototypes. Un masque est une combinaison de ces 32 formes de base. La version nano compte moins de trois millions de paramètres et fonctionne sur un simple processeur.

Nous partons de poids déjà entraînés sur COCO : c'est le transfer learning. Le réseau connaît déjà des bords et des textures, et il s'adapte à nos défauts.

> **Affichez :** terminal, `python -m scripts.demo_dl training`, partie haute : les réglages.

L'entraînement a duré environ une heure et quart, sur un GPU Kaggle : cinquante époques, des images de 640 pixels, des lots de huit et l'optimiseur AdamW. L'augmentation de données varie les images : retournement, échelle, couleur, et la mosaïque, qui assemble quatre images. La mosaïque s'arrête pour les dix dernières époques.

Le modèle a-t-il bien appris ? Sahar va lire les courbes.

## Sahar, courbes d'entraînement, métriques et performances (Deep Learning)

> **Ghassen affiche :** `figures/entrainement.svg`, ouvert dans le navigateur.

Merci. Une courbe d'entraînement répond à deux questions : le modèle apprend-il, et est-ce qu'il généralise ?

À gauche, la perte mesure l'erreur. Elle baisse sur l'entraînement, mais aussi sur la validation, c'est-à-dire sur des images que le réseau n'utilise pas pour apprendre. Si la perte de validation remontait, ce serait un signe de surapprentissage. Ici, elle baisse encore à la fin : nous n'en voyons pas de signe net.

À droite, le mAP50 des boîtes part de 0,01 à la première époque. Il atteint 0,10 à l'époque vingt-cinq, puis 0,33 à l'époque quarante-six. Plus des deux tiers du progrès arrivent donc dans la seconde moitié. Le modèle gardé est celui de l'époque quarante-six, le meilleur sur la validation. Un entraînement plus long pourrait aider, mais nous ne l'avons pas testé.

> **Dites « Ghassen, la suite ». Ghassen affiche :** terminal, `python -m scripts.demo_dl results`, première ligne : ALL.

Voici les résultats sur le test. La précision dit : parmi les défauts annoncés, combien sont vrais ? Le rappel dit : parmi les vrais défauts, combien sont trouvés ? Le mAP50 résume les deux pour tous les seuils de confiance.

Le mAP50 est de 0,35 pour les boîtes et de 0,33 pour les masques. Le rappel des masques est de 0,33 : le modèle manque environ deux défauts sur trois. C'est une preuve de concept, pas un outil prêt pour l'usine. En revanche, la validation donne 0,33 pour les boîtes, et le test 0,35 : le modèle garde son niveau sur des images nouvelles.

> **Dites « Ghassen, la suite ». Ghassen affiche :** `scripts/evaluate_by_category.py`, lignes 63 à 77, puis 112 à 115.

*Passage code :* une moyenne ne suffit pas pour comprendre. Ce script appelle `model.val`, l'évaluation officielle d'Ultralytics, une fois pour tout le test, puis une fois par catégorie. Il lit quatre valeurs pour les boîtes et pour les masques. Ensuite, `size_of` classe chaque défaut selon la part de l'image qu'il couvre : moins de 0,5 %, moins de 2 %, ou plus. On peut alors voir où le modèle échoue, et pas seulement combien de fois.

> **Dites « Ghassen, la suite ». Ghassen affiche :** le même terminal, toutes les catégories.

Les écarts sont grands. Au seuil de l'application, le modèle trouve 31 défauts sur 39 sur le bois, et 26 sur 35 sur les fermetures éclair. Mais il n'en trouve aucun sur les vis, les câbles, les brosses à dents et les transistors. La taille compte : il trouve 18 % des petits défauts, contre 40 % des autres.

Le nombre d'exemples n'explique pas tout : la vis a 81 images défectueuses à l'entraînement, et le bois seulement 40.

J'ai parlé de défauts « trouvés ». Abir va expliquer ce que cela veut dire exactement.

## Abir, évaluation des prédictions, segmentation et seuil (Deep Learning)

> **Ghassen affiche :** interface, onglet Inspection, avec `tile__oil__004.png` déjà analysée au seuil 0,25 : un défaut.

Merci. Le modèle ne répond pas seulement oui ou non. Pour chaque défaut, il donne une boîte, un score de confiance et un masque. Ici, la tache d'huile est trouvée avec un score de 0,52. Il faut maintenant une règle pour décider si une prédiction est correcte.

Cette règle est l'IoU : la surface commune entre le masque prédit et le masque annoté, divisée par leur surface totale. Une IoU de un est parfaite. Nous acceptons une prédiction à partir de 0,5. Il y a alors trois cas. Le défaut est bien trouvé : c'est un vrai positif. Le modèle invente un défaut ou dessine mal son contour : c'est un faux positif. Le modèle oublie un défaut : c'est un faux négatif.

> **Dites « Ghassen, la suite ». Ghassen affiche :** `scripts/evaluate_by_category.py`, lignes 37 à 52.

*Passage code :* voici cette règle dans le code. `p` et `t` sont deux masques de pixels. `p & t` donne l'intersection, et `p | t` l'union. On commence par les prédictions les plus sûres. Chacune prend le vrai défaut qui lui ressemble le plus. L'ensemble `found` empêche de compter deux fois le même défaut : une seconde prédiction au même endroit devient un faux positif.

Au seuil de 0,25, le modèle dessine 180 masques sur le test, et 121 sont corrects, soit 67 %. Quand il parle, il a donc assez souvent raison. Son problème est qu'il se tait trop.

> **Dites « Ghassen, la suite ». Ghassen affiche :** interface, onglet Inspection : charger `hazelnut__hole__005.png`, seuil 0,25.

Voyons-le en direct.

> **Dites « Ghassen, tu peux lancer l'analyse ». Résultat attendu : aucun défaut.**

Cette noisette a un trou, mais rien n'est signalé. Sa confiance est de 0,22, juste sous le seuil.

> **Dites « Ghassen, tu peux baisser le seuil à 0,10 et relancer ». Résultat attendu : un défaut.**

Avec un seuil plus bas, le défaut apparaît.

> **Dites « Ghassen, la suite ». Ghassen affiche :** terminal, `python -m scripts.demo_dl threshold`.

Quel est le bon seuil ? Nous l'avons choisi sur la validation, avec une règle : signaler le plus de pièces défectueuses, avec au plus 1 % de fausses alertes. Le résultat est 0,09, soit 0,10 sur le curseur. Sur le test, nous passons de 45 à 63 % de pièces défectueuses signalées, avec trois fausses alertes au lieu de deux, sur 467 pièces saines.

Il y a un prix : les masques corrects passent de 67 à 45 %. Un seuil bas est donc utile pour trier les pièces, mais moins pour mesurer un défaut.

Le modèle avait donc vu ce trou. Mais que regarde-t-il vraiment ? Safwen va nous le montrer.

## Safwen, Grad-CAM, interprétabilité et résultats visuels (Deep Learning)

> **Ghassen affiche :** dans VS Code, `reports/gradcam/bottle__broken_large__003_gradcam.jpg`, puis `bottle__good__000_gradcam.jpg`.

Merci. Un réseau de neurones donne une réponse, mais pas d'explication. Or, il peut avoir raison pour une mauvaise raison, par exemple en regardant le fond de l'image. Nous utilisons donc Grad-CAM.

Le principe est le suivant. On prend le score du défaut et on calcule son gradient sur une couche du réseau. Ce gradient dit quelles zones font monter le score. Les zones rouges ont le plus d'influence, les zones bleues très peu.

Les premières cartes, sur vingt bouteilles, étaient difficiles à lire. Certaines s'activent presque partout, même sur une bouteille saine. En regardant seulement quelques images, on peut se tromper dans les deux sens. Il fallait donc mesurer.

> **Dites « Ghassen, la suite ». Ghassen affiche :** `scripts/gradcam_analysis.py`, lignes 26 à 42.

*Passage code :* la fonction `register_forward_hook` récupère les cartes de la couche 16 pendant le passage de l'image. On garde ensuite le meilleur score parmi les 8 400 candidats, et `autograd.grad` calcule son gradient. La moyenne du gradient donne un poids à chaque carte. On les additionne, puis `relu` garde seulement les influences positives. Enfin, on agrandit le résultat à la taille de l'image.

> **Dites « Ghassen, la suite ». Ghassen affiche :** terminal, `python -m scripts.demo_dl gradcam`.

Nous avons fait ce calcul sur les 260 pièces défectueuses du test. Le point le plus chaud tombe sur le défaut dans 65 % des cas. Un point au hasard n'y tomberait que dans 7 % des cas. Le modèle a donc bien appris à regarder les défauts, même si ce n'est pas toujours vrai.

Le résultat le plus intéressant concerne les pièces que le modèle ne signale pas. Même là, le point le plus chaud est sur le défaut dans 56 % des cas. Souvent, le modèle regarde donc au bon endroit, mais sans être assez sûr. Cela confirme l'intérêt du seuil plus bas présenté par Abir.

> **Dites « Ghassen, la suite ». Ghassen affiche :** dans VS Code, `figures/analyse_visuelle.jpg`, les trois lignes.

Voici trois exemples réels. Sur le carrelage, la tache d'huile est trouvée, et le contour suit bien le défaut. Sur la noisette, la chaleur est sur le trou, mais le score reste à 0,22. Sur la vis, la rayure est minuscule, et le modèle regarde le filetage. Pour les vis, le point chaud n'est correct que dans 30 % des cas : ici, baisser le seuil ne suffira pas.

> **Dites « Ghassen, la suite ». Ghassen affiche :** interface, page Dashboard.

Ces images nous donnent deux directions. Pour les défauts vus mais trop peu sûrs, il faut un meilleur seuil et un entraînement plus long. Pour les défauts jamais regardés, il faut plus de détails : des images plus grandes, ou un modèle comme YOLO11s-Seg.

Pour conclure, nous avons préparé des données, entraîné un réseau, mesuré ses performances, réglé sa décision et vérifié ce qu'il regarde. Le modèle reste modeste, mais nous savons où il échoue, et souvent pourquoi.

Merci de votre attention. Nous sommes prêts à répondre à vos questions.

# Présentation 2 : MLOps

## Ghassen, ouverture, versions et conteneurs (MLOps)

> **Affichez :** interface, page Dashboard, puis dans VS Code les dossiers du projet : `backend`, `frontend`, `models`, `scripts`.

Bonjour à toutes et à tous. Nous vous présentons InspectAI, une application qui détecte les défauts de pièces industrielles sur des photos. Aujourd'hui, nous parlons moins du modèle que de tout ce qui l'entoure : comment le versionner, le tester, le déployer et le surveiller.

En une phrase, le modèle est un YOLO11n-Seg entraîné sur MVTec AD. Il manque environ deux défauts sur trois : c'est une preuve de concept. Mais une chaîne MLOps sert justement à pouvoir le remplacer proprement par un meilleur.

J'ai travaillé sur les données, le modèle, l'API, Docker et l'intégration des contributions de l'équipe.

Commençons par les versions. Git garde le code. DVC garde les gros fichiers : dans Git, il ne reste qu'un petit pointeur avec une empreinte. Par exemple, notre modèle pèse six mégaoctets, mais son pointeur seulement 95 octets. MLflow garde les réglages, les métriques et la version du modèle.

> **Affichez :** `models/best.pt.dvc`, `dvc.yaml`, puis `scripts/register_inspectai_model.py`.

Je précise ce qui n'est pas terminé. L'entraînement a eu lieu sur Kaggle, et MLflow a été rempli ensuite. Notre pipeline DVC contient une étape, la validation du dataset. Et le dataset doit encore être envoyé dans le stockage DVC. L'application est donc reproductible, mais pas encore l'entraînement.

> **Affichez :** `docker-compose.yml`, puis la page Actions du dépôt sur GitHub.

L'API FastAPI charge le modèle et renvoie les défauts en JSON. L'ensemble tourne dans deux conteneurs : un pour l'API, un pour l'interface servie par Nginx. Une seule commande, `docker compose up`, lance le tout. Un contrôle de santé vérifie que l'API répond.

> **Affichez :** `backend/app/main.py`, lignes 16 à 17, puis 57 à 90.

*Passage code :* ce passage règle un problème de concurrence. FastAPI traite les requêtes dans une boucle unique. Au départ, YOLO s'exécutait dans cette boucle et la bloquait : avec huit clients, même `/health` attendait plus d'une seconde. Lors de l'audit final, nous avons déplacé l'inférence dans un fil séparé avec `run_in_executor`. La boucle reste libre, et `/health` répond en trois millisecondes. Nous gardons volontairement un seul fil, car le même objet YOLO ne doit pas être utilisé par deux fils à la fois. Les images attendent donc leur tour. Et si l'écriture du journal échoue, l'utilisateur reçoit quand même sa prédiction.

J'ai aussi mis en place deux workflows GitHub Actions. À chaque mise à jour de `main`, ils construisent l'interface et les images Docker. Si une construction échoue, nous le savons tout de suite.

Sahar va maintenant présenter les tests et le déploiement.

## Sahar, tests, métriques et déploiement (MLOps)

> **Ghassen affiche :** `backend/tests/test_api.py`, puis le workflow Backend tests en vert.

Merci. Mon objectif était de pouvoir modifier l'application sans la casser.

J'ai d'abord écrit les tests de l'API et leur workflow GitHub Actions. Charger YOLO à chaque test serait lent, donc je le remplace par un modèle simulé. Les tests durent quelques secondes et vérifient les cas utiles : une image correcte, un fichier vide, une image trop lourde, un seuil invalide. Le workflow exige aussi une couverture d'au moins 75 %.

> **Dites « Ghassen, la suite ». Ghassen affiche :** navigateur, http://127.0.0.1:8000/metrics.

Ensuite, j'ai ajouté la route `/metrics`. Elle compte les requêtes par route et par code de réponse, et mesure leur durée, au format Prometheus. J'ai placé ce code dans un fichier séparé, `server.py`, qui enveloppe l'API de Ghassen sans la modifier. Il faut être précis : nous exposons ces métriques, mais nous n'avons pas encore installé de serveur Prometheus ni Grafana pour les collecter.

> **Dites « Ghassen, la suite ». Ghassen affiche :** `backend/app/server.py`, lignes 21 à 52.

*Passage code :* c'est un middleware : il entoure chaque requête. Il démarre un chronomètre, attend la réponse avec `call_next`, puis met à jour deux objets. Le `Counter` ne fait qu'augmenter. L'`Histogram` range chaque durée dans des intervalles, ce qui permettra à Prometheus d'estimer un percentile. Le piège est la cardinalité : chaque étiquette différente crée une nouvelle série en mémoire. Un robot qui visite mille adresses inconnues en créerait mille. Depuis l'audit, elles sont toutes regroupées sous `unmatched`.

> **Dites « Ghassen, la suite ». Ghassen affiche :** terminal, `python scripts/bluegreen_local.py status`, puis `python scripts/bluegreen_local.py switch`. Résultat attendu : « Bascule faite », en 10 secondes environ.

Enfin, j'ai travaillé sur le déploiement Blue/Green. Deux versions de l'API tournent en même temps. L'ancienne sert les utilisateurs pendant que nous démarrons la nouvelle. Nous vérifions sa santé, puis Nginx lui envoie le trafic. L'ancienne version reste allumée : en cas de problème, on peut renvoyer Nginx vers elle.

J'en ai fait deux variantes : une avec Docker et Nginx, et une locale, en Python, pour les démonstrations sans Docker. La bascule est lancée à la main. Nous faisons donc de l'intégration continue, mais pas encore du déploiement continu.

*Facultatif :* lors de l'audit final, l'équipe a trouvé une erreur dans mon script Docker : il annonçait un succès alors que Nginx s'était arrêté. Il est corrigé et retesté. La leçon est claire : un script de déploiement doit vérifier son résultat, pas seulement l'annoncer.

La nouvelle version reçoit maintenant le trafic. Abir va expliquer comment nous la surveillons.

## Abir, monitoring du modèle (MLOps)

> **Ghassen affiche :** `data/production/predictions.csv` : une ligne par prédiction.

Merci. Un modèle peut se tromper sans que rien ne tombe en panne. C'est la différence entre deux types de surveillance. La surveillance du système demande : est-ce que l'API répond ? La surveillance du modèle demande : est-ce que les données ressemblent encore à ce que le modèle connaît ?

J'ai développé cette seconde partie. À chaque prédiction, l'API ajoute une ligne à un journal : luminosité, contraste, netteté, bruit, saturation, confiance et classe prédite. L'image elle-même n'est pas conservée.

Je compare ensuite les 500 dernières prédictions à une référence, avec le PSI. Cet indicateur mesure l'écart entre deux distributions. Au-dessus de 0,2, nous considérons que la variable a dérivé.

> **Dites « Ghassen, la suite ». Ghassen affiche :** interface, onglet Monitoring avec les sept variables en dérive.

Voici un essai avec le vrai modèle. Avec 200 variantes normales, aucune dérive. Avec 200 variantes assombries et floues, sept variables sur dix dérivent. Pendant ce temps, l'API répond toujours sans erreur, mais les pièces signalées passent de 33 à zéro. Sans cette surveillance, personne ne verrait le problème.

> **Dites « Ghassen, la suite ». Ghassen affiche :** `backend/app/monitoring.py`, lignes 66 à 95.

*Passage code :* voici le calcul. Je découpe la référence en dix classes de même effectif, avec des quantiles. Les deux classes extrêmes vont jusqu'à l'infini, pour ne perdre aucune valeur nouvelle. Je compte ensuite les données actuelles dans les mêmes classes. Le PSI additionne, pour chaque classe, l'écart des proportions multiplié par le logarithme de leur rapport. `np.clip` remplace zéro par un dix-millième, sinon le logarithme serait infini. Il restait un cas difficile : la confiance vaut souvent zéro, donc plusieurs quantiles sont égaux. Lors de l'audit, nous avons donné à cette valeur sa propre classe avec `nextafter`.

L'interface recommande alors un réentraînement. C'est une recommandation, pas un ordre : si la caméra est sale, il faut d'abord la nettoyer.

*Facultatif :* nous avons aussi appris une chose sur les seuils. Avec 40 images, le PSI déclenche une fausse alerte presque à chaque fois, à cause du hasard. Nous exigeons donc au moins 200 images. J'utilise aussi Evidently, une bibliothèque spécialisée, pour produire un rapport détaillé. Elle arrive aux mêmes conclusions.

Il reste des limites. Nous détectons le data drift, mais pas le concept drift, car il faudrait des images annotées en production. Et le système n'envoie pas encore d'alerte.

Safwen va vous montrer la chaîne complète.

## Safwen, interface, démonstration et conclusion (MLOps)

> **Ghassen affiche :** interface, onglet Inspection.

Merci. L'interface est le point où tout se rejoint. J'ai créé la première version de l'application React, avec la webcam et l'historique. Au début, le vrai modèle n'était pas encore relié à l'interface. J'ai donc utilisé des prédictions simulées. Cela nous a permis d'avancer en parallèle, puis de brancher le vrai modèle.

> **Ghassen affiche :** `frontend/src/components/WebcamCapture.jsx`, lignes 13 à 24, puis 67 à 110.

*Passage code :* le code le plus délicat est celui de la webcam. Le flux vidéo est gardé dans une `ref` et non dans un état, car il ne doit pas redessiner la page. Pour la capture, je copie l'image courante dans un `canvas`, puis `toBlob` la convertit en JPEG. J'en fais un objet `File`, exactement comme un fichier choisi sur le disque. Tout le reste du code est donc réutilisé. Enfin, le nettoyage du `useEffect` arrête chaque piste quand le composant disparaît. Sans cela, la caméra resterait allumée.

> **Dites « Ghassen, tu peux lancer l'analyse » : `tile__oil__004.png`, seuil 0,25. Résultat attendu : un défaut.**

Voici le parcours complet. Ghassen envoie une image. L'interface appelle l'adresse `/api`, et Nginx, ou Vite en développement, transmet la demande à FastAPI. YOLO analyse l'image, puis le résultat s'affiche ici. Au même moment, une ligne est ajoutée au journal que surveille le Monitoring d'Abir.

> **Dites « Ghassen, la suite ». Ghassen affiche :** interface, onglets History, puis Monitoring.

L'inspection apparaît dans l'historique. Il faut savoir qu'il est gardé dans le navigateur et disparaît si l'on recharge la page. L'enregistrer côté serveur est une amélioration prévue.

Notre principale difficulté a été l'intégration. Presque toute l'équipe a modifié le même fichier, `App.jsx`, et cela a créé des conflits. La prochaine fois, nous ferions des composants plus petits et des fusions plus fréquentes.

J'ai aussi regroupé la version finale sur `main` après un audit complet. Les 23 tests passent, et les trois workflows GitHub sont au vert.

> **Dites « Ghassen, la suite ». Ghassen affiche :** interface, page Dashboard.

Pour conclure, InspectAI est une application testée, conteneurisée, déployable et surveillée. Trois étapes manquent pour fermer la boucle : mettre l'entraînement dans le pipeline DVC, ajouter Prometheus, Grafana et des alertes, puis charger automatiquement le modèle validé depuis le registre MLflow.

Merci de votre attention. Nous sommes prêts à répondre à vos questions.

# Questions probables, MLOps

Répondez en une phrase, puis développez si on vous le demande. Si vous ne savez pas : « Nous ne l'avons pas mesuré ; voici comment nous le vérifierions. »

## Ghassen

| Question | Réponse courte |
|---|---|
| Où est le code d'entraînement ? | Sur Kaggle, pas encore dans le dépôt. Les réglages et les courbes sont enregistrés dans `best.pt`. *À corriger avant la soutenance.* |
| Que se passe-t-il avec `dvc pull` ? | Avec les clés, le modèle est récupéré. Le dataset doit encore être envoyé. |

## Sahar

| Question | Réponse courte |
|---|---|
| Vos tests prouvent-ils que le modèle est bon ? | Non, ils vérifient l'API. La qualité se mesure sur la partition test. |
| Prometheus est-il installé ? | Non. L'API expose `/metrics`, mais aucun serveur ne les collecte encore. |
| Blue/Green ou Canary ? | Blue/Green bascule tout le trafic d'un coup. Canary en envoie d'abord une petite partie. |
| L'API tient-elle la charge ? | Elle reste disponible, mais traite une image à la fois. Il faudrait ONNX, un GPU ou plusieurs instances. |

## Abir

| Question | Réponse courte |
|---|---|
| Data drift ou concept drift ? | Data drift : les images changent. Concept drift : la définition du défaut change. Nous détectons le premier. |
| Une dérive prouve-t-elle que le modèle est moins bon ? | Non. C'est un signal à vérifier avec des images annotées. |
| Pourquoi 0,2 pour le PSI ? | C'est un seuil courant. Il devrait être ajusté avec de vraies données d'usine. |
| Que se passe-t-il après une dérive ? | Une recommandation s'affiche. Le réentraînement n'est pas automatique. |

## Safwen

| Question | Réponse courte |
|---|---|
| Les résultats affichés sont-ils réels ? | Oui, ils viennent de l'API. Les prédictions simulées du début ne sont plus utilisées. |
| Pourquoi l'historique disparaît-il ? | Il est gardé en mémoire dans la page. Il faudrait une base de données ou le stockage du navigateur. |
| À quoi sert `/api` ? | Le proxy retire ce préfixe et transmet à FastAPI. Le navigateur garde ainsi une seule adresse. |

# Questions probables, Deep Learning

## Ghassen, Deep Learning

| Question | Réponse courte |
|---|---|
| Où est le code d'entraînement ? | Sur Kaggle, pas encore dans le dépôt. Les réglages et les courbes sont enregistrés dans `best.pt`. *À corriger avant la soutenance.* |
| Pourquoi la segmentation ? | Elle donne la forme et la surface du défaut, pas seulement un rectangle. |
| Pourquoi pas U-Net ? | U-Net classe des pixels. YOLO-Seg donne directement chaque défaut avec sa boîte et son score. |
| Pourquoi la version nano ? | Elle est légère. C'est une première référence ; nous n'avons pas testé de version plus grande. |
| Quelle seed ? | 42 pour découper les données, 0 pour l'entraînement. |
| Pourquoi AdamW ? | C'est le choix automatique d'Ultralytics. Nous ne l'avons pas comparé à SGD. |
| Qui a réalisé cette partie ? | J'ai développé la plus grande partie du modèle. Chaque membre est ensuite responsable d'une partie de l'analyse, qu'il présente aujourd'hui. |

## Sahar, Deep Learning

| Question | Réponse courte |
|---|---|
| Le modèle surapprend-il ? | Pas de signe net : la perte de validation baisse encore à la fin. |
| Pourquoi rien sur les vis ? | Leurs défauts sont souvent très petits, et la confiance ne dépasse pas 0,21, donc le seuil de 0,25 les élimine. |
| Pourquoi trois partitions ? | On apprend sur l'une, on choisit sur la deuxième, on mesure sur la troisième. |
| Quelle métrique est la plus importante ici ? | Le rappel, car un défaut manqué part chez le client. Mais il faut le lire avec le nombre de fausses alertes. |
| Qui a réalisé cette partie ? | Répondez franchement : le modèle a surtout été développé par Ghassen. Nous nous sommes réparti l'étude et la présentation, et je suis responsable de cette partie. Citez ce que vous avez fait vous-même : code écrit, script relancé, résultats vérifiés. |

## Abir, Deep Learning

| Question | Réponse courte |
|---|---|
| Pourquoi une IoU de 0,5 ? | C'est la convention du mAP50. Le mAP50-95 teste aussi des valeurs plus strictes. |
| Pourquoi l'application utilise-t-elle encore 0,25 ? | C'est la valeur par défaut. 0,10 convient mieux d'après la validation. Le changement demande aussi de refaire la référence du Monitoring. |
| Pourquoi ne pas choisir le seuil sur le test ? | Le test sert à mesurer le résultat final. S'il sert aussi à régler le modèle, le score devient trop optimiste. |
| Que fait la NMS ? | Quand plusieurs boîtes couvrent le même défaut, elle garde la plus sûre et retire les autres. |
| Qui a réalisé cette partie ? | Répondez franchement : le modèle a surtout été développé par Ghassen. Nous nous sommes réparti l'étude et la présentation, et je suis responsable de cette partie. Citez ce que vous avez fait vous-même : code écrit, script relancé, résultats vérifiés. |

## Safwen, Deep Learning

| Question | Réponse courte |
|---|---|
| À quoi sert Grad-CAM ? | À voir quelles zones de l'image influencent le score. C'est une indication, pas une preuve. |
| Comment avez-vous obtenu 7 % pour le hasard ? | C'est la part moyenne de l'image couverte par le défaut, avec une marge de 15 pixels. Un point tiré au hasard aurait cette chance de tomber dedans. |
| Que montrent les couleurs ? | Rouge : forte influence. Bleu : faible influence. Chaque carte a sa propre échelle, donc deux cartes ne se comparent pas directement. |
| Pourquoi la bouteille saine s'allume-t-elle ? | Grad-CAM explique toujours le meilleur candidat, même si son score est presque nul. La carte est remise à l'échelle, donc elle paraît forte. |
| Qui a réalisé cette partie ? | Répondez franchement : le modèle a surtout été développé par Ghassen. Nous nous sommes réparti l'étude et la présentation, et je suis responsable de cette partie. Citez ce que vous avez fait vous-même : code écrit, script relancé, résultats vérifiés. |

# Phrases à éviter

| Ne dites pas | Dites plutôt |
|---|---|
| « Le modèle est précis à 33 %. » | « Le mAP50 des masques est de 0,33. » |
| « Nous utilisons Prometheus et Grafana. » | « Nous exposons des métriques au format Prometheus. » |
| « Nous faisons du déploiement continu. » | « Nous faisons de l'intégration continue. » |
| « MLflow a suivi l'entraînement. » | « Les résultats ont été enregistrés dans MLflow après l'entraînement. » |
| « Entraîné sur deux GPU. » | « Entraîné sur un GPU Kaggle. » |
| « Grad-CAM prouve que le modèle regarde le défaut. » | « Le point le plus chaud est sur le défaut dans 65 % des cas, contre 7 % au hasard. » |
| « C'est du temps réel. » | « Environ 110 à 235 ms par image sur notre PC. » |
