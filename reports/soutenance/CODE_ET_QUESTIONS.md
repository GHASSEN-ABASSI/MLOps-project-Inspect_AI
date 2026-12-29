# InspectAI : code à connaître et questions difficiles

Extraits copiés du dépôt. Les numéros de ligne correspondent à la version `95c184f`.

## Ghassen (Deep Learning)

### Le code à savoir expliquer

**Du masque au polygone** : `scripts/convert_mvtec_to_yolo.py`, lignes 44-52, 56-69, 72-82

```
    _, binary_mask = cv2.threshold(
        mask, 0, 255, cv2.THRESH_BINARY
    )

    contours, _ = cv2.findContours(
        binary_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )
...
    for contour in contours:

        if cv2.contourArea(contour) < MIN_CONTOUR_AREA:
            continue

        epsilon = 0.002 * cv2.arcLength(contour, True)

        polygon = cv2.approxPolyDP(
            contour, epsilon, True
        )

        if len(polygon) < 3:
            continue

...
        for point in polygon:
            x, y = point[0]

            x_norm = min(max(x / width, 0.0), 1.0)
            y_norm = min(max(y / height, 0.0), 1.0)

            coordinates.extend([x_norm, y_norm])

        line = "0 " + " ".join(
            f"{value:.6f}" for value in coordinates
        )
```

- `RETR_EXTERNAL` garde seulement le contour extérieur : un trou au milieu d'un défaut est perdu.
- `epsilon` vaut 0,2 % du périmètre : c'est l'écart maximal accepté.
- Les coordonnées sont divisées par la largeur et la hauteur, puis bornées entre 0 et 1.

**Découper les images défectueuses** : `scripts/convert_mvtec_to_yolo.py`, lignes 150-151, 168-180

```
    images = sorted(images)
    random.shuffle(images)
...
    n_train = max(1, int(n * 0.70))
    n_val = max(1, int(n * 0.15))

    # Garantir au moins un élément dans test
    if n_train + n_val >= n:
        n_train = n - 2
        n_val = 1

    return {
        "train": images[:n_train],
        "val": images[n_train:n_train + n_val],
        "test": images[n_train + n_val:]
    }
```

- Le découpage se fait par type de défaut, pour les représenter dans les trois partitions.
- `sorted` avant `shuffle` : avec la seed 42, le résultat est le même partout.

### Questions difficiles

**D'où viennent les 8 400 candidats ?**

Le réseau prédit sur trois grilles, avec des pas de 8, 16 et 32 pixels. Pour une image de 640 : 80² + 40² + 20² = 6 400 + 1 600 + 400 = 8 400. Chaque case donne un candidat, sans boîte de départ prédéfinie : le modèle est « anchor-free ».

**Comment un masque est-il reconstruit exactement ?**

Le réseau produit 32 prototypes de 160 × 160 pour toute l'image, et 32 coefficients par défaut. On calcule la somme pondérée des prototypes, on garde les valeurs positives (ou sigmoïde > 0,5), on découpe selon la boîte, puis on agrandit. Le masque part donc d'une grille quatre fois plus petite que l'entrée : les défauts très fins sont mal dessinés.

**Quelle est la fonction de perte ?**

Une somme pondérée : CIoU pour la boîte (poids 7,5), DFL pour la position précise des bords (1,5), entropie croisée binaire pour la classe (0,5), et une perte de segmentation sur les masques. Ces poids sont les valeurs par défaut, enregistrées dans `best.pt`.

**Que fait la DFL ?**

Au lieu de prédire une distance unique, le réseau prédit une distribution sur 16 valeurs pour chaque côté de la boîte, puis en prend la moyenne. C'est utile quand le bord d'un défaut est flou. D'où 4 × 16 = 64 canaux dans la tête.

**Que veut dire « anchor-free » ?**

Les anciennes versions de YOLO partaient de boîtes de tailles fixées à l'avance et les corrigeaient. Ici, chaque case prédit directement les distances vers les quatre bords. Il n'y a plus de tailles à régler, ce qui aide pour des défauts de formes très variées.

**Pourquoi n'avoir gelé aucune couche ?**

Nos images sont très différentes des photos de COCO, donc même les premières couches peuvent s'adapter. Geler le backbone aurait accéléré l'entraînement et limité le surapprentissage. Nous n'avons pas comparé les deux.

**Quelle différence avec Mask R-CNN ?**

Mask R-CNN travaille en deux étapes : il propose des régions, puis prédit un masque pour chacune. YOLO-Seg fait tout en un passage, avec des prototypes communs. Il est en général plus rapide, mais ses masques partent d'une grille de 160 par 160.

**Pourquoi AdamW plutôt qu'Adam ?**

AdamW sépare la pénalisation des poids (weight decay, ici 0,0005) de la mise à jour par gradient. Dans Adam classique, les deux sont mélangées et la pénalisation varie selon les paramètres.

**Comment le taux d'apprentissage évolue-t-il ?**

Il commence par trois époques de montée progressive (warmup), pour ne pas abîmer les poids pré-entraînés. Il baisse ensuite linéairement, de 0,002 jusqu'à 1 % de cette valeur.

**Pourquoi une seule classe « défaut » au lieu des 73 types ?**

Beaucoup de types n'ont que quelques dizaines d'images. Une classe unique donne plus d'exemples au réseau. En contrepartie, il ne dit pas s'il s'agit d'une rayure ou d'un trou.

**Vos données sont déséquilibrées. Qu'avez-vous fait ?**

Environ 22 % des images d'entraînement ont un défaut. Nous avons gardé cette proportion, sans correction particulière. Cela peut contribuer à la prudence du modèle. On pourrait répéter les images rares ou copier des défauts sur des pièces saines ; nous ne l'avons pas testé.

**Pourquoi avoir déplacé des images du dossier test de MVTec vers l'entraînement ?**

Dans MVTec, toutes les images avec défaut sont dans le dossier test. Un modèle supervisé a besoin d'en voir à l'entraînement. Nous les avons donc réparties en 70, 15 et 15 % environ. C'est la raison pour laquelle nos scores ne sont pas comparables aux classements.

**Votre découpage peut-il quand même causer une fuite ?**

Aucune image n'est en double entre les partitions. Mais des pièces de la même série, photographiées dans les mêmes conditions, sont des deux côtés. Le score mesure donc la généralisation à de nouvelles pièces, pas à une nouvelle usine ni à un nouveau type de défaut.

**La conversion peut-elle transformer une pièce défectueuse en pièce saine ?**

Oui, en théorie : si tous ses contours font moins de 5 pixels, son fichier d'annotation est vide et le script ne prévient pas. Nous avons contrôlé les 1 425 images de validation et de test : aucun cas. Un avertissement serait une bonne amélioration.

**Comment avez-vous comparé PyTorch et ONNX ?**

On associe les boîtes des deux modèles par ordre d'IoU décroissant, une seule fois chacune, puis on compare confiances et masques. On compte aussi les détections sans équivalent. Il ne suffit pas que le nombre de défauts soit égal.

## Sahar (Deep Learning)

### Le code à savoir expliquer

**Évaluer par catégorie et par taille** : `scripts/evaluate_by_category.py`, lignes 63-71, 74-77, 112-115

```
    r = model.val(data=str(config), imgsz=640, batch=8, device="cpu", workers=0,
                  plots=False, verbose=False, project=str(out / "runs"),
                  name=name, exist_ok=True)
    row = {}
    for kind, m in (("box", r.box), ("mask", r.seg)):
        values = (m.mp, m.mr, m.map50, m.map)
        row.update({f"{kind}_{k}": round(float(v), 4)
                    for k, v in zip(METRICS, values)})
    return row
...
def size_of(area):
    if area < 0.005:
        return "small (<0.5%)"
    return "medium (0.5-2%)" if area < 0.02 else "large (>=2%)"
...
        for i, t in enumerate(truths):
            size = size_of(t.mean())
            sizes[size]["defects"] += 1
            sizes[size]["found"] += i in found
```

- `m.mp`, `m.mr`, `m.map50`, `m.map` : précision, rappel, mAP50 et mAP50-95.
- `t.mean()` : la moyenne d'un masque de 0 et de 1 est la part de l'image couverte.
- `i in found` vaut 1 si ce défaut a été trouvé, 0 sinon.

### Questions difficiles

**Pourquoi la perte baisse-t-elle encore alors que le rappel reste faible ?**

La perte est une moyenne continue. Le rappel dépend d'un seuil : un défaut passé de 0,05 à 0,20 de confiance améliore la perte, mais reste invisible à 0,25.

**Pourquoi la perte d'entraînement est-elle plus haute que celle de validation ?**

L'entraînement utilise des images modifiées, surtout avec la mosaïque, donc plus difficiles. La validation utilise des images normales. Les deux courbes ne se comparent pas directement en niveau ; il faut regarder leur évolution.

**La perte baisse nettement après l'époque 40. Pourquoi ?**

La mosaïque est arrêtée pour les dix dernières époques. Les images deviennent plus simples et plus proches de la réalité. Par exemple, la perte de classe à l'entraînement passe de 2,66 à l'époque 40 à 2,18 à l'époque 50.

**Comment l'époque 46 a-t-elle été choisie ?**

Après chaque époque, Ultralytics calcule un score sur la validation, dominé par le mAP50-95 des boîtes et des masques. Les poids du meilleur score sont gardés dans `best.pt`. Le test n'intervient pas.

**Que signifie mAP50, et mAP50-95 ?**

Pour chaque seuil de confiance, on obtient une précision et un rappel. L'AP est l'aire sous cette courbe. « 50 » signifie qu'une prédiction est correcte si son IoU dépasse 0,5. « 50-95 » est la moyenne pour des IoU de 0,5 à 0,95 : c'est plus exigeant sur la forme.

**Avec une seule classe, que veut dire le « m » de mAP ?**

La moyenne se fait sur les classes. Nous n'en avons qu'une, donc mAP50 est égal à AP50.

**Vous dites 31 % ici et 33 % ailleurs. Pourquoi ?**

Le rappel de 33 % est calculé par Ultralytics au seuil qui donne le meilleur F1. Celui de 31 % est mesuré au seuil de l'application, 0,25. Ce sont deux points de la même courbe.

**Pourquoi le mAP50-95 est-il deux fois plus faible ?**

Il vaut 0,15 pour les masques, contre 0,33 pour le mAP50. Il exige des IoU jusqu'à 0,95. Le modèle localise donc le défaut, mais son contour reste approximatif.

**Expliquez les petits défauts par le calcul.**

Une image de 1 024 pixels est réduite à 640. Un défaut de 12 pixels en fait alors 7,5, soit moins d'une case de la grille la plus fine, dont le pas est de 8. Il reste très peu d'information. Pistes : une entrée plus grande ou un découpage en tuiles, au prix de la vitesse.

**Vos résultats par catégorie sont-ils fiables ?**

Pour certaines, peu. Le transistor n'a que 9 défauts de test, la bouteille et la brosse à dents 11. Un seul défaut de plus change le résultat d'environ dix points. Il faut les lire comme des tendances.

**Une validation croisée aurait-elle été utile ?**

Oui, surtout pour les catégories qui n'ont que 9 à 11 défauts de test : leur score dépend beaucoup du découpage. Elle demanderait plusieurs entraînements complets, soit plus d'une heure de GPU chacun.

**Votre résultat est faible. Le projet a-t-il échoué ?**

Le modèle n'est pas prêt pour l'usine, et nous le disons. Mais nous savons où il échoue : les petits défauts et quatre catégories. Nous avons aussi montré qu'un meilleur seuil fait passer les pièces signalées de 45 à 63 %. Cette base permet de mesurer les améliorations suivantes.

**Comment testeriez-vous la qualité du modèle automatiquement ?**

Avec un seuil d'acceptation : évaluer le candidat sur un jeu fixe et refuser le déploiement si le rappel ou le mAP baisse. `scripts/evaluate_by_category.py` calcule déjà ces valeurs, mais il n'est pas branché à la CI.

## Abir (Deep Learning)

### Le code à savoir expliquer

**Associer les prédictions aux vrais défauts** : `scripts/evaluate_by_category.py`, lignes 37-52

```
def match(truths, predictions):
    """Greedy one-to-one mask matching, most confident prediction first."""
    found, true_positives = set(), 0
    for p in predictions:
        best, index = 0.0, None
        for i, t in enumerate(truths):
            if i in found:
                continue
            union = (p | t).sum()
            iou = (p & t).sum() / union if union else 0.0
            if iou > best:
                best, index = iou, i
        if best >= IOU:
            found.add(index)
            true_positives += 1
    return found, true_positives
```

- `p` et `t` sont des masques booléens de 640 × 640.
- Les prédictions arrivent triées par confiance décroissante.

**Choisir le seuil** : `scripts/find_threshold.py`, lignes 71-74

```
curve = [measure(val, t) for t in THRESHOLDS]
allowed = [m for m in curve
           if m["false_alarms"] <= MAX_FALSE_ALARMS * m["good"]]
chosen = max(allowed, key=lambda m: (m["flagged"], m["threshold"]))
```

- `curve` contient les résultats pour 60 seuils, de 0,01 à 0,60.
- `allowed` garde ceux qui respectent la limite de 1 % de fausses alertes.
- `max` prend celui qui signale le plus de pièces, et le plus haut en cas d'égalité.

### Questions difficiles

**Précision et rappel : définitions exactes ?**

Précision = VP / (VP + FP) : parmi les défauts annoncés, combien sont vrais. Rappel = VP / (VP + FN) : parmi les vrais défauts, combien sont trouvés. Sur nos masques de test à 0,25 : 121 corrects sur 180 annoncés, soit 67 %, et 121 sur 392 vrais défauts, soit 31 %.

**Calculez une IoU simple.**

Deux carrés de 10 × 10, décalés de 5 pixels sur le côté. Intersection : 5 × 10 = 50. Union : 100 + 100 − 50 = 150. IoU = 50 / 150 = 0,33. La prédiction est donc refusée, alors que la moitié du défaut est couverte.

**L'IoU est-elle juste pour les petits défauts ?**

Elle est sévère. Un décalage de deux pixels change peu l'IoU d'une grande tache, mais beaucoup celle d'une fine rayure. Le score Dice est un peu plus tolérant, mais le classement reste proche.

**Pourquoi compter à la fois les pièces et les défauts ?**

Ce sont deux besoins. Pour trier, il suffit de signaler la pièce. Pour mesurer, il faut un bon contour. À 0,10, on gagne sur les pièces, mais la part de masques corrects baisse.

**Votre association est-elle optimale ?**

Non, elle est gloutonne : elle traite les prédictions une par une, par confiance. L'algorithme hongrois trouverait la meilleure association globale. La méthode gloutonne est la convention pour calculer l'AP, et la différence compte surtout quand les défauts se touchent.

**Déroulez la NMS sur un exemple.**

On trie les boîtes par confiance. On garde la première, puis on supprime celles dont l'IoU avec elle dépasse 0,7, la valeur par défaut que nous utilisons. On recommence avec la suivante. Exemple : 0,8 et 0,6 avec un IoU de 0,85 : la seconde disparaît. Avec un IoU de 0,3, les deux restent.

**Que risque-t-on avec un mauvais seuil d'IoU dans la NMS ?**

Trop bas : deux défauts proches sont fusionnés en un seul. Trop haut : le même défaut est compté deux fois. Ce seuil est différent du seuil de confiance.

**Le seuil 0,09 est-il fiable ?**

Il est incertain : en rééchantillonnant la validation, on obtient entre 0,04 et 0,10 dans 90 % des cas. 0,10 reste dans cet intervalle. Nous avions aussi déjà vu l'effet du seuil sur le test, et nous le disons dans le rapport.

**Abaisser le seuil change-t-il le mAP ?**

Non. Le mAP parcourt tous les seuils. Le modèle est le même ; on choisit seulement un autre point de fonctionnement.

**Le réseau est-il mal calibré ?**

Nous ne l'avons pas mesuré. Une confiance de 0,22 ne veut donc pas dire 22 % de chances d'être un défaut. Il faudrait tracer un diagramme de fiabilité et calculer l'ECE, puis essayer une calibration par température.

**Quel coût a une fausse alerte par rapport à un défaut manqué ?**

Cela dépend de l'usine. Un défaut manqué coûte souvent plus cher qu'un deuxième contrôle, ce qui justifie un seuil plus bas. Avec des coûts connus, on choisirait le seuil qui minimise le coût total.

**Pourquoi des polygones et pas une image de masque ?**

Une liste de points est légère et se dessine à toute taille. En contrepartie, un polygone simple ne représente pas un trou. Pour un masque exact, on pourrait envoyer un encodage RLE.

## Safwen (Deep Learning)

### Le code à savoir expliquer

**Le calcul de Grad-CAM** : `scripts/gradcam_analysis.py`, lignes 26-42

```
def grad_cam(network, image):
    """Return the heat map and the best defect score."""
    saved = {}

    def keep(module, inputs, output):
        saved["maps"] = output

    handle = network.model[LAYER].register_forward_hook(keep)
    try:
        x = torch.from_numpy(image.transpose(2, 0, 1)[None]).requires_grad_()
        score = network(x)[0][0][0, 4].max()
        gradient = torch.autograd.grad(score, saved["maps"])[0]
    finally:
        handle.remove()
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    heat = torch.relu((weights * saved["maps"]).sum(1))[0].detach().numpy()
    return cv2.resize(heat, (SIZE, SIZE)), float(score.detach())
```

- Le « hook » est une fonction appelée quand la couche 16 a fini son calcul.
- `[0, 4]` : image 0, ligne 4, celle du score « défaut » après les quatre coordonnées.
- `handle.remove()` retire le hook, même en cas d'erreur, pour ne pas les accumuler.

### Questions difficiles

**Expliquez le calcul de Grad-CAM.**

On calcule le gradient du score par rapport à chaque carte de la couche choisie. La moyenne de ce gradient donne le poids de la carte. On additionne les cartes pondérées, puis on garde les valeurs positives avec une ReLU. Le résultat est agrandi à la taille de l'image.

**Pourquoi vos cartes Grad-CAM sont-elles diffuses ?**

Nous expliquons le score d'un seul candidat, à une seule couche, sur une grille de 80 × 80 agrandie. Grad-CAM moyenne aussi les gradients sur toute la carte, ce qui perd la position. EigenCAM ou une méthode par occultation permettraient de comparer.

**Pourquoi la couche 16 ?**

C'est la sortie la plus fine du neck, avec une grille de 80 par 80. Elle contient déjà une information élaborée, mais garde une position précise. Une couche plus profonde aurait plus de sens, mais seulement 20 par 20 cases. Nous n'avons pas comparé plusieurs couches.

**Grad-CAM prouve-t-il que le modèle raisonne bien ?**

Non. Il montre une influence, pas une cause. Un test plus fort serait de cacher la zone chaude et de vérifier que le score baisse. Nous ne l'avons pas fait.

**Votre mesure de 65 % n'est-elle pas trop généreuse ?**

Elle utilise une marge de 15 pixels, courante pour ce test. Mais le hasard est calculé avec la même marge, et il ne donne que 7 %. Une seconde mesure va dans le même sens : 39 % de toute la chaleur est dans cette zone.

**Pourquoi avoir réécrit Grad-CAM ?**

Le premier script utilise une bibliothèque et produit seulement des images. Il fallait des valeurs pour mesurer. Nous avons vérifié la nouvelle version : elle reproduit les vingt cartes d'origine, avec une corrélation de 0,998 en moyenne.

**Le modèle regarde au bon endroit, mais ne signale rien. Comment l'expliquer ?**

Le score final est faible : le réseau trouve la zone inhabituelle, mais pas assez proche des défauts appris. Les pistes sont un entraînement plus long, plus d'exemples, ou une calibration des scores.

**Pourquoi la fermeture éclair a-t-elle de bons résultats, mais seulement 52 % de points corrects ?**

Grad-CAM n'explique qu'un seul candidat à une seule échelle. Le modèle utilise aussi deux autres grilles et le contexte autour du défaut. Cela montre bien la limite de la méthode : une carte imparfaite ne veut pas dire que la prédiction est fausse.

**Quelles autres méthodes d'explication existent ?**

EigenCAM, qui n'a pas besoin de gradient ; l'occultation, qui cache des zones une par une ; ou SHAP, plus coûteux. Les comparer rendrait la conclusion plus solide.

**Pourquoi avoir mis `inference_mode(False)` ?**

En inférence, PyTorch n'enregistre pas les opérations, pour gagner du temps et de la mémoire. Grad-CAM a besoin du gradient, donc de cet enregistrement. Notre code le réactive explicitement.

**PatchCore : comment ça marche, et pourquoi le comparer ?**

Il garde en mémoire des caractéristiques de zones saines, extraites par un réseau pré-entraîné. Une zone loin de cette mémoire est anormale. Il n'a pas besoin d'exemples de défauts : c'est l'usage prévu de MVTec AD. Nous ne l'avons pas testé.

## Ghassen (MLOps)

### Le code à savoir expliquer

**Ne pas bloquer l'API** : `backend/app/main.py`, lignes 16-17, 57-63, 86-90

```
# Un seul fil pour le modèle : une prédiction à la fois, sans bloquer l'API
MODEL_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="yolo")
...
def _predict_and_log(image_bytes: bytes, confidence: float) -> dict:
    result = inspector.predict(image_bytes, confidence)
    try:
        log_prediction(image_bytes, result)
    except Exception:  # le journal ne doit jamais bloquer une prédiction
        logging.exception("Journalisation impossible")
    return result
...
    try:
        result = await asyncio.get_running_loop().run_in_executor(
            MODEL_EXECUTOR, _predict_and_log, image_bytes, confidence
        )
        return JSONResponse(content=result)
```

- `await` rend la main à la boucle pendant que YOLO travaille dans l'autre fil.
- `max_workers=1` : une prédiction à la fois, donc une seule écriture à la fois dans le journal.
- Le `except` interne protège la prédiction d'une panne du journal.

### Questions difficiles

**Pourquoi un fil aide-t-il malgré le GIL de Python ?**

Le GIL empêche deux fils d'exécuter du code Python en même temps. Mais PyTorch le libère pendant ses gros calculs en C++. La boucle peut donc répondre pendant l'inférence. Nous l'avons mesuré : `/health` passe de 1 379 à 3 ms en médiane.

**Pourquoi ne pas écrire simplement `def` au lieu de `async def` ?**

FastAPI utiliserait alors son groupe de fils, donc plusieurs prédictions en parallèle sur le même objet YOLO, qui n'est pas prévu pour cela. Un exécuteur d'un seul fil rend la règle explicite.

**Que se passe-t-il avec 60 clients ?**

Aucune erreur dans notre essai, mais environ 14 secondes d'attente. La file n'a pas de limite. En production, il faudrait refuser au-delà d'une taille avec un code 503, ajouter des instances, ou traiter les images par lots.

**La limite de 10 Mo protège-t-elle vraiment la mémoire ?**

Pas complètement : l'API lit le fichier avant de vérifier sa taille. Nginx applique aussi une limite de 10 Mo en amont. Mais le port 8000 est ouvert directement, donc on peut contourner Nginx. Il faudrait lire par morceaux ou fermer ce port.

**Comment DVC retrouve-t-il le bon fichier ?**

Le pointeur contient l'empreinte MD5 du contenu. Le stockage range le fichier à cette adresse : ici `files/md5/7b/547f…`. Même contenu, même adresse, donc pas de doublon. Si un seul octet change, l'adresse change.

**MD5 est-il sûr ?**

Pour détecter une erreur ou identifier une version, oui. Contre un attaquant, non, car on sait fabriquer des collisions. Il faudrait SHA-256 et une signature.

**Quel risque pose un fichier `.pt` ?**

Il repose sur pickle, qui peut exécuter du code au chargement. Il ne faut charger que des fichiers de confiance et vérifier l'empreinte. ONNX est plus sûr sur ce point, car il décrit un graphe.

**`/health` prouve-t-il que le modèle marche ?**

Pas entièrement. Le modèle est chargé au démarrage : s'il manque, l'API ne démarre pas. Mais la route renvoie une réponse fixe et ne teste pas une prédiction. On pourrait séparer « liveness » et « readiness », avec une petite image de test.

**Votre image Docker est-elle reproductible ?**

En partie. Le modèle est monté comme volume, donc une image seule ne dit pas quelle version du modèle tourne. PyTorch est aussi installé sans version fixée. Il faudrait figer les versions et enregistrer l'empreinte du modèle au démarrage.

**Comment avez-vous comparé PyTorch et ONNX ?**

On associe les boîtes des deux modèles par ordre d'IoU décroissant, une seule fois chacune, puis on compare confiances et masques. On compte aussi les détections sans équivalent. Il ne suffit pas que le nombre de défauts soit égal.

**Que contiendrait un vrai pipeline DVC ?**

Quatre étapes : préparer, entraîner, évaluer, exporter, chacune avec ses entrées, ses paramètres et ses sorties. `dvc repro` ne relancerait que ce qui a changé. Aujourd'hui, seule la validation du dataset y est.

## Sahar (MLOps)

### Le code à savoir expliquer

**Mesurer chaque requête** : `backend/app/server.py`, lignes 21-29, 43-52

```
REQUESTS = Counter(
    "inspectai_requests", "Requêtes HTTP", ["endpoint", "status"]
)
LATENCY = Histogram(
    "inspectai_request_latency_seconds",
    "Latence des requêtes",
    ["endpoint"],
    buckets=(0.01, 0.05, 0.1, 0.15, 0.25, 0.5, 1.0, 2.5),
)
...
@app.middleware("http")
async def track_metrics(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    # Une seule étiquette pour les URL inconnues, sinon une série par URL
    path = request.url.path if "endpoint" in request.scope else "unmatched"
    if path != "/metrics":
        LATENCY.labels(path).observe(time.perf_counter() - start)
        REQUESTS.labels(path, str(response.status_code)).inc()
    return response
```

- `perf_counter` est une horloge qui ne recule jamais, contrairement à l'heure du système.
- `path` est la route demandée, et `unmatched` si aucune route ne correspond.
- `/metrics` ne se compte pas elle-même.

**Basculer sans couper le trafic** : `scripts/bluegreen_local.py`, lignes 160-177

```
color = read_active()  # relu à chaque requête : bascule instantanée
length = int(self.headers.get("Content-Length") or 0)
body = self.rfile.read(length) if length else None
headers = {
    k: v for k, v in self.headers.items()
    if k.lower() not in ("host", "connection")
}
try:
    conn = http.client.HTTPConnection(
        "127.0.0.1", PORTS[color], timeout=120
    )
    conn.request(self.command, self.path, body=body, headers=headers)
    resp = conn.getresponse()
    data = resp.read()
except OSError:
    data = b'{"detail":"Backend indisponible"}'
    self.send_response(502)
    self._cors()
```

- La couleur active est relue à chaque requête : la bascule est immédiate.
- Une requête en cours finit sur l'ancienne couleur, qui reste allumée.

### Questions difficiles

**La commande de retour arrière restaure-t-elle vraiment l'ancienne version ?**

Non, pas à elle seule. Relancer le script vers l'ancienne couleur la reconstruit avec le code et le modèle actuels. Le retour immédiat consiste à renvoyer Nginx vers l'ancien conteneur, encore allumé. Sinon, on restaure d'abord l'ancienne version avec Git et DVC. L'amélioration : des images étiquetées par version.

**Comment calculer le 95e percentile ?**

`histogram_quantile(0.95, sum by (le) (rate(inspectai_request_latency_seconds_bucket[5m])))`. C'est une estimation : Prometheus suppose que les valeurs sont réparties régulièrement dans chaque intervalle. Cette requête demande un serveur Prometheus, que nous n'avons pas encore.

**Vos intervalles sont-ils bien choisis ?**

Pour un seul client, oui. Mais le dernier s'arrête à 2,5 secondes. Avec 60 clients, on attend environ 14 secondes : tout tombe dans le dernier intervalle, et le percentile affiché resterait bloqué à 2,5. Il faudrait ajouter 5, 10 et 30 secondes.

**Pourquoi un histogramme et pas une moyenne ?**

La moyenne cache les cas lents. Et on peut additionner les intervalles de plusieurs serveurs, alors qu'on ne peut pas faire la moyenne de plusieurs percentiles.

**Que deviennent les compteurs au redémarrage ?**

Ils repartent de zéro, car ils sont en mémoire. La fonction `rate()` de Prometheus gère ces remises à zéro. Avec plusieurs processus Uvicorn, chacun aurait ses compteurs : il faudrait le mode multiprocess.

**Une exception est-elle comptée ?**

Les erreurs prévues, oui, car elles deviennent une réponse 400 ou 500. Mais une exception non gérée traverserait le middleware sans être comptée. Un bloc `try/finally` corrigerait ce point.

**CORS protège-t-il votre API ?**

Non. C'est une règle appliquée par le navigateur. Elle empêche une page d'un autre site de lire nos réponses, mais un script ou `curl` n'est pas concerné. Pour protéger l'API, il faut une authentification.

**Votre bascule est-elle vraiment sans coupure ?**

Nginx recharge sa configuration en laissant les anciens processus finir leurs requêtes. Nous avons testé deux bascules, mais pas sous une forte charge. Nous parlons donc d'une bascule conçue pour éviter la coupure.

**Et si la nouvelle version a besoin d'un autre format de données ?**

C'est le point faible du Blue/Green. Les deux couleurs écrivent dans le même journal. Si les colonnes changent, l'ancienne version et la nouvelle se gênent. Il faut des changements compatibles, en deux étapes.

**Une couverture de 75 % garantit-elle la qualité ?**

Non. Elle dit que les lignes ont été exécutées, pas que le résultat a été vérifié. Notre mesure couvre aussi seulement trois fichiers de l'API, pas l'inférence ni le Monitoring. Les cas d'erreur testés comptent plus que le pourcentage.

## Abir (MLOps)

### Le code à savoir expliquer

**Calculer le PSI** : `backend/app/monitoring.py`, lignes 66-70, 76-86

```
def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    """PSI entre deux vecteurs d'effectifs."""
    e = np.clip(expected / expected.sum(), 1e-4, None)
    a = np.clip(actual / actual.sum(), 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))
...
    for name in NUMERICAL:
        ref = np.array([float(r[name]) for r in reference])
        cur = np.array([float(r[name]) for r in current])
        inner = np.quantile(ref, np.linspace(0.1, 0.9, 9))
        # Valeur répétée (ex. confiance 0) : sa propre classe, sinon PSI toujours nul
        repeated = inner[1:][np.diff(inner) == 0]
        inner = np.unique(np.concatenate((inner, np.nextafter(repeated, np.inf))))
        edges = np.concatenate(([-np.inf], inner, [np.inf]))
        value = psi(np.histogram(ref, edges)[0], np.histogram(cur, edges)[0])
        p_value = float(ks_2samp(ref, cur).pvalue)
        features[name] = {"psi": value, "p_value": p_value}
```

- Formule : PSI = Σ (a − e) × ln(a / e), avec e pour la référence et a pour les données actuelles.
- `linspace(0.1, 0.9, 9)` : neuf limites, donc dix classes.
- `nextafter` crée une classe minuscule autour d'une valeur répétée, comme la confiance zéro.

**Décider** : `backend/app/monitoring.py`, lignes 94-104

```
for item in features.values():
    item["drifted"] = item["psi"] >= 0.2
drifted = sum(item["drifted"] for item in features.values())
share = drifted / len(features)
max_psi = max(item["psi"] for item in features.values())
return {
    "drift_share": share,
    "max_psi": max_psi,
    "n_features": len(features),
    "n_drifted": drifted,
    "should_retrain": share >= 0.30 or max_psi >= 0.20,
```

- Une variable dérive à partir de 0,2.
- La recommandation dépend de la part de variables en dérive ou du PSI maximal.

### Questions difficiles

**Calculez un terme du PSI.**

Une classe contient 10 % de la référence et 30 % des données actuelles : (0,3 − 0,1) × ln(0,3 / 0,1) = 0,2 × 1,10 = 0,22. Cette seule classe dépasse déjà 0,2. Tous les termes sont positifs, car l'écart et le logarithme ont le même signe.

**Pourquoi vos PSI atteignent-ils 13 ?**

Les deux distributions ne se recouvrent presque plus. Une classe vide est remplacée par 0,0001, et ln(1000) vaut 6,9. La valeur exacte dépend donc de ce choix. Il faut lire « très grande dérive », pas comparer 13 et 7.

**Vos deux règles de décision sont-elles utiles ?**

Non, et c'est une bonne remarque : une variable dérive dès 0,2, et un PSI maximal de 0,2 suffit pour recommander. La règle des 30 % ne change donc jamais le résultat. Il faudrait exiger plusieurs variables, ou relever le seuil du maximum.

**Quel est votre taux de fausses alertes ?**

Nous l'avons simulé avec six variables indépendantes, sans aucune dérive. Avec 200 valeurs de chaque côté, au moins une alerte dans environ 14 % des cas. Avec 200 de référence et 500 actuelles, moins de 1 %. Il vaut donc mieux attendre 500 prédictions.

**Vous calculez un test KS. Pourquoi ne décide-t-il pas ?**

La p-value dépend du nombre de données : avec beaucoup d'images, un écart minuscule devient significatif. Le PSI mesure la taille de l'écart. L'API renvoie la p-value pour information, mais la décision vient du PSI. De plus, dix tests à 5 % donneraient souvent une fausse alerte.

**Vos dix variables sont-elles indépendantes ?**

Non. `anomaly_score` est aujourd'hui une copie de la confiance, donc elle compte deux fois. Et `object_category` et `production_line` valent toujours « unknown ». Le résultat « 7 sur 10 » représente donc six signaux distincts sur sept utiles.

**Le curseur de confiance peut-il créer une fausse dérive ?**

Oui. Avec un seuil plus haut, les défauts faibles disparaissent et la confiance enregistrée devient zéro, alors que l'image n'a pas changé. Il faudrait journaliser avec un seuil fixe, ou au moins enregistrer le seuil utilisé.

**Un fichier CSV suffit-il en production ?**

Pour une seule instance, oui : un seul fil écrit. Avec plusieurs instances, deux écritures peuvent se mélanger, et une lecture peut tomber sur une ligne incomplète. Le fichier est aussi relu en entier à chaque calcul. Une base de données serait la bonne étape.

**Que faire si la référence devient ancienne ?**

Il ne faut pas la remplacer automatiquement, sinon une dérive lente devient la nouvelle normalité. On la met à jour après vérification, par exemple avec un nouveau modèle, et on la versionne.

**Evidently et votre calcul peuvent-ils se contredire ?**

Oui, car Evidently choisit sa méthode selon le type et la taille des données. Sur nos essais, les conclusions étaient les mêmes. La décision officielle reste notre PSI ; Evidently sert à l'analyse visuelle.

## Safwen (MLOps)

### Le code à savoir expliquer

**Capturer une image de la webcam** : `frontend/src/components/WebcamCapture.jsx`, lignes 13-24, 87, 89, 95-110

```
  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }

    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }

    setIsStreaming(false);
  };
...
    context.drawImage(video, 0, 0);
...
    canvas.toBlob((blob) => {
...
      const file = new File(
        [blob],
        `inspection-${Date.now()}.jpg`,
        { type: "image/jpeg" }
      );

      stopCamera();
      onCapture(file);
    }, "image/jpeg", 0.92);
  };

  useEffect(() => {
    return () => {
      stopCamera();
    };
  }, []);
```

- `streamRef` garde le flux sans provoquer un nouvel affichage.
- `toBlob` est asynchrone : la suite du travail est dans sa fonction de retour.
- La fonction renvoyée par `useEffect` s'exécute quand le composant disparaît.

**Deux appels en parallèle (code d'intégration de l'équipe)** : `frontend/src/App.jsx`, lignes 156-166

```
const [predictRes, visualRes] = await Promise.all([
  fetch(`${API_BASE}/predict${query}`, {
    method: "POST",
    body: jsonFormData,
  }),

  fetch(`${API_BASE}/predict/visual${query}`, {
    method: "POST",
    body: visualFormData,
  }),
]);
```

- `Promise.all` attend les deux réponses : le JSON et l'image annotée.

### Questions difficiles

**`Promise.all` rend-il l'analyse deux fois plus rapide ?**

Non. Les deux requêtes partent ensemble, mais le serveur traite une image à la fois. Le modèle tourne donc deux fois pour la même image. Le plus simple serait de dessiner l'annotation à partir du JSON, déjà suffisant pour le calque SVG, et d'économiser une inférence.

**Le Monitoring compte-t-il alors deux fois chaque inspection ?**

Non. Seule la route `/predict` écrit dans le journal. `/predict/visual` ne le fait pas.

**Que se passe-t-il si un seul des deux appels échoue ?**

Si `/predict/visual` répond avec une erreur, le résultat s'affiche quand même, sans image annotée. Mais si la connexion est coupée, `Promise.all` rejette tout. `Promise.allSettled` traiterait les deux réponses séparément.

**Pourquoi `useRef` au lieu de `useState` ?**

Modifier un état redessine le composant. Le flux vidéo est un objet du navigateur, pas une donnée à afficher. Une `ref` garde aussi la valeur la plus récente, même dans une fonction de nettoyage créée au premier affichage.

**Pourquoi appeler `URL.revokeObjectURL` ?**

`createObjectURL` garde le fichier en mémoire tant qu'on ne libère pas l'adresse. Après des dizaines d'inspections, la mémoire augmenterait.

**Pourquoi écrire `setInspectionHistory((previous) => …)` ?**

React peut regrouper les mises à jour. Cette forme reçoit toujours la dernière valeur, donc deux inspections rapprochées ne s'écrasent pas. On crée aussi un nouveau tableau, sinon React ne verrait pas le changement.

**La webcam marchera-t-elle sur un serveur ?**

Seulement en HTTPS. Le navigateur réserve `getUserMedia` aux contextes sécurisés, avec une exception pour `localhost`. Notre conteneur sert du HTTP : il faudrait un certificat devant Nginx.

**Pourquoi `/api` fonctionne-t-il en développement et dans Docker ?**

L'interface appelle toujours `/api`. En développement, Vite retire le préfixe avec `rewrite`. Dans Docker, c'est la barre finale de `proxy_pass http://backend:8000/` qui le remplace. Sans cette barre, FastAPI recevrait `/api/predict` et répondrait 404.

**Comment rendre l'historique permanent ?**

Le stockage du navigateur est simple, mais limité à un appareil et à quelques mégaoctets. Pour une usine, il faut une base côté serveur, avec l'image, le résultat, le seuil et la version du modèle. C'est ce qui permet la traçabilité.

**Comment avez-vous testé l'interface ?**

La CI vérifie que l'interface se construit, et nous l'avons testée à la main dans le navigateur. Il n'y a pas encore de tests automatiques des composants. La suite logique serait Vitest, puis Playwright pour le parcours complet.

