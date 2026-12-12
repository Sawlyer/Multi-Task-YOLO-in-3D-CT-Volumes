# Localisation des organes et contrôle qualité des scanners 3D

*Projet PRJIAV · CREATIS · INSA Lyon · Bilan des expériences locales · 12 décembre 2026*

## Résumé

Le projet cherche à répondre à trois questions à partir d'un scanner. Où sont le foie, les deux reins et la rate ? Le champ d'acquisition coupe-t-il un organe ? La conversion du fichier a-t-elle altéré les intensités ?

Le premier pilote a permis de lire les données et d'entraîner plusieurs modèles sur une RTX 5080. Sur quatre scanners distincts, leurs boîtes étaient trop imprécises pour atteindre le seuil de recouvrement retenu. L'entraînement est ensuite passé à 480 scanners et le nouveau modèle a appris à repérer les organes voxel par voxel, avant de calculer les boîtes.

Sur **60 scanners réservés**, la nouvelle référence 3D atteint **0,890 de mAP au seuil IoU 0,50**, contre **0,097 pour l'ancien modèle réentraîné sur les mêmes 480 scanners**. Au seuil plus strict de 0,75, elle atteint 0,540. Le foie est l'organe le mieux localisé. Le rein droit concentre les plus gros écarts.

Pour le contrôle qualité, les troncatures simulées atteignent **0,950 de F1 macro**. La classification de quatre familles de défauts d'intensité simulés atteint **0,996 de F1 macro** sur la simulation la plus faible, sur 45 scanners supplémentaires. La validation sur des défauts réels annotés reste à faire.

Un benchmark court a ensuite exécuté les codes d'origine de RadYOLO, MedYOLO et nnU-Net sur le même sous-ensemble annoté. **RadYOLO obtient le meilleur score externe, 0,508 de mAP à IoU 0,50.** À taille d'entraînement et budget court comparables, notre modèle dense atteint 0,722.

## Parcours de lecture

- Pages 2 à 4 · Du scanner à la mesure. Formats, organes, données, partitions et sens des scores.
- Pages 5 à 9 · Localisation. Petit pilote, YOLO par coupe, modèle 3D dense et références externes.
- Pages 10 et 11 · Couverture et intensités. Fabrication des défauts, mesures et erreurs.
- Pages 12 à 15 · Exécution, reprise sur Juliet, état des livrables et références.

Le meilleur localisateur est une référence de segmentation 3D. Le contrôle de couverture s'appuie sur ses sorties, tandis que le contrôle d'intensité utilise un modèle séparé. L'adaptation YOLO multitâche réunissant les trois fonctions reste un objectif du projet.

<!-- page -->

# 1 Comprendre ce que contient un scanner

## Image, volume et coordonnées

Un scanner CT contient des coupes du corps. Une coupe est une image 2D. En les empilant, on obtient un volume. Un **voxel** est l'équivalent 3D d'un pixel, avec une taille mesurée en millimètres dans chacune des trois directions. Pour connaître la position d'un voxel dans l'espace physique, le programme utilise la géométrie du fichier. Deux volumes aux mêmes dimensions en voxels peuvent couvrir des longueurs différentes en millimètres.

Le **DICOM** classique fournit une série de fichiers, souvent un fichier par coupe. Le chargeur vérifie la cohérence géométrique de la série et ordonne les coupes d'après leurs positions physiques. Les noms de fichiers peuvent être désordonnés. Le **NIfTI**, utilisé par TotalSegmentator, contient généralement le volume complet et une transformation vers l'espace physique. Le projet utilise le repère RAS pour traiter les axes et la latéralité de façon cohérente. RAS désigne les directions droite, antérieure et supérieure.

## Intensités, organes et champ d’acquisition

L'intensité CT s'exprime habituellement en **unités de Hounsfield**, ou HU. L'eau se situe autour de 0 HU et l'air autour de −1 000 HU. Une pente et un décalage peuvent convertir les valeurs stockées en intensités. Le chargeur DICOM applique cette conversion sur chaque coupe. Une erreur de pente ou de décalage dérègle les valeurs même quand les contours du corps restent reconnaissables.

Le **masque** d'un organe indique quels voxels lui appartiennent. Une **boîte** en donne une localisation compacte, comme un carton rectangulaire ajusté autour de l'organe. Les quatre cibles sont le foie, le rein gauche, le rein droit et la rate. Côté calcul, chaque boîte est définie par deux coins XYZ. La borne supérieure est exclue, ce qui facilite le calcul des tailles et du recouvrement.

Le **champ d'acquisition** est ce que le scanner a enregistré. Si l'acquisition s'arrête au milieu d'un rein, on peut localiser sa partie visible et signaler une troncature. Un masque source vide peut avoir plusieurs explications, dont le champ couvert et les limites de l'annotation. Le protocole traite donc ces situations comme indéterminées pour les mesures concernées.

<!-- page -->

# 2 D’où viennent les données

## Archive et audit

TotalSegmentator v3.0.0 contient **1 939 CT** et des segmentations pour **117 structures**. Le projet exploite le CT et quatre fichiers de masques par sujet. L'archive locale, 37,4 Go, a été vérifiée contre le MD5 officiel **0728beea76475e92cdb3160e228265d1**. Le programme extrait les fichiers nécessaires aux sujets sélectionnés. Les fichiers d'imagerie et les résultats restent à part du dépôt Git. [Notice TotalSegmentator v3][data]

L'outil d'audit compare dimensions, espacement, orientation et transformation CT–masques. Il vérifie que les masques sont binaires, mesure des quantiles d'intensité et superpose les contours sur trois coupes. Sur trois cas contrôlés en détail, deux présentaient les quatre masques et un les avait tous vides. Un cas avec des masques présents avait des intensités allant de −8 649 à 8 841. Environ 1,26 % de ses voxels dépassaient la fenêtre d'entrée du pilote. Cette observation motive une vérification de provenance et de conversion.

## Séparation des sujets

**Petit pilote.** Graine 2026. Le manifeste complet donnait 1 653 sujets d'entraînement, 177 de validation et 109 de test officiel. Un sous-ensemble de 8 sujets d'entraînement et 4 de validation a fourni 44 et 21 variantes.

**Campagne dense.** Graine 2027. Le programme a extrait 600 sujets. Il en a affecté 480 à l'entraînement, 60 au réglage et 60 à l'évaluation réservée. Les 60 réservés étaient distincts des sujets du premier pilote. Une extraction supplémentaire, excluant les deux cohortes précédentes, a donné 45 sujets pour le second contrôle HU.

Un sujet conserve toutes ses coupes, troncatures et corruptions dans la même partition. Cette règle évite qu'un modèle retrouve à l'évaluation une version modifiée d'un scanner déjà vu. L'inventaire ZIP a repéré deux groupes de candidats doublons par taille et CRC, exclus des extractions. Un SHA-256 du flux NIfTI décompressé complète cette vérification dans chaque extraction. Les métadonnées publiques ne fournissent pas d'identifiant patient. Deux examens distincts d'un même patient peuvent échapper au contrôle. Les 109 scanners du test officiel sont restés réservés.

<!-- page -->

# 3 Comment lire les mesures

## Recouvrement des boîtes

L'**IoU** compare le volume commun à deux boîtes avec le volume total qu'elles occupent ensemble. Deux boîtes identiques donnent 1. Deux boîtes disjointes donnent 0. Un seuil de **0,50** exige que leur partie commune représente au moins la moitié de leur union. Passer à **0,75** impose une localisation plus précise.

L'**AP**, ou précision moyenne, classe les prédictions d'un organe par score et examine combien de boîtes correctes apparaissent au fur et à mesure. La précision décrit la part des prédictions obtenues qui sont correctes. Le rappel décrit la part des cibles retrouvées. L'AP utilisée ici interpole la relation précision–rappel sur 101 niveaux. La **mAP** moyenne l'AP des quatre organes disposant de cibles positives. On indique toujours le seuil IoU. Une mAP de 0,890 résume la qualité des boîtes et leur classement, et ne se lit pas comme un pourcentage brut de scanners réussis.

<!-- figure iou -->

## Classification et temps de calcul

Le **F1** combine précision et rappel pour une classe. Un F1 macro donne le même poids à chaque classe prise en compte. Les effectifs restent importants. Dans le premier pilote, la validation comptait quatre exemples de troncature simulée et aucun exemple de retrait entier simulé.

L'entraînement ajuste les paramètres. Le **réglage** choisit un seuil ou un checkpoint, c'est-à-dire des poids sauvegardés. La **cohorte réservée** mesure le checkpoint choisi sur des sujets distincts. Le **test officiel** demeure une étape d'évaluation ultérieure. L'intervalle de confiance du modèle dense rééchantillonne les 60 sujets avec remise sur 500 tirages. Il décrit l'incertitude liée à cette cohorte.

La **latence** mesure le temps par volume. La médiane donne un temps typique et le 95e percentile un temps dépassé par quelques cas. La **VRAM** est la mémoire du GPU. Les pics indiqués ici sont les allocations PyTorch. Le périmètre du chronométrage varie selon la méthode.

<!-- page -->

# 4 Le premier pilote volumique

## Ce qui a été exécuté

Chaque CT et ses variantes ont été ramenés à **64 × 64 × 48 voxels**. Le modèle **2,5D** traite des triplets de coupes voisines avec des convolutions 2D, puis agrège les caractéristiques le long de la profondeur. Le modèle **3D** traite le volume avec des convolutions dans les trois directions. Les deux apprennent une boîte par organe. Les essais multitâches ajoutent une sortie par organe pour la couverture et une sortie par volume pour la famille de perturbation HU.

Une seconde paire de modèles reprend le backbone de **YOLO11n** jusqu'au bloc SPPF, qui agrège plusieurs voisinages spatiaux. Elle réutilise les têtes volumiques du pilote. La variante 2,5D encode les triplets. La variante 3D adapte les convolutions, la normalisation par lot et le max-pooling aux volumes. Le détecteur dense et les autres étages de YOLO11 restent hors de ce prototype. [Configuration YOLO11n][yolo]

Sur deux sujets et 11 variantes réutilisées volontairement, la perte a baissé de **3,208 à 0,607** en 2,5D et de **3,367 à 0,543** en 3D. Le GPU a produit des gradients, les checkpoints ont été relus et l'inférence a fonctionné. Cette expérience vérifie que le modèle peut apprendre les exemples qu'il voit.

## Ce qui a échoué sur des sujets distincts

Huit entraînements volumiques ont croisé les quatre variantes ci-dessous avec la détection seule et le multitâche. Même résolution, 15 époques, batch 2, 330 mises à jour et 21 variantes de validation issues de quatre sujets.

- **Référence 2,5D** · mAP à IoU 0,25 de 0 en détection seule et 0,025 en multitâche. F1 macro multitâche de 0,455 pour la couverture et 0,397 pour les HU.
- **Référence 3D** · mAP à IoU 0,25 de 0 et 0,025. F1 de 0,455 et 0,310.
- **Backbone YOLO11n 2,5D** · mAP à IoU 0,25 de 0,042 et 0,009. F1 de 0,468 et 0,397.
- **Backbone YOLO11n 3D** · mAP à IoU 0,25 de 0,002 et 0,018. F1 de 0,665 et 0,317. Seule mAP à IoU 0,50 au-dessus de zéro sur les variantes, à 0,005.

Sur les quatre CT sources, toutes les mAP à IoU 0,50 étaient nulles. À cette taille de cohorte, les écarts entre détection seule et multitâche restent exploratoires. Les têtes auxiliaires restaient instanciées dans les deux réglages, et le mode détection seule retirait leurs pertes. Les erreurs incluaient des boîtes de reins trop décalées en Y et une boîte de rate trop haute en Z.

<!-- page -->

# 5 Le témoin YOLO par coupe

## Pourquoi un témoin séparé

YOLO11n d'Ultralytics détecte des objets dans une image. Pour tester son usage sur CT, le projet code trois coupes axiales consécutives dans les trois canaux d'une image PNG. La boîte à prédire correspond à la coupe centrale. Une coupe centrale sur quatre est exportée. La fenêtre fixe [−200, 300] HU est convertie en 8 bits. Les augmentations qui mélangent les canaux, modifient les couleurs ou inversent les côtés sont désactivées. Le témoin a été entraîné à partir de la configuration YOLO11n, avec 5 époques, une taille d'image de 160 et des lots de 8.

## Remonter de la coupe au volume

1. Pour chaque organe et chaque coupe, le programme garde la boîte au meilleur score.
2. Il rassemble les coupes positives consécutives selon le pas d'échantillonnage.
3. Il retient la suite dont la somme des scores est la plus élevée.
4. Il forme l'enveloppe des boîtes en XY, estime les limites en Z à partir des coupes voisines et affecte à la boîte finale le meilleur score de la suite.

Cette règle permet de calculer une AP 3D aux mêmes seuils que pour les modèles volumiques. Elle peut aussi rater l'extension d'un organe si plusieurs coupes centrales n'ont pas de détection. La fenêtre 8 bits préserve une partie de l'information utile à l'anatomie et écrête les valeurs hors fenêtre.

## Résultats

Sur **142 images** issues de quatre CT de validation, la mAP 2D au seuil 0,50 est **0,0077** au dernier checkpoint. Après reconstruction, la mAP 3D vaut **0,126 à IoU 0,25** et **0 à IoU 0,50 et 0,75**. Le rein droit porte le seul score non nul à 0,25, avec une AP de 0,505.

Le témoin prend en moyenne **150 ms par volume** et atteint **54,29 MiB** d'allocations PyTorch. La mesure inclut la lecture des PNG, les prédictions par lot, le filtrage des boîtes et leur reconstruction. Les modèles volumiques du premier pilote ont été chronométrés après chargement du tenseur, avec une médiane de 0,36 à 2,69 ms par source selon le modèle. Les périmètres et les budgets diffèrent.

Le résultat du témoin décrit un petit entraînement, sur peu de cas. Les références MedYOLO et nnDetection décrivent des détecteurs médicaux 3D avec leurs propres données, prétraitements et protocoles. [MedYOLO][medyolo] · [nnDetection][nndetection]

<!-- page -->

# 6 Pourquoi passer à un modèle dense

Les boîtes directes étaient apprises à partir de huit scanners et d'une représentation spatiale compressée. Le projet a testé un ensemble de changements. L'échantillon est passé à **480 scanners d'entraînement** et l'annotation a été utilisée à l'échelle de chaque voxel. L'approche reprend le principe des cartes spatiales à plusieurs résolutions, utilisé en segmentation médicale. Le modèle a été entraîné à partir de poids aléatoires. [nnU-Net][nnunet]

<!-- figure pipeline -->

## Du fichier à la boîte prédite

1. **Préparer le volume.** CT et masques sont alignés dans le même repère. La grille d'entrée fait 96³. Le CT est interpolé et ses valeurs sont bornées entre −1 200 et 2 000 HU. Deux fenêtres alimentent le modèle, [−200, 300] et [−1 000, 1 000].
2. **Apprendre à segmenter.** L'encodeur réduit la résolution pour observer le contexte. Le décodeur remonte vers une grille plus fine et récupère des informations des niveaux précédents. Il produit quatre cartes, une par organe. La perte combine le recouvrement des masques, via Dice, et une erreur de classification par voxel. Un organe indéterminé est ignoré dans la perte.
3. **Convertir la carte en boîte.** Le programme applique un seuil de probabilité, retient la plus grande composante de voxels connectés et prend la boîte qui la contient. Le score de boîte est la probabilité moyenne dans cette composante. Les boîtes sont convertibles en indices voxel et en coordonnées physiques.

## Réglage avant évaluation

L'entraînement utilise des transformations affines en ligne, AdamW, des lots de 12 et la précision mixte CUDA. Après 35 époques lancées, le meilleur checkpoint provient de l'époque 30 et vaut 0,841 de mAP à IoU 0,50 sur les 60 cas de réglage. Une seconde phase redémarre avec un taux d'apprentissage plus faible. Son meilleur checkpoint apparaît à l'époque 35 de la reprise, au seuil de carte 0,35, et atteint 0,890 sur le réglage. Le modèle choisi cumule donc **65 époques effectives**. Son empreinte SHA-256 a été enregistrée avant l'évaluation réservée.

<!-- page -->

# 7 Résultats de localisation

## Comparaison sur les mêmes scanners

La référence fixe historique a été réentraînée sur les mêmes 480 sujets à résolution 96³. Ce contrôle mesure le niveau atteint par l'ancienne méthode quand elle dispose de la nouvelle cohorte. Un troisième témoin utilise une boîte médiane par organe calculée sur le train, indépendamment du contenu de l'image. Les trois approches sont évaluées sur les mêmes 60 cas réservés.

<!-- figure scores -->

Le modèle dense atteint **0,954 / 0,890 / 0,540** de mAP aux seuils IoU **0,25 / 0,50 / 0,75**. L'intervalle bootstrap à 95 % pour la mAP à 0,50 est **0,836 à 0,950**. La référence fixe donne **0,097** à 0,50 et la boîte médiane **0,019**. Le contrôle montre un gain au-delà du changement de cohorte dans cette comparaison. Architecture, supervision, fenêtres, augmentation et ordonnanceur changent ensemble.

- **Foie** · AP à 0,50 de **0,970**, sur 46 cibles. AP à 0,75 de 0,793.
- **Rein gauche** · **0,887**, sur 41 cibles. AP à 0,75 de 0,475.
- **Rein droit** · **0,826**, sur 42 cibles. AP à 0,75 de 0,391.
- **Rate** · **0,878**, sur 44 cibles. AP à 0,75 de 0,503.

L'IoU moyen, en donnant le même poids à chaque organe, vaut **0,740**. Au moins trois boîtes de rein droit correspondaient à des composantes détectées dont l'IoU avec la cible restait inférieur à 0,09. Ce type d'erreur signale une mauvaise localisation même quand le modèle a trouvé une région plausible.

Sur RTX 5080, après chargement et fenêtrage, le forward présente une médiane de **1,69 ms** et un p95 de **2,24 ms**. Avec transfert des scores et reconstruction des boîtes, les temps sont **4,14 et 5,30 ms**. Le pic d'allocation est de **154,52 MiB**, dont 101,25 MiB de cache d'entrée. Batch 1, dix forwards de chauffe puis un passage sur chacun des 60 volumes.

<!-- page -->

# 8 Comparer RadYOLO MedYOLO et nnU-Net

## Les trois codes officiels ont tourné

**RadYOLO** adapte YOLO11 à la détection et à la segmentation 3D. L'essai entraîne son détecteur de boîtes, avec la variante nano. **MedYOLO** adapte une architecture issue de YOLOv5 à la prédiction de boîtes 3D à partir d'ancres. **nnU-Net v2** configure et entraîne un réseau de segmentation. Ses masques sont convertis en boîtes pour la mesure. Chaque code part de poids aléatoires. [RadYOLO][rad] · [MedYOLO][medyolo] · [nnU-Net][nncode]

## Un protocole court et commun

Les quatre méthodes sont entraînées sur **256 CT renseignés pour les quatre organes**, avec **25 CT de réglage, 20 époques planifiées, 43 lots par époque et une grille de 96³**. Le modèle dense PRJIAV est réentraîné sur ce sous-ensemble. Les **60 scanners réservés** restent ceux de la campagne précédente. La comparaison conserve une boîte par organe et ignore les cibles indéterminées. Le chiffre de 0,890 du modèle dense sur 480 sujets relève de la campagne précédente.

<!-- figure external -->

- **RadYOLO** · mAP 3D de **0,886 / 0,508 / 0,055** aux seuils IoU **0,25 / 0,50 / 0,75**. Meilleure référence externe à 0,50. À 0,75, beaucoup de boîtes restent trop décalées ou trop larges.
- **MedYOLO** · **0,632 / 0,205 / 0,011**. Le foie atteint 0,594 d'AP à 0,50. Les boîtes des deux reins et de la rate concentrent les erreurs.
- **nnU-Net** · **0,450 / 0,363 / 0,205**. À 0,50, le foie atteint 0,931 et la rate 0,522 d'AP. Les deux reins restent à 0 dans cet entraînement court.
- **Dense PRJIAV réentraîné** · **0,890 / 0,722 / 0,336** dans le protocole à 256 sujets.

Le budget court limite les conclusions après convergence, en particulier pour nnU-Net. Les normalisations, pertes et règles de sélection diffèrent. Les résultats décrivent les recettes testées sur ce jeu. Les commandes et ajustements Windows figurent dans le [guide des références externes][extguide].

<!-- page -->

# 9 Détecter une troncature simulée

## Construire une réponse connue

Dire si un organe entier était dans un scanner demande une référence fiable. Le projet sélectionne des masques sources éloignés des bords dans la grille rééchantillonnée. Ils servent de **proxy de couverture**. Le programme coupe une partie du volume axial et compte les voxels du masque qui restent. La fraction conservée définit trois situations.

- **Couverture estimée.** Volume source éligible, sans coupe artificielle.
- **Troncature partielle simulée.** Le crop conserve entre 15 % et 85 % du masque selon le cas.
- **Hors champ simulé.** Le crop retire la totalité du masque éligible.

Un masque source vide, absent ou en contact avec le bord est indéterminé pour ce protocole. Sur une acquisition originale, une non-détection ou un contact au bord ne suffit pas pour conclure sur l'anatomie.

## Mesure et interprétation

La méthode utilise le score de la composante calculée par le localisateur et sa marge par rapport aux faces axiales. Les seuils ont été choisis sur les 60 scanners de réglage. La règle retenue demande une confiance d'au moins 0,80 et utilise le contact axial comme signal de troncature dans les conditions du benchmark.

Sur les 60 scanners réservés, le **F1 macro atteint 0,950**. Le score par classe est de **0,966** pour la couverture estimée, **0,947** pour la troncature partielle et **0,938** pour le retrait entier simulé. Les effectifs sont de 142, 142 et 141 cas par organe et scénario. Plusieurs organes et variantes d'un même scanner contribuent à ces effectifs.

Sur 141 retraits entiers, 129 sont reconnus, 6 sont classés partiels et 6 couverts. Parmi les 142 troncatures partielles, 135 sont correctement classées, 2 sont classées couvertes et 5 retirées entièrement. Ces erreurs comptent parce qu'un score global peut masquer une confusion entre absence de détection et sortie complète du champ.

Le benchmark valide la méthode sur des coupes artificielles dont la vérité terrain est connue. Passer aux troncatures réelles demandera des scanners documentés ou une annotation de la couverture, avec une définition commune des cas indéterminés.

<!-- page -->

# 10 Détecter une erreur de conversion simulée

## Corruptions testées

Les contrôles partent de scanners déjà convertis. Le programme crée des variantes pour mesurer l'effet de transformations connues.

- **Offset** · ajouter une constante aux intensités.
- **Gain** · multiplier les intensités par une valeur incorrecte.
- **Écrêtage** · limiter les valeurs en dessous et au-dessus de deux bornes.
- **Quantification** · arrondir les intensités à des niveaux plus espacés.

La cinquième classe est la **source publiée**. Elle sert de contrôle expérimental. Le projet a vérifié que les quatre perturbations laissaient encore des différences après le redimensionnement du petit pilote. Une normalisation propre à chaque scanner par moyenne et écart type pourrait annuler une transformation affine des intensités et effacer le défaut recherché.

Dans la seconde campagne, un petit réseau de classification reçoit des statistiques calculées sur le CT natif après mise à l'échelle. Il exploite l'histogramme, certains percentiles, les plateaux aux valeurs extrêmes et la fréquence de valeurs arrondies. Les classes restent distinctes dans les mesures.

## Le premier modèle a révélé un piège

Entraîné sur de fortes perturbations, le modèle atteint **0,997 de F1 macro** sur la simulation d'origine et seulement **0,308** sur des perturbations plus faibles. Beaucoup d'offsets faibles ont été classés source. Plusieurs gains ou écrêtages faibles ont été classés offset. Le résultat initial dépendait de la plage de paramètres de fabrication.

Après élargissement de l'entraînement à des offsets plus faibles, des gains plus variés, des fenêtres plus larges et plusieurs pas de quantification, une nouvelle cohorte de **45 scanners** a été réservée. Le F1 macro atteint **1,000** sur le protocole d'origine et **0,996** sur les perturbations plus faibles. Une variante sur 225 est mal classée sur ce dernier protocole, un offset confondu avec la source.

Les quatre familles et les plages de paramètres sont représentées pendant l'entraînement élargi. Le résultat mesure la reconnaissance de ces familles sur de nouveaux scanners. Les conversions défectueuses réelles, les artefacts locaux et les défauts combinés demandent une évaluation dédiée.

<!-- page -->

# 11 Du code aux preuves d’exécution

## Ce que fait chaque partie

- **Inventorier et auditer.** `stage_zip` sélectionne les sujets à partir du manifeste. `audit` contrôle les grilles, les masques et les intensités et produit des vues avec contours.
- **Préparer et simuler.** `prepare` produit les entrées et les variantes du premier pilote. `dense_prepare` préserve les masques pour la supervision voxel par voxel.
- **Entraîner.** `train` pilote les références historiques. `yolo_train` entraîne le témoin par coupe et `yolo_volume` agrège ses prédictions. `dense_train` sélectionne le checkpoint dense.
- **Vérifier et utiliser.** `dense_eval` mesure le résultat réservé. `fixed_reference` réentraîne l'ancien modèle sur la même cohorte. `dense_coverage` et `hu_reference` évaluent les simulations. `infer` relit les checkpoints et produit des coordonnées à partir d'un NIfTI ou d'une série DICOM classique.

## Matériel et vérifications

Le travail local a utilisé **Windows 11**, **Python 3.12.10**, une **RTX 5080** de 16 Go, le pilote **621.47** et **PyTorch 2.9.1+cu128**. Le contrôle a affiché CUDA disponible, une capacité de calcul 12.0 et des gradients CUDA pour les deux références. L'environnement Ultralytics du témoin utilisait la version 8.3.228. [Roues PyTorch][torch] · [Matrice CUDA NVIDIA][cuda]

**13 tests unitaires** passent. Ils couvrent l'ordre et la mise à l'échelle DICOM, les grilles NIfTI, la reconstruction 3D, le rappel, les troncatures, l'ignorance des labels inconnus et la conversion des axes des boîtes externes. Le nouveau modèle a été relu sur un NIfTI réel et une série DICOM synthétique. Le point d'entrée historique a également été relancé avec un ancien checkpoint. Le DICOM synthétique vérifie le fonctionnement logiciel. La performance sur DICOM réel reste inconnue.

## Traces à garder avec chaque expérience

Conserver hors de Git le manifeste, la provenance et le checksum du dataset, les versions Python et PyTorch, la graine, les arguments du run, les poids, les journaux, les métriques et les prédictions. Relier chaque exécution à un snapshot du code. Les mesures du rapport viennent des objets de résultat et des journaux, détaillés en annexe.

<!-- page -->

# 12 GitHub et reprise du projet

## Ce que disent les neuf tickets

- **[#1][i1] et [#2][i2] · Cadrage et données.** Les références et le protocole local sont documentés. Les anciens journaux Juliet attestent l'inventaire. L'état du cluster et du job 155579 reste à reconfirmer.
- **[#3][i3] et [#4][i4] · Audit, partitions et simulations.** Les outils, les boîtes et les variantes sont exécutables. La vérification d'un regroupement complet par patient reste limitée par les métadonnées.
- **[#5][i5] · Entrée DICOM.** Tri, géométrie et mise à l'échelle vérifiés sur une série synthétique. La validation sur des acquisitions réelles reste à organiser.
- **[#6][i6] à [#8][i8] · Références et multitâche.** Témoin YOLO par coupe, backbones 2,5D et 3D et comparaison des pertes réalisés en local. L'intégration des fonctions dans un YOLO volumique unique reste à faire. [Ticket sur les têtes auxiliaires][i7]
- **[#9][i9] · Benchmark et livraison.** Résultats locaux, erreurs, temps et mémoire disponibles. Le test officiel, la comparaison sur plusieurs graines et les cas réels annotés restent à exécuter.

## Reprendre sur Juliet

Slurm réserve les ressources sur le cluster Juliet. Apptainer lance ensuite l'environnement logiciel avec le GPU. Le dépôt fournit des scripts d'audit, d'extraction et d'entraînement. Leur syntaxe a été vérifiée localement. Le script dense doit encore être exécuté sur Juliet. Une courte allocation permettra de contrôler le conteneur, les dépendances, le stockage et le GPU avant de relancer les deux phases.

## Décisions scientifiques encore ouvertes

Figer le protocole avant le test officiel. Mesurer plusieurs graines et, si possible, une cohorte externe. Analyser les échecs du rein droit à forte IoU. Rassembler des CT annotés pour la couverture réelle, les défauts de conversion et l'entrée DICOM. Comparer les modèles à budget égal et avec le même périmètre de latence. Pour le livrable YOLO, intégrer les têtes, puis mesurer l'effet du partage des couches sur les trois tâches.

TotalSegmentator v3 est sous CC BY 4.0. Ultralytics 8.3.228 publie son code sous AGPL-3.0 et propose une licence Enterprise. Vérifier les conditions applicables avant de redistribuer une intégration ou des poids. [Données et licence][data] · [Licence de la version Ultralytics utilisée][license]

<!-- page -->

# Annexe A Reproduire et vérifier les résultats

Les commandes complètes pour Windows et Juliet se trouvent dans `PILOTE_LOCAL.md`, `PILOTE_DENSE.md` et `WORKFLOW.md`. Exécuter depuis la racine du dépôt dans un environnement dédié. L'exemple suppose que les fichiers restent dans le dossier voisin.

```powershell
$Run = '../prjiav-local'
$Py = "$Run/venv/Scripts/python.exe"
& $Py -m unittest discover -s tests -v
& $Py -m prjiav.stage_zip ../Totalsegmentator_dataset_v300.zip `
  "$Run/dense-cohort" --train 480 --val 120 --seed 2027
& $Py -m prjiav.dense_prepare "$Run/dense-cohort" `
  "$Run/dense-cohort/manifest.json" "$Run/dense-prepared" `
  --shape 96 96 96 --workers 8 --holdout 60
& $Py -m prjiav.dense_train "$Run/dense-prepared" `
  "$Run/dense-run-2027" --epochs 35 --batch-size 12 --seed 2027
& $Py -m prjiav.dense_train "$Run/dense-prepared" `
  "$Run/dense-tuned-2027" --epochs 65 --batch-size 12 --seed 2027 `
  --lr 0.00035 --init "$Run/dense-run-2027/model.pt"
$Model = "$Run/dense-tuned-2027/model.pt"
& $Py -m prjiav.dense_eval $Model "$Run/dense-prepared" `
  "$Run/dense-holdout-2027" --partition holdout --batch-size 12
```

Les dossiers de sortie doivent être libres. Dans l'expérience décrite, le meilleur checkpoint provenait de la phase de reprise. Après un nouvel entraînement, choisir le checkpoint via les métriques de réglage avant d'ouvrir la partition réservée. La reproduction des chiffres dépend aussi du calcul GPU et des bibliothèques.

## Où retrouver les mesures d’origine

Dans la copie locale, `prjiav-local` contient les éléments suivants.

- `BILAN.md`, `COMMANDES.md` et `comparison.json` · Premier pilote, tests, commandes et comparaison.
- `yolo-volume.json` · Agrégation des détections 2D.
- `BILAN_DENSE.md` et `dense-holdout-2027/metrics.json` · Résultats réservés, AP, latence, mémoire et comparaison à la boîte médiane.
- `fixed-large-2027/metrics.json`, `dense-coverage-2027/metrics.json` et `hu-wide-2027/metrics.json` · Ancien modèle, couverture et contrôle HU élargi.
- `dense-prepared/partitions.json` et `dense-frozen-checkpoint.sha256` · Affectation des sujets et empreinte du checkpoint sélectionné.
- `external/` · Clones, manifeste commun et mesures des références externes. [Guide des références externes][extguide].

<!-- page -->

# Annexe B Sources

## Cadrage et projet

- Fiche de sujet PRJIAV, « Multi-Task YOLO for Quality Control and Anatomical Localization in 3D CT Volumes », CREATIS, INSA Lyon. Document local de cadrage. Le courriel de démarrage privilégie TotalSegmentator.
- [Dépôt public PRJIAV][repo] · [Liste des tickets #1 à #9][issues]. Les tickets décrivent les critères de fin. Les métriques de ce rapport proviennent des deux campagnes exécutées dans la copie locale.
- [TotalSegmentator v3.0.0][data] · Jakob Wasserthal, University Hospital Basel, DOI 10.5281/zenodo.22688904. [Article de référence][article].

## Architectures et logiciel

- [Ultralytics YOLO11n, configuration v8.3.228][yolo]. Architecture utilisable pour la détection par coupe et point de départ des prototypes. [Licence de cette version][license].
- [nnU-Net][nnunet] · Isensee et al., Nature Methods, 2021. Méthode de segmentation biomédicale configurée à partir des propriétés des données.
- [nnDetection][nndetection] · Baumgartner et al., MICCAI, 2021. Référence de détection médicale 3D.
- [MedYOLO][medyolo] · Sobek et al., Journal of Imaging Informatics in Medicine, 2024. Détecteur d'objets médicaux tridimensionnels.
- [Versions de PyTorch][torch] · [Matrice de compatibilité CUDA NVIDIA][cuda].

## Termes techniques utilisés

**Backbone** · partie du réseau qui extrait des caractéristiques. **Tête** · partie du réseau qui prédit une boîte, une classe ou une carte. **Époque** · passage sur les exemples d'entraînement. **Batch** · groupe d'exemples traité en une fois. **Checkpoint** · poids et informations sauvegardés pendant un entraînement. **Graine** · valeur qui initialise les tirages pseudo-aléatoires. **Proxy** · indicateur indirect, comme une marge autour d'un masque pour sélectionner un cas potentiellement couvert.

[repo]: https://github.com/Sawlyer/Multi-Task-YOLO-in-3D-CT-Volumes
[issues]: https://github.com/Sawlyer/Multi-Task-YOLO-in-3D-CT-Volumes/issues
[i1]: https://github.com/Sawlyer/Multi-Task-YOLO-in-3D-CT-Volumes/issues/1
[i2]: https://github.com/Sawlyer/Multi-Task-YOLO-in-3D-CT-Volumes/issues/2
[i3]: https://github.com/Sawlyer/Multi-Task-YOLO-in-3D-CT-Volumes/issues/3
[i4]: https://github.com/Sawlyer/Multi-Task-YOLO-in-3D-CT-Volumes/issues/4
[i5]: https://github.com/Sawlyer/Multi-Task-YOLO-in-3D-CT-Volumes/issues/5
[i6]: https://github.com/Sawlyer/Multi-Task-YOLO-in-3D-CT-Volumes/issues/6
[i7]: https://github.com/Sawlyer/Multi-Task-YOLO-in-3D-CT-Volumes/issues/7
[i8]: https://github.com/Sawlyer/Multi-Task-YOLO-in-3D-CT-Volumes/issues/8
[i9]: https://github.com/Sawlyer/Multi-Task-YOLO-in-3D-CT-Volumes/issues/9
[data]: https://zenodo.org/records/22688904
[article]: https://pmc.ncbi.nlm.nih.gov/articles/PMC10546353/
[yolo]: https://github.com/ultralytics/ultralytics/blob/v8.3.228/ultralytics/cfg/models/11/yolo11.yaml
[license]: https://github.com/ultralytics/ultralytics/blob/v8.3.228/LICENSE
[nnunet]: https://www.nature.com/articles/s41592-020-01008-z
[nndetection]: https://miccai2021.org/openaccess/paperlinks/2021/09/01/341-Paper1836.html
[medyolo]: https://pmc.ncbi.nlm.nih.gov/articles/PMC11612059/
[rad]: https://github.com/FraunhoferMEVIS/RadYOLO/tree/5fb261c99c4ceeaed4b8d9de7e82da4fc2486fbb
[nncode]: https://github.com/MIC-DKFZ/nnUNet/tree/3a1662f86bc873a0ade7d4dc2c28778ad71b89bf
[extguide]: https://github.com/Sawlyer/Multi-Task-YOLO-in-3D-CT-Volumes/blob/prjiav/rapport-final/BENCHMARK_EXTERNE.md
[torch]: https://pytorch.org/get-started/previous-versions/
[cuda]: https://docs.nvidia.com/datacenter/tesla/drivers/latest/cuda-toolkit-driver-and-architecture-matrix.html
