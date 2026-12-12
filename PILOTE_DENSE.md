# Localisation 3D dense et contrôle qualité simulé

Le pilote initial avait peu de sujets et comprimait chaque volume avant de régresser quatre boîtes. Cet essai conserve une grille spatiale et apprend avec les masques de TotalSegmentator. Il utilise un petit encodeur-décodeur 3D avec connexions entre niveaux, quatre cartes indépendantes et une somme de Dice et BCE pondérée. Les organes sans masque exploitable sont ignorés dans la perte. L'entraînement part de poids aléatoires. Le code est propre au dépôt. [nnU-Net](https://www.nature.com/articles/s41592-020-01008-z) · [nnDetection](https://miccai2021.org/openaccess/paperlinks/2021/09/01/341-Paper1836.html) · [MedYOLO](https://pmc.ncbi.nlm.nih.gov/articles/PMC11612059/)

## Préparation et séparation

Depuis la racine du dépôt, réutiliser l'environnement de [PILOTE_LOCAL.md](PILOTE_LOCAL.md). Le manifeste de 600 sujets doit être généré avant la préparation. Les 120 cas tirés de la validation de la graine 2027 sont partagés par hachage en 60 sujets de réglage et 60 sujets réservés. Le test officiel reste absent des données préparées. Les comparaisons utilisent les mêmes sujets et organes annotés. [TotalSegmentator v3.0.0](https://zenodo.org/records/22688904)

```powershell
$Run = '../prjiav-local'
$Py = "$Run/venv/Scripts/python.exe"
& $Py -m prjiav.stage_zip ../Totalsegmentator_dataset_v300.zip "$Run/dense-cohort" --train 480 --val 120 --seed 2027
& $Py -m prjiav.dense_prepare "$Run/dense-cohort" "$Run/dense-cohort/manifest.json" "$Run/dense-prepared" --shape 96 96 96 --workers 8 --holdout 60
```

Le rééchantillonnage aligne les bords CT et masques dans le repère canonique. Les boîtes cibles restent issues des masques natifs. Le CT interpolé est tronqué à [−1200, 2000] et stocké en int16. L'entraînement utilise deux fenêtres fixes [−200, 300] et [−1000, 1000], avec transformations affines en ligne. Les boîtes prédites entourent la plus grande composante par organe, avec score moyen dans la composante. Le seuil de segmentation est sélectionné sur le réglage parmi 0,35, 0,50 et 0,65. L'AP est calculée selon le même protocole que le pilote initial. Métriques et rappel par organe sont conservés.

## Localisation et référence comparée

```powershell
$Data = "$Run/dense-prepared"
& $Py -m prjiav.dense_train $Data "$Run/dense-run-2027" --epochs 35 --batch-size 12 --evaluate-every 5 --seed 2027
& $Py -m prjiav.dense_train $Data "$Run/dense-tuned-2027" --epochs 65 --batch-size 12 --evaluate-every 5 --seed 2027 --lr 0.00035 --init "$Run/dense-run-2027/model.pt"
$Model = "$Run/dense-tuned-2027/model.pt"
& $Py -m prjiav.dense_eval $Model $Data "$Run/dense-holdout-2027" --partition holdout --device cuda --batch-size 12 --seed 2027
& $Py -m prjiav.fixed_reference $Data "$Run/fixed-large-2027" --epochs 100 --batch-size 12 --seed 2027
& $Py -m prjiav.infer $Model "$Run/dense-cohort/s0045/ct.nii.gz" --device cuda
```

Choisir le checkpoint via les métriques de réglage avant d'ouvrir la partition réservée. La seconde phase part du meilleur checkpoint de la première et initialise un nouvel optimiseur. La référence à boîtes fixes utilise les mêmes cas et la même résolution, avec les pertes et le canal du modèle historique. La comparaison porte sur deux pipelines complets et ne chiffre pas l'effet isolé de l'architecture, des fenêtres ou de l'augmentation. Les organes à masque naturellement vide restent indéterminés et sont exclus de l'AP. Le temps de forward est mesuré sur des entrées chargées, batch 1. Les entrées NIfTI et DICOM classique passent par le même point d'entrée.

## Couverture et intensité

```powershell
& $Py -m prjiav.dense_coverage $Model $Data "$Run/dense-coverage-2027" --seed 2027 --batch-size 12 --device cuda
& $Py -m prjiav.hu_reference "$Run/dense-cohort" "$Data/partitions.json" "$Run/hu-reference-2027" --workers 6 --seed 2027
& $Py -m prjiav.stage_zip ../Totalsegmentator_dataset_v300.zip "$Run/hu-extra-holdout" --train 0 --val 45 --seed 2027 --exclude-manifest "$Run/dense-cohort/manifest.json" --exclude-manifest "$Run/pilot-cohort/manifest.json"
& $Py -m prjiav.hu_reference "$Run/dense-cohort" "$Data/partitions.json" "$Run/hu-wide-2027" --workers 6 --seed 2027 --protocol wide --external-holdout "$Run/hu-extra-holdout"
```

La couverture est estimée sur un benchmark de crops axiaux contrôlés. Les masques éligibles doivent avoir une marge dans la grille rééchantillonnée et leur fraction conservée découle du crop connu. L'heuristique fixe un seuil de confiance et une marge axiale sur les cas de réglage. Dans ce cadre, les masques sources permettent de distinguer couverture estimée, perte partielle et retrait entier. Sur une acquisition originale, une non-détection ou un contact au bord laisse l'état réel indéterminé.

Le contrôle HU est une référence indépendante, apprise sur histogrammes, percentiles et mesures de plateaux et de quantification d'échantillons tirés des CT natifs après mise à l'échelle NiBabel. Les acquisitions réservées portent des variantes simulées par offset, gain, clipping ou quantification. Le protocole élargi ajoute des perturbations plus faibles et une plage de paramètres plus large. Les familles restent connues à l'entraînement. Les scores ne portent pas sur des défauts de conversion réels.

## Juliet

Les scripts précédents restent utilisables. Pour la référence 3D, préparer les NPZ depuis une allocation disposant de Python, NiBabel, NumPy et SciPy. Conserver les NPZ et les sorties hors du dépôt. Lancer ensuite `sbatch --account="$SLURM_ACCOUNT" scripts/dense_juliet.sbatch "$CODE" "$PREPARED" "$RUN"` depuis le snapshot. Le script lance les deux phases et enregistre code, entrées et dépendances. Comparer les résultats de réglage avant de lancer explicitement l'évaluation réservée dans une allocation. L'exécution du script sur Juliet reste à vérifier.
