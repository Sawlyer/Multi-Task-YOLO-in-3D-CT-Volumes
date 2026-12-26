# Multi-Task YOLO in 3D CT Volumes

Research project on quality control and anatomical localization in 3D CT volumes (PRJIAV, CREATIS).

## Status

The repository contains a dataset audit, pilot annotations and simulated defects, a YOLO slice exporter, and comparable 2.5D and 3D PyTorch baselines.

The project's exploratory notes and MesoNET access guide are in the parent workspace. See [AGENTS.md](AGENTS.md) for project-specific instructions and [WORKFLOW.md](WORKFLOW.md) for the local-to-Juliet workflow.

See [PILOTE_LOCAL.md](PILOTE_LOCAL.md) for the RTX 5080 setup, the ZIP subset, the Ultralytics experiments, and the metric definitions.

See [PILOTE_DENSE.md](PILOTE_DENSE.md) for the larger evaluation, the dense 3D reference, and the simulated coverage and conversion checks.

The [project report](docs/Rapport_PRJIAV.pdf) explains the experiments and results in French. Its [Markdown source](docs/Rapport_PRJIAV.md) is also available.

See [BENCHMARK_EXTERNE.md](BENCHMARK_EXTERNE.md) for the RadYOLO, MedYOLO, and nnU-Net benchmark on a matched training subset.

See [LIMITES.md](LIMITES.md) for current methodological limits and priorities, and the [follow-up experiments](docs/Suite_experiences.md) for the native crop and YOLO resolution experiments.

The [fast YOLO filter](docs/FILTRE_YOLO.md), [results](docs/FILTRE_YOLO_RESULTATS.md), and [reproduction commands](docs/REPRODUIRE_FILTRE.md) cover transferred AMOS weights, 2D/2.5D, joint training, the official test and resource costs.

See [joint-model improvement and fresh-cohort confirmation](docs/AMELIORATION_MULTITACHE.md) for the lightweight 24-slice multitask model.

## Compute environment

The planned compute target is Juliet on MesoNET (Slurm, your assigned account, partition `mesonet`) using the validated PyTorch 25.09 Apptainer image. All GPU work must run in a Slurm allocation, not on the Juliet login node.

## Data

The initial dataset is [TotalSegmentator v3.0.0 on Zenodo](https://zenodo.org/records/22688904). Dataset files, extracted CT volumes, model weights, logs, and experiment outputs stay outside this Git repository. See `WORKFLOW.md` for the dataset location and verification steps.

## Premier audit NIfTI

Depuis la racine du dépôt, dans un environnement Python dédié, installer
`requirements-audit.txt`, puis exécuter `python -m prjiav.audit CHEMIN_SUJET --output runs/audit`.
Chaque dossier sujet contient `ct.nii.gz` et `segmentations/`.
L’audit produit un JSON et une vue de trois coupes avec contours et histogramme.
Sur Juliet, exécuter l’audit dans une allocation Slurm.

Les boîtes utilisent des indices voxel avec borne haute exclue. Le contact avec
une face du volume est un indice à examiner pour l’étude de la troncature.

Pour préparer les partitions, fournir un CSV avec les colonnes `subject` et
`patient` (facultative), puis lancer
`python -m prjiav.manifest cohorte.csv manifest.json --seed 2026`.
Contrôler les effectifs et les doublons avant de figer les partitions.
Les coupes, crops et variantes d’intensité héritent de la partition du sujet source.

## Reproduire le pilote

Installer `requirements-pilot.txt` localement ou utiliser le conteneur PyTorch
sur Juliet. Contrôler le chemin des résultats et les ressources dans les
scripts Slurm avant soumission.

```bash
python -m unittest discover -s tests -v
python -m prjiav.cohort "$DATASET" "$RUN/manifest.json"
python -m prjiav.prepare "$DATASET" "$RUN/manifest.json" "$RUN/data" --limit 4 --shape 64 64 48
python -m prjiav.train "$RUN/data" "$RUN/2.5d" --mode 2.5d
python -m prjiav.train "$RUN/data" "$RUN/3d" --mode 3d
python -m prjiav.infer "$RUN/3d/model.pt" "$SCAN" --shape 64 64 48
```

`SCAN` accepte un NIfTI ou un dossier de coupes classiques `.dcm` d'une seule
série CT. Le support DICOM est vérifié sur des fichiers synthétiques. Le loader
refuse les séries multitrames et les espacements irréguliers. Entraîner avec
`--detection-only` pour mesurer l'effet des tâches auxiliaires. Les runs
exploratoires évaluent la validation. Réserver `--evaluate-test` au protocole figé.

Pour la référence de détection Ultralytics, exporter séparément les coupes avec
`python -m prjiav.yolo_export "$DATASET" "$RUN/manifest.json" "$RUN/yolo" --limit 4`.
Le fichier `data.yaml` contient les trois partitions et les quatre classes.
Les images RGB représentent trois coupes axiales adjacentes. Valider les
conditions de distribution avant de diffuser une intégration ou des poids
Ultralytics. [Format de données Ultralytics](https://docs.ultralytics.com/datasets/detect/),
[licence Ultralytics](https://www.ultralytics.com/license).

### Résultats et protocole

L'audit initial sur Juliet a produit des JSON et des figures pour trois sujets
dans `~/prjiav/results/audit-155577/`. Les quatre masques sont vides sur
`s0000` et présents sur `s0010` et `s1366`. Les trois CT sont orientés RAS
avec un espacement d'environ 1,5 mm. Le premier percentile vaut −1024 pour
ces sujets. Cette mesure seule ne valide pas l'étalonnage HU.

Le manifeste conserve le test officiel et réserve la validation dans le train
officiel par hachage déterministe. Les métadonnées ne donnent pas d'identifiant
patient. Les variantes d'une acquisition suivent toujours leur sujet source.
Le protocole ne permet pas de confirmer l'absence de doublons interpatients.

Les baselines prédisent une boîte par organe, la visibilité, la complétude
approchée et la famille de perturbation. Les masques naturellement vides et
les complétudes indéterminées sont ignorés dans les pertes correspondantes.
Un organe sans contact avec les bords sert de proxy pour générer les crops et
ne constitue pas une confirmation de couverture anatomique complète. La classe
qualité « source » désigne le fichier publié et les intensités sont mises à
l'échelle avec des bornes fixes pour préserver les différences entre volumes.

Les fichiers `metrics.json` donnent l'AP 3D par organe à IoU 0,25/0,50/0,75,
le F1 pour les deux tâches auxiliaires, le temps de calcul et la mémoire
allouée en inférence. Les tests de performance et le benchmark scientifique
doivent distinguer les défauts simulés des défauts réels.

Après installation d'une version d'Ultralytics compatible avec l'environnement
du run, lancer le témoin de détection par coupe avec
`python -m prjiav.yolo_train "$RUN/yolo/data.yaml" "$RUN/yolo-reference"`.
Les augmentations de couleur et de retournement sont désactivées pour préserver
l'ordre des coupes et les classes anatomiques latérales.

L'inventaire Juliet `audit-155578` recense les 1 939 sujets et retrouve les
fichiers CT et les quatre fichiers de masques attendus pour chacun. Le
manifeste compte 1 653 sujets d'entraînement, 177 de validation et 109 de
test. La présence d'un fichier de masque ne garantit pas un organe annoté.

Les notes exploratoires du projet ont guidé le choix de trois coupes axiales
adjacentes, de convolutions 3D et de perturbations avant normalisation.
Les modèles pilotes utilisent une boîte par organe et des volumes
rééchantillonnés entiers. MedYOLO constitue une référence distincte pour
la suite, avec son propre détecteur 3D à passage unique. [Article MedYOLO](https://pmc.ncbi.nlm.nih.gov/articles/PMC11612059/).
