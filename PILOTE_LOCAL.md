# Pilote local et reprise sur Juliet

## Windows et RTX 5080

Depuis la racine du dépôt, utiliser PowerShell et une instance Python 3.12. Les données, poids, journaux et environnements restent dans le dossier voisin. Le pilote local utilisait Python 3.12.10, PyTorch 2.9.1 et torchvision 0.24.1 en CUDA 12.8. NVIDIA documente la prise en charge de Blackwell, capacité 12.0, à partir de CUDA 12.8. Le pilote observé 621.47 satisfait le minimum Windows de cette version. Le runtime CUDA fourni avec les roues et le pilote NVIDIA suffisent à ces commandes. [Roues PyTorch](https://pytorch.org/get-started/previous-versions/) · [Matrice NVIDIA](https://docs.nvidia.com/datacenter/tesla/drivers/latest/cuda-toolkit-driver-and-architecture-matrix.html) · [Notes CUDA 12.8](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html)

```powershell
$Run = '../prjiav-local'
New-Item -ItemType Directory -Force $Run | Out-Null
py -3.12 -m venv "$Run/venv"
$Py = "$Run/venv/Scripts/python.exe"
& $Py -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
& $Py -m pip install -r requirements-pilot.txt
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free,compute_cap --format=csv
& $Py -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(), torch.cuda.get_device_capability(), torch.cuda.get_arch_list())"
& $Py -m unittest discover -s tests -v
```

Le format de lot est FP32 à l'entraînement. Les volumes préparés sont stockés en FP16. Enregistrer `pip freeze`, la sortie de `nvidia-smi`, la graine et le hash du commit. Pour un arbre de travail modifié, enregistrer également le SHA-256 des fichiers suivis et non ignorés qui entrent dans le snapshot.

## Cohorte et entraînement

`stage_zip` établit les partitions à partir de l'inventaire complet du ZIP avant de sélectionner les sujets. Il conserve le test officiel, cherche les fichiers CT de taille et CRC ZIP identiques, écarte les candidats et vérifie le SHA-256 du flux NIfTI décompressé dans le pilote. Ces vérifications laissent passer des acquisitions dupliquées après modification de l'en-tête ou des voxels, ainsi que des acquisitions distinctes d'un même patient. Les métadonnées publiques ne fournissent pas d'identifiant patient. Aucune variante d'un sujet ne change de partition. Le dépôt Zenodo v3 indique aussi un sous-ensemble public de 102 sujets. Les commandes ci-dessous utilisent l'archive v3 complète comme source et en extraient 12 cas. [TotalSegmentator v3.0.0](https://zenodo.org/records/22688904) · [Article du jeu de données](https://pmc.ncbi.nlm.nih.gov/articles/PMC10546353/)

```powershell
Get-FileHash -Algorithm MD5 ../Totalsegmentator_dataset_v300.zip
& $Py -m prjiav.stage_zip ../Totalsegmentator_dataset_v300.zip "$Run/pilot-cohort" --train 8 --val 4 --seed 2026
$Data = "$Run/pilot-cohort"
& $Py -m prjiav.audit "$Data/s0305" "$Data/s1475" "$Data/s1882" --output "$Run/audit"
& $Py -m prjiav.prepare $Data "$Data/manifest.json" "$Run/prepared" --shape 64 64 48 --skip-test

foreach ($Mode in '2.5d','3d') {
    & $Py -m prjiav.train "$Run/prepared" "$Run/pilot-$Mode-multi" --mode $Mode --epochs 15 --batch-size 2 --seed 2026 --device cuda --warmup 3 --timing-repetitions 3
    & $Py -m prjiav.train "$Run/prepared" "$Run/pilot-$Mode-det" --mode $Mode --epochs 15 --batch-size 2 --seed 2026 --device cuda --warmup 3 --timing-repetitions 3 --detection-only
    & $Py -m prjiav.infer "$Run/pilot-$Mode-multi/model.pt" "$Data/s1882/ct.nii.gz" --device cuda --shape 64 64 48
    & $Py -m prjiav.benchmark "$Run/pilot-$Mode-multi/model.pt" "$Run/prepared/val" "$Run/pilot-$Mode-multi/benchmark-source.json" --device cuda --warmup 10 --repetitions 30
}
```

MD5 publié attendu `0728beea76475e92cdb3160e228265d1`. Utiliser un nouveau dossier de sortie pour une répétition. `prjiav.infer` accepte aussi un dossier contenant les coupes d'une série DICOM CT classique.

## Témoin par coupe et extension multitâche YOLO11n

```powershell
& $Py -m pip install -r requirements-yolo.txt
$env:YOLO_CONFIG_DIR = Join-Path (Resolve-Path $Run) 'ultralytics-settings'
New-Item -ItemType Directory -Force $env:YOLO_CONFIG_DIR | Out-Null
$env:YOLO_AUTOINSTALL = 'false'
& $Py -m prjiav.yolo_export $Data "$Data/manifest.json" "$Run/yolo-export" --stride 4 --skip-test
& $Py -m prjiav.yolo_train "$Run/yolo-export/data.yaml" "$Run/yolo-slice" --epochs 5 --imgsz 160 --device 0 --batch-size 8 --workers 0 --seed 2026 --no-amp
& $Py -m prjiav.yolo_volume "$Run/yolo-export" "$Run/yolo-slice/weights/last.pt" "$Run/yolo-volume.json" --imgsz 160 --device 0 --batch-size 8
```

Le témoin entraîne le détecteur Ultralytics depuis `yolo11n.yaml`. Chaque image encode trois coupes axiales consécutives, avec une fenêtre fixe [−200, 300]. Une coupe centrale sur quatre est exportée. La reconstruction prend le meilleur score par coupe et organe, sépare les suites de coupes par le pas d'échantillonnage et retient la suite dont la somme des scores est maximale. La boîte englobe l'union XY de la suite. Les bornes Z tombent à mi-distance entre les centres échantillonnés voisins, avec extension jusqu'au bord si la suite inclut la première ou la dernière coupe échantillonnée. Le score de la boîte est le maximum des scores de la suite. Une absence de prédiction réduit le rappel si l'organe était annoté. Le seuil de confiance avant agrégation vaut 0,001. Les boîtes cibles restent issues des masques complets en voxels canoniques normalisés.

Pour l'extension multitâche, répéter les commandes de `train`, `infer` et `benchmark` avec les modes `yolo-2.5d` et `yolo-3d`. Les deux utilisent les blocs YOLO11n jusqu'au SPPF inclus et les têtes volumiques du pilote. Le mode 2,5D encode les triplets par convolutions 2D et agrège les cartes en profondeur. Le mode 3D reconstruit les convolutions, normalisations de lot et max-pooling en 3D, avec poids appris depuis une initialisation aléatoire. Le prototype couvre le backbone séquentiel. Le bloc d'attention C2PSA, le neck multi-échelle et la tête de détection dense restent des étapes distinctes. Les résultats publiés de RadYOLO et de MedYOLO proviennent de leurs propres protocoles. [YOLO11n v8.3.228](https://github.com/ultralytics/ultralytics/blob/v8.3.228/ultralytics/cfg/models/11/yolo11.yaml) · [RadYOLO](https://arxiv.org/abs/2608.00508) · [MedYOLO](https://pmc.ncbi.nlm.nih.gov/articles/PMC11612059/)

TotalSegmentator v3 est publié sous CC BY 4.0. Citer l'article et attribuer les données et les dérivés diffusés. Ultralytics v8.3.228 publie son code sous AGPL-3.0 et propose une licence Enterprise. Avant diffusion du code intégré, des poids ou d'un service, valider avec le projet les obligations applicables et le mode de publication. [Notice Zenodo](https://zenodo.org/records/22688904) · [Licence de la version utilisée](https://github.com/ultralytics/ultralytics/blob/v8.3.228/LICENSE) · [Conditions Ultralytics](https://www.ultralytics.com/license)

## Interpréter les mesures

- L'AP 3D est interpolée sur 101 niveaux de rappel, par organe, à IoU 0,25, 0,50 et 0,75. La mAP moyenne les classes qui ont des positifs. Les masques naturellement vides et les annotations indisponibles sont indéterminés et exclus de l'évaluation correspondante. `metrics.json` détaille l'AP source, crops simulés et variantes HU simulées. Comparer le témoin par coupe à la strate source uniquement.
- Les labels de complétude 0, 1 et 2 représentent couverture estimée, perte partielle simulée et suppression totale simulée d'un masque de départ éligible. Un contact avec le bord rend la couverture indéterminée. Un masque vide sur la source reste indéterminé même si les coupes suggèrent un champ différent. `metrics.json` donne F1 et effectif par classe. Une classe sans cible ni prédiction donne `null`.
- Les labels HU 0 à 4 représentent source publiée, offset, gain, clipping et quantification. La classe source inclut aussi le crop sans perturbation HU. Le pilote utilise une normalisation fixe sur [−1200, 2000], interpolation linéaire et stockage FP16. Ce prétraitement conserve une partie de chaque signal injecté et écrête les valeurs extrêmes. Évaluer les défauts réels dans une cohorte annotée distincte.
- Le benchmark volumique mesure le forward GPU synchronisé, batch 1, après chargement et transfert GPU. Il rapporte médiane, 95e percentile et pic alloué PyTorch. Le témoin par coupe rapporte un temps bout en bout par volume exporté incluant lecture PNG, prédictions par lot, NMS et reconstruction. Consigner ce périmètre et le budget distinct avant comparaison.
- La comparaison détection seule et multitâche isole l'effet des pertes auxiliaires. Les têtes auxiliaires restent instanciées dans les deux cas, donc leurs allocations du forward sont incluses dans les deux mesures.

## Juliet

Sous allocation Slurm, le conteneur PyTorch déjà présent reste le point d'entrée de `scripts/pilot_juliet.sbatch`. Les modes historiques et le format des checkpoints restent utilisables. `stage_zip` fonctionne avec la bibliothèque standard sous Python 3.11 ou 3.12 si une extraction ciblée est préférable à la préparation depuis `ready`. Passer au dépôt et aux résultats des chemins propres à Juliet. Installer la version Ultralytics épinglée dans un environnement isolé accessible au conteneur pour les variantes YOLO. Tester CUDA et le chargement de l'environnement dans une courte allocation avant un entraînement. Le test officiel est réservé à un protocole figé.
