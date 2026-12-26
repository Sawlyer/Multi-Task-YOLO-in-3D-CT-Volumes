# Reproduire le filtre YOLO

Environnement de référence Windows, RTX 5080, PyTorch 2.9.1 CUDA 12.8 et Ultralytics 8.3.228. Les commandes Python sont aussi utilisables dans une allocation GPU Juliet avec les dépendances correspondantes. Les jeux de données, journaux et poids sont en dehors du dépôt. Les trois checkpoints AMOS22 ont été fournis par l'équipe précédente. Leur archive est disponible auprès de l'encadrant et reste privée.

```bash
p=../prjiav-local
o=$p/fast-filter-v1
d=$p/external/datasets/dense-matched
w=$p/external/previous-weights
hu=$p/hu-wide-2027/model.pt
mkdir -p "$o"
python -m scripts.fast_filter_study "$p/dense-cohort" "$d" "$w" "$hu" "$o/study-v2"
python -m scripts.native_yolo_cohort "$p/dense-cohort" "$d/partitions.json" "$o/amos-data" --amos-orientation flip --stride 4 --workers 4
python -m scripts.native_yolo_cohort "$p/dense-cohort" "$d/partitions.json" "$o/amos-triplets" --amos-orientation flip --amos-triplets --stride 4 --workers 4
python -m prjiav.yolo_train "$o/amos-data/data.yaml" "$o/transfer-n" --model "$w/bestYOLOV11n.pt" --epochs 8 --imgsz 320 --batch-size 16 --workers 2 --seed 2027 --no-amp
python -m prjiav.yolo_train "$o/amos-data/data.yaml" "$o/scratch-n" --model yolo11n.yaml --epochs 8 --imgsz 320 --batch-size 16 --workers 2 --seed 2027 --no-amp
python -m prjiav.yolo_train "$o/amos-triplets/data.yaml" "$o/transfer-triplets" --model "$w/bestYOLOV11n.pt" --epochs 8 --imgsz 320 --batch-size 16 --workers 2 --seed 2027 --no-amp
python -m scripts.fast_filter_finetune "$p/dense-cohort" "$d" "$o/study-v2" "$o/transfer-n/weights/best.pt" "$o/scratch-n/weights/best.pt" "$o/finetune"
python -m scripts.fast_filter_finetune "$p/dense-cohort" "$d" "$o/study-v2" "$o/transfer-n/weights/best.pt" "$o/scratch-n/weights/best.pt" "$o/finetune-triplets" --triplets "$o/transfer-triplets/weights/best.pt" --only triplets
python -m scripts.shared_filter_heads "$p/dense-cohort" "$d" "$o/study-v2" "$w/bestYOLOV11n.pt" "$hu" "$o/shared-heads"
python -m scripts.joint_yolo_study "$p/dense-cohort" "$d/partitions.json" "$o/transfer-n/weights/best.pt" "$o/joint-end-to-end"
python -m scripts.joint_yolo_study "$p/dense-cohort" "$d/partitions.json" "$o/transfer-n/weights/best.pt" "$o/joint-end-to-end-v2" --variant 2 --epochs 8 --hu-init "$hu"
python -m scripts.local_hu_filter "$p/dense-cohort" "$d/partitions.json" "$hu" "$o/local-hu"
python -m scripts.local_hu_offgrid "$p/dense-cohort" "$d/partitions.json" "$hu" "$o/local-hu/model.pt" "$o/local-hu-offgrid.json"
python -m scripts.local_hu_overlap "$p/dense-cohort" "$d/partitions.json" "$o/local-hu/model.pt" "$o/local-hu-overlap"
```

Le mode de transfert direct rapide prend 24 coupes en 320 pixels. Le JSON public du protocole officiel contient sa configuration et les empreintes des modèles d'origine. Les nouvelles variantes entraînées sont exploratoires. Les seuils restent réglés sur les 25 CT de validation. Le test officiel n'est pas réutilisé pour choisir un seuil ou une variante.

## Utiliser le filtre

```bash
# Couverture géométrique et classificateur HU global
python -m prjiav.fast_filter "$SCAN" "$w/bestYOLOV11n.pt" "$hu" "$o/shared-heads/config.json" --device 0
# Avec le contrôle HU spatial par fenêtres chevauchantes
python -m prjiav.fast_filter "$SCAN" "$w/bestYOLOV11n.pt" "$o/local-hu-overlap/model.pt" "$o/shared-heads/config.json" --device 0 --local-hu
# Comparateur aux deux têtes entraînées sur le backbone gelé
python -m prjiav.fast_filter "$SCAN" "$w/bestYOLOV11n.pt" "$hu" "$o/shared-heads/config.json" --device 0 --shared-heads "$o/shared-heads/heads.pt"
# Comparateur multitâche avec gradients dans le neck et le détecteur
python -m prjiav.joint_yolo "$SCAN" "$o/transfer-n/weights/best.pt" "$o/joint-end-to-end/joint.pt" --device cuda
# Variante améliorée avec pondération et transfert HU
python -m prjiav.joint_yolo "$SCAN" "$o/transfer-n/weights/best.pt" "$o/joint-end-to-end-v2/joint.pt" --device cuda
```

`SCAN` accepte un NIfTI ou un dossier de coupes classiques DICOM. La sortie JSON rapporte les boîtes en millimètres RAS, des indices de couverture et les scores HU. Une absence de localisation est remontée comme indéterminée par la règle opérationnelle. Les simulations seules servent de vérité pour couverture et défauts HU.

## Mesures

```bash
python -m scripts.fast_filter_cost "$p/dense-cohort" "$d/partitions.json" "$w/bestYOLOV11n.pt" "$o/shared-heads/config.json" "$hu" "$p/external/dense-matched-run/model.pt" "$p/reunion/linear-128-dense/model.pt" "$o/cost.json" --shared-heads "$o/shared-heads/heads.pt" --quality-config "$o/study-v2/pipeline-config.json"
python -m scripts.fast_hu_cost "$p/dense-cohort" "$d/partitions.json" "$hu" "$o/local-hu/model.pt" "$o/local-hu-overlap/model.pt" "$o/hu-cost.json"
python -m scripts.fast_filter_paired_cost "$p/dense-cohort" "$d/partitions.json" "$p" "$o/paired-cost.json"
python -m scripts.fast_filter_figures ..
python -m unittest discover -s tests -v
```

Exécuter le profilage sur le GPU seul. Les commandes de test officiel sont séparées et contrôlées par les empreintes du protocole.

```bash
python -m scripts.official_fast_filter ../Totalsegmentator_dataset_v300.zip "$p/test-officiel-v1/split-audit.json" docs/protocols/official_localization_v1.json docs/protocols/official_fast_filter_v1.json "$p" "$o/official"
```
