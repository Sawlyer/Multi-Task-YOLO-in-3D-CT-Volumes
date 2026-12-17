# Reproduire les essais locaux

Lancer depuis le dépôt, avec les chemins relatifs ci-dessous. Les scripts marchent avec Python sur le cluster si on dispose des mêmes jeux de données préparés, des environnements amont et d’une allocation GPU. Aucun entraînement sur Juliet n’a servi à cette série.

- Données TotalSegmentator v3.0.0, Zenodo 10.5281/zenodo.22688904, archive MD5 `0728beea76475e92cdb3160e228265d1`.
- Répartition figée dans `../prjiav-local/external/datasets/dense-matched/partitions.json`, SHA256 `7a9b62037f6f69d84c3344b2f450040c11d24107c55243aa79dbb65400f3cf03`. La partition `test` des exports locaux des pilotes et du modèle par coupe correspond aux 60 sujets réservés, prélevés dans la validation initiale. Elle ne contient pas le test officiel.
- Windows, RTX 5080, pilote 621.47, Ryzen 9 9950X. Environnement local Python 3.12, PyTorch 2.9.1+cu128, SciPy 1.18.1 et Ultralytics 8.3.228. RadYOLO et nnU-Net utilisent l’environnement externe décrit dans `BENCHMARK_EXTERNE.md`. Les profils JSON indiquent la version observée et le checkpoint utilisé.
- Graine 2027 pour les entraînements et les évaluations PRJIAV de cette série. 20 époques partout. Batch 6 pour DenseModel et les quatre modèles directs. Batch 32 pour YOLO11n par coupe, fenêtres identiques et aucun poids préentraîné. Les réglages externes et versions restent documentés dans `BENCHMARK_EXTERNE.md`.

```bash
p=../prjiav-local
o=$p/reunion
d=$p/external/datasets/dense-matched
mkdir -p "$o"
python -m scripts.reunion_matched "$d" "$o/data"
python -m scripts.reunion_matched "$d" "$o/data-2d" --single-slice
for model in 2.5d 3d yolo-2.5d yolo-3d; do
  python -m prjiav.train "$o/data/fixed" "$o/$model" --mode "$model" --epochs 20 --batch-size 6 --seed 2027 --detection-only --evaluate-test
done
for variant in yolo-slice yolo-2d; do
  dir=data
  if [ "$variant" = yolo-2d ]; then dir=data-2d; fi
  python -m prjiav.yolo_train "$o/$dir/slices/data.yaml" "$o/$variant" --epochs 20 --imgsz 96 --batch-size 32 --workers 2 --seed 2027 --no-amp
  python -m prjiav.yolo_volume "$o/$dir/slices" "$o/$variant/weights/best.pt" "$o/$variant-volumes.json" --imgsz 96 --batch-size 16 --evaluate-test
done
python -m scripts.reunion_geometry "$p/dense-cohort" "$d" "$p/external/dense-matched-run/model.pt" "$p/hu-wide-2027/model.pt" "$o/geometry"
for pair in lanczos:96 linear:128 lanczos:128; do
  filter=${pair%:*}; size=${pair#*:}; name=$filter-$size
  if [ "$size" = 96 ]; then name=lanczos; fi
  python -m prjiav.dense_prepare "$p/dense-cohort" "$p/dense-cohort/manifest.json" "$o/$name-data" --shape "$size" "$size" "$size" --resampling "$filter" --workers 4 --fixed-partitions "$d/partitions.json"
  python -m prjiav.dense_train "$o/$name-data" "$o/$name-dense" --epochs 20 --batch-size 6 --evaluate-every 5 --seed 2027
  python -m prjiav.dense_eval "$o/$name-dense/model.pt" "$o/$name-data" "$o/$name-holdout" --partition holdout --batch-size 6 --seed 2027
done
python -m scripts.reunion_profile dense "$p/external/dense-matched-run/model.pt" "$o/profile-dense.json"
python -m scripts.reunion_profile slice "$o/yolo-slice/weights/best.pt" "$o/profile-slice.json"
python -m scripts.reunion_profile slice-2d "$o/yolo-2d/weights/best.pt" "$o/profile-slice-2d.json"
python -m scripts.reunion_crop ..
python -m scripts.reunion_paired ..
python -m scripts.reunion_slice_oracle "$o/data/slices" "$o/slice-oracle.json"
python -m scripts.reunion_figures ..
python -m unittest discover -s tests -v
```

Le profileur accepte les modes locaux et les familles `rad`, `med`, `nn`. Pour MedYOLO, ajouter le clone amont au PYTHONPATH et ne charger que le checkpoint local connu avec `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`. Pour nnU-Net, utiliser le dossier de résultats du trainer, avec les mêmes variables `nnUNet_*` que dans le benchmark externe. Exécuter le profilage sur le GPU seul quand on veut comparer les temps.

Les logs, données préparées, profils d’origine et résultats détaillés sont dans `../prjiav-local/reunion`. Les fichiers `*-held` des nouveaux essais denses correspondent au réglage par défaut de `dense_eval`. Les dossiers `*-holdout` sont les mesures finales des 60 cas réservés. Le code se trouve dans le dépôt local sur `prjiav/pipeline` avec modifications non commitées. Le fichier `snapshot.sha256` dans le dossier des logs identifie les sources du suivi.
