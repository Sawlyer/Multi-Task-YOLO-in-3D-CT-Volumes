# Références externes RadYOLO MedYOLO et nnU-Net

## Protocole commun

Exporter la préparation dense 96³ avec `python -m prjiav.external_benchmark export PREPARED OUTPUT --workers 8`. Le pilote conserve 256 sujets d'entraînement et 25 de réglage avec quatre masques renseignés et encore visibles dans la grille rééchantillonnée. Ce choix évite que les logiciels interprètent un organe indéterminé comme un fond connu à l'entraînement. Les 60 scanners réservés du rapport précédent restent les cas d'évaluation. Les 109 scanners du test officiel restent exclus. L'espacement unitaire exporté représente la grille normalisée, et ne décrit pas l'espacement physique natif du patient.

Le format RadYOLO contient des boîtes XYZ centre et taille. Celui de MedYOLO utilise l'ordre ZXY. Le masque catégoriel nnU-Net privilégie le dernier organe sur les rares voxels superposés, 287 assignations à l'entraînement et 8 en réglage. Le score commun retient une boîte par organe et par volume. Pour nnU-Net, elle entoure la plus grande composante de la classe et le score est la moyenne des probabilités dans cette composante. L'AP 3D est recalculée par PRJIAV aux trois mêmes seuils IoU et ignore les cibles indéterminées.

## Code d’origine et environnement

- [RadYOLO 1.0.0, snapshot 5fb261c][rad] et [nnU-Net v2.9.0, snapshot 3a1662f][nn] · Python 3.12.13, PyTorch 2.12.1+cu130 et torchvision 0.27.1+cu130, RTX 5080, pilote 621.47. Vérifier la détection CUDA avant de lancer les commandes. Les roues CUDA se trouvent sur l'index PyTorch `https://download.pytorch.org/whl/cu130`.
- [MedYOLO, snapshot d69a6ac][med] · Python 3.12.10, PyTorch 2.9.1+cu128. Le lanceur officiel a été utilisé avec adaptations locales. Autoriser les images de largeur et hauteur de 96 voxels au lieu de 100 dans `utils3D/datasets.py`. Remplacer `np.trapz` par `np.trapezoid` pour NumPy récent. Dans `utils3D/general.py`, arrêter la boucle NMS une fois les `max_det` premières boîtes retenues, ce qui donne le même préfixe que tronquer la sortie complète. L'équivalence du préfixe a été vérifiée sur des boîtes synthétiques. Conserver les modifications comme patch local du dépôt externe.

Les clones, environnements, données et poids restent hors de ce dépôt. RadYOLO et MedYOLO sont sous AGPL-3.0. nnU-Net est sous Apache-2.0. Les scripts PRJIAV se limitent à l'export, au réglage court nnU-Net et à la mesure.

## Commandes de départ

**RadYOLO.** Créer un YAML en prenant le schéma amont. Utiliser `data: OUTPUT/rad`, `fold: 0`, `model_scale: n`, `segmentation_output: false`, `epochs: 20`, `batch_size: 6`, `nominal_batch_size: 6`, une taille de patch XYZ 96³, `training_mode: wholeimage`, `normalization: {type: zscore}`, `apply_preprocessing: true`, `preprocessing_device: gpu`, `workers: 2`, `prob_mirroring: 0`, `seed: 2027`, `warmup_epochs: 2`, `max_det: 50`, `nms_iou_threshold_candidates: [0.1]`, `plots: false`, `resume: false` et `use_cudnn_benchmark: false`. Exécuter `python -m radyolo train rad-config.yaml` puis `python -m radyolo predict WEIGHTS_BEST OUTPUT/holdout PRED --device 0 --conf 0.001 --nms-iou 0.1 --no-save-masks --num-load-workers 1 --num-write-workers 1`.

**MedYOLO.** Partir de `models3D/yolo3Dn.yaml`, taille 96, 20 époques, batch 6, 2 workers, normalisation CT, Adam, validation à la fin via `--noval`. Depuis son clone, lancer `python train.py --data OUTPUT/med/data.yaml --cfg models3D/yolo3Dn.yaml --imgsz 96 --batch-size 6 --epochs 20 --workers 2 --device 0 --adam --project RUN --name prjiav-20 --noval`. Puis `python detect.py --source OUTPUT/holdout --weights WEIGHTS --imgsz 96 --conf-thres 0.001 --max-det 50 --device 0 --save-txt --save-conf --project PRED --name holdout`. Utiliser le répertoire `PRED/holdout/labels` pour le score commun. Certains chargements MedYOLO exigent le mode de lecture historique de PyTorch. Limiter cette option aux checkpoints produits par son propre entraînement.

**nnU-Net.** Pointer les variables `nnUNet_raw`, `nnUNet_preprocessed` et `nnUNet_results` vers les sous-dossiers de `OUTPUT/nnunet`. Pointer `nnUNet_extTrainer` vers le dossier `scripts` de PRJIAV. Utiliser `nnUNet_compile=false` sur Windows, puis `nnUNetv2_plan_and_preprocess -d 701 -c 3d_fullres -np 6 -npfp 6 -gpu_memory_target 8 --verify_dataset_integrity`. Entraîner avec `nnUNetv2_train 701 3d_fullres 0 -tr nnUNetTrainerPRJIAV -device cuda`. Le trainer ajoute un budget court de 20 époques de 43 itérations et désactive les miroirs pour préserver la latéralité. Prédire avec `nnUNetv2_predict -d 701 -c 3d_fullres -f 0 -tr nnUNetTrainerPRJIAV -chk checkpoint_best.safetensors -i OUTPUT/nnunet/raw/Dataset701_PRJIAV/imagesTs -o PRED --save_probabilities --disable_tta -npp 2 -nps 2 -device cuda`.

**Comparateur PRJIAV.** Utiliser `python -m prjiav.dense_train OUTPUT/dense-matched RUN --epochs 20 --batch-size 6 --evaluate-every 5 --seed 2027`. Calculer le score de ce modèle avec `dense_eval`. Pour les sources externes, utiliser `python -m prjiav.external_benchmark evaluate PREPARED rad|med|nnunet PRED METRICS` et vérifier que l'inférence a traité les 60 volumes.

[rad]: https://github.com/FraunhoferMEVIS/RadYOLO/tree/5fb261c99c4ceeaed4b8d9de7e82da4fc2486fbb
[med]: https://github.com/JDSobek/MedYOLO/tree/d69a6ac621400040f3f0ecf55a76672090fa40e8
[nn]: https://github.com/MIC-DKFZ/nnUNet/tree/3a1662f86bc873a0ade7d4dc2c28778ad71b89bf
