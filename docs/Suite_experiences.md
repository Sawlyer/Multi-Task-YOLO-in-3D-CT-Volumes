# Suite après la réunion

## Troncature et abstention

Le checkpoint dense entraîné en 96³ reste figé. On charge chaque CT natif puis on enlève 25 %, 40 % ou 55 % des coupes, une fois par le bas et une fois par le haut. On rééchantillonne le bloc restant à 96³, sans remplissage. Le masque natif sert à mesurer la fraction réellement conservée dans la simulation. Les masques source vides sont ignorés. À l’inférence, le filtre utilise seulement les sorties du modèle.

On compare quatre règles. La première garde toute composante détectée. La seconde impose un score de 0,80, repris comme point de comparaison. La troisième ajuste le seuil de score sur 25 CT de réglage pour conserver au moins 95 % des organes encore visibles dans ce groupe. La quatrième ajuste un modèle logistique sur ces mêmes CT et au même rappel cible, avec score, volume de boîte, marge axiale, maximum et moyenne de la carte, et identité de l’organe. Les retraits à 55 % sont réservés au test de sensibilité.

Sur les 60 CT réservés, pour le retrait de 25 %, on passe de 13 à 9 boîtes sur 21 organes retirés avec le score réglé à 0,721, et à 8 avec le filtre logistique. Sur les 72 organes partiellement visibles, on garde 71 boîtes avec le modèle brut et 69 avec chacun des deux filtres réglés. Au retrait de 40 %, le score réglé garde 32 fausses boîtes sur 77 et 93 boîtes sur 102 organes partiels. Le filtre logistique garde 21 fausses boîtes et 83 organes partiels. Un seuil plus strict déplace donc le compromis. Les mesures portent sur la suppression des boîtes et les annotations simulées. Elles ne mesurent pas la qualité géométrique des boîtes conservées ni un diagnostic clinique de visibilité.

La CLI propose `--min-component-score` pour activer le filtre simple. Une boîte rejetée n’est plus renvoyée et le score reste disponible, avec le statut `indeterminate_low_score`. Ce statut ne conclut pas à l’absence de l’organe. Le seuil 0,721 est associé à ce checkpoint et à ce protocole. La règle logistique reste expérimentale et ne modifie pas la CLI.

## Résolution et échelle YOLO11

On repart des coupes natives, sans passer par les images préparées à 96³. Les trois canaux prennent le plan central et les deux plans voisins de la grille axiale de référence. Les variantes utilisent les mêmes triplets, les mêmes annotations, le même découpage 256/25/60 et la même fenêtre. Chaque scanner fournit 12 triplets. Le nombre de pixels en entrée est la seule différence prévue dans la comparaison Nano 96 contre Nano 320 menée à budget égal. Medium et XLarge à 320 sont des essais de capacité avec le même budget court de trois époques. Les poids sont initialisés sans préentraînement.

Les boîtes par coupe sont assemblées en boîte 3D avec l’algorithme existant. Une prédiction très faible peut allonger artificiellement la suite de coupes retenue. On explore donc dix seuils entre 0,001 et 0,70 sur les 25 CT de réglage, on retient celui qui maximise la mAP à IoU 0,50, puis on l’applique une fois aux 60 CT réservés. La NMS des détecteurs utilise son seuil de départ habituel, et le seuil ajusté filtre ensuite les boîtes avant assemblage.

Le CSV `yolo_resolution.csv` indique l’AP après réglage et, pour les essais courts, l’AP avec le seuil 0,001. Les temps d’inférence incluent la lecture PNG, la prédiction, la NMS et l’assemblage. Le pic mémoire d’inférence est le maximum des allocations PyTorch par volume sur la RTX 5080. Pour l’entraînement, le CSV reprend le maximum de la mémoire réservée rapportée dans le journal YOLO, dans l’unité `G` utilisée par Ultralytics.

Après trois époques et réglage des seuils, la mAP à IoU 0,50 sur les 60 CT est de 0,350 pour Nano 96, 0,434 pour Nano 320, 0,286 pour Medium 320 et 0,465 pour XLarge 320. Les pics alloués à l’inférence sont respectivement de 49, 118, 350 et 662 MiB. Ce premier essai mesure les modèles à budget court et avec une seule graine. Il ne suffit pas à classer les tailles de modèles après convergence.

On a ensuite réentraîné Nano aux deux résolutions pendant 12 époques. À IoU 0,50, la mAP passe de 0,448 à 0,544 en augmentant la résolution. L’intervalle bootstrap apparié par scanner à 95 % du gain va de −0,007 à +0,190. À IoU 0,75, on passe de 0,069 à 0,114. Le score à IoU 0,50 progresse pour la rate et les deux reins. Pour le foie, il passe de 0,699 à 0,629. Le pipeline d’inférence complet passe d’environ 32 à 73 ms par volume et le pic alloué passe de 49 à 118 MiB. Les résultats restent à répéter avec d’autres graines et sur une cohorte indépendante.

Les trois cas de la figure `yolo_exemples_resolution.png` sont sélectionnés aux alentours des 10e, 50e et 90e percentiles de l’écart d’IoU entre les deux résolutions. Les boîtes sont projetées dans le plan coronal XZ pour rendre les erreurs d’étendue axiale visibles.

## Reproduction

Depuis le dépôt, avec l’environnement local PRJIAV. PyTorch 2.9.1+cu128, Ultralytics 8.3.228 et RTX 5080. Sources TotalSegmentator v3.0.0, répartitions figées dans `external/datasets/dense-matched/partitions.json`. Graine 2027 pour les entraînements et le bootstrap. Les 109 scanners du test officiel sont exclus.

```bash
p=../prjiav-local
o=$p/suivi
d=$p/external/datasets/dense-matched/partitions.json
ckpt=$p/external/dense-matched-run/model.pt
python -m scripts.native_crop_gate "$p/dense-cohort" "$d" "$ckpt" "$o/crop-gate.json"
python -m prjiav.infer "$ckpt" CT.nii.gz --device cuda --min-component-score 0.720701635
python -m scripts.native_yolo_cohort "$p/dense-cohort" "$d" "$o/native-triplets"

# model = n, m ou x. size = 96 ou 320. epochs = 3 ou 12
python -m prjiav.yolo_train "$o/native-triplets/data.yaml" "$o/$run" --model "yolo11$model.yaml" --imgsz "$size" --epochs "$epochs" --batch-size 12 --workers 2 --seed 2027 --no-amp
python -m prjiav.yolo_volume "$o/native-triplets" "$o/$run/weights/best.pt" "$o/$run-val.json" --imgsz "$size" --batch-size 12 --reconstruction-confidence 0.001 0.01 0.05 0.10 0.20 0.30 0.40 0.50 0.60 0.70
# best = seuil maximisant l’AP50 dans le JSON du groupe de réglage
python -m prjiav.yolo_volume "$o/native-triplets" "$o/$run/weights/best.pt" "$o/$run-tuned.json" --imgsz "$size" --batch-size 12 --reconstruction-confidence "$best" --evaluate-test
python -m scripts.followup_intervals "$o"
python -m scripts.followup_figures ..
python -m scripts.followup_examples ..
python -m unittest discover -s tests -v
```

Le code est dans la copie locale du dépôt, sur `prjiav/pipeline`. Les sorties, configurations d’entraînement, logs et poids sont dans `prjiav-local/suivi`, hors dépôt.
