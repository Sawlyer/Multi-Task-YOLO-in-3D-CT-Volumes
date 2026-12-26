# Couverture anatomique : recherche d’un F1 de 95 %

## Résultat principal

Objectif global de 95 % non atteint sur la nouvelle confirmation indépendante. Meilleur candidat observé : best_standard95_fused, F1 macro 0.8927, F1 partiel 0.7900. La référence issue de la campagne à 90 % donne 0.8626 sur ces mêmes 100 CT ; cette différence de cohorte interdit de comparer directement les 90,44 % historiques aux nouveaux scores. Le gain apparié du meilleur candidat est de 3.01 points (IC95 0.19 à 6.47). Meilleur F1 partiel observé : best_standard95_fused, 0.7900.

## Données et contrôle de séparation

TotalSegmentator v3.0.0, archive MD5 `0728beea76475e92cdb3160e228265d1`. On reprend 806 CT de développement train et les 75 sujets de réglage v2, désormais affectés au train pour cette nouvelle campagne. 90 CT supplémentaires (graine 2047), 75 nouveaux CT de réglage (2046) et 100 CT pour confirmation (2045) sont prélevés dans la population officielle train restante. Les partitions ont été fixées avant les entraînements. Les manifestes des confirmations 30, 40, 60 et 100 précédentes, ainsi que le test officiel, sont exclus. Les comparaisons d’identifiants sujets et de SHA256 NIfTI décompressés ne révèlent aucun doublon entre les nouvelles cohortes ou avec les manifestes exclus. Aucun identifiant patient disponible.

Les 971 sujets train disponibles donnent 7707 situations avec au moins un masque annoté source connu ; 224 CT sans masque cible non vide sont écartés. Les 75 CT de réglage donnent 450 situations. Les troncatures sont générées sur les volumes natifs, avec retraits bilatéraux, pourcentages variés et ciblage de fractions. Les cibles sont la fraction de masque conservée et les côtés où des voxels source ont été retirés. Aucun masque ni indice de crop d’origine n’est donné au modèle.

Le protocole primaire est inchangé : original et deux crops simulés, F1 macro sur tous les masques sources non vides. Les quatre corruptions simulées servent au F1 HU, les originaux aux AP3D. Trois crops stress distincts, le sous-groupe de masques sources intérieurs aux faces axiales, la sévérité des pertes partielles et les seuils de confiance sont des analyses secondaires. Le score primaire n’est pas filtré par difficulté ou confiance.

## Segmentation légère et profils aux faces

On ajoute au YOLO40 distillé un décodeur de masques supervisé à la résolution de la carte P3 (40 × 40). Les trois cartes du neck P3/P4/P5 (64/128/256 canaux) sont projetées de façon fixe en 32/24/16 canaux, puis fusionnées dans une petite tête à convolutions. Le détecteur et la tête HU restent gelés. Les cibles sont des masques source redimensionnés par interpolation à aire, et la perte combine Dice et BCE pondérée. Inspiration : [Mask R-CNN](https://openaccess.thecvf.com/content_ICCV_2017/papers/He_Mask_R-CNN_ICCV_2017_paper.pdf), ajout de branche masques parallèle ; notre tête partage les caractéristiques YOLO et n’utilise pas d’instances Faster R-CNN.

35220 coupes annotées d’entraînement, 2407 de réglage. Les 14 positions utilisées pour le profil incluent les deux faces natives et 12 positions parmi les 40 coupes, avec interpolation des caractéristiques intermédiaires. Ce choix réduit le coût du décodeur. La segmentation ne remplace jamais les boîtes de détection.

| Largeur | Paramètres | Dice | F1 présence moyen | Époque |
|---:|---:|---:|---:|---:|
| 24 | 16756 | 0,747 | 0,904 | 18 |
| 32 | 22548 | 0,755 | 0,906 | 18 |

Première série de profils : 6212 cas train utilisent une interpolation des prédictions de masques de coupes natives précalculées, afin de réduire le temps de préparation. Les cas de réglage et de confirmation utilisent les positions exactes. Le raffinement ultérieur remplace 6212 profils par leurs prédictions exactes aux positions requises. La segmentation apprend l’occupation et la taille des sections ; elle ne sait pas directement si un morceau anatomique est absent hors champ.

## Têtes anatomiques et distillation

Les caractéristiques de masque comprennent surface, probabilité, centre, dispersion et périmètre, auxquelles on ajoute les ratios par rapport à la surface maximale et une estimation du volume physique visible. Une tête axiale résiduelle apprend les trois classes, la fraction conservée, le volume/longueur du masque source, la présence par coupe et un contexte global de crop. Les étudiants compacts distillent le modèle projection_global précédent avec KL à température 2 ([Hinton et al.](https://arxiv.org/abs/1503.02531)). Les bras teacher utilisent ses logits comme point de départ. Le modèle teacher n’est pas réentraîné, et les confirmations précédentes ne sont pas chargées.

| Méthode | F1 standard réglage | F1 partiel | F1 stress | Paramètres ajoutés |
|---|---:|---:|---:|---:|
| compact40 | 0,856 | 0,751 | 0,839 | 25672 |
| compact42 | 0,866 | 0,763 | 0,816 | 40204 |
| seg42_direct | 0,843 | 0,729 | 0,852 | 40204 |
| teacher42 | 0,837 | 0,714 | 0,810 | 40204 |
| teacher42_wide | 0,839 | 0,718 | 0,808 | 59308 |

La supervision par côté estime si une partie du masque source manque avant la face inférieure ou après la face supérieure, et si l’organe est encore visible. Une distribution hiérarchique combine présence, probabilité de manque sur au moins une face, et logits directs. Les trois classes restent identiques.

| Tête par côté | F1 standard réglage | F1 partiel | F1 stress |
|---|---:|---:|---:|
| side_compact | 0,868 | 0,764 | 0,820 |
| side_teacher | 0,859 | 0,749 | 0,829 |
| side_exact | 0,853 | 0,740 | 0,805 |
| refine_compact (profils exacts) | 0,868 | 0,767 | 0,844 |
| refine_teacher (profils exacts) | 0,859 | 0,749 | 0,829 |


## Autres approches examinées

On compare quatre arbres de gradient boosting histogramme sur les statistiques de segmentation, les indices YOLO, le volume apparent et, selon la variante, les logits teacher.

| Arbres | F1 standard réglage | F1 partiel | F1 stress | Nœuds |
|---|---:|---:|---:|---:|
| compact | 0,829 | 0,703 | 0,817 | 13050 |
| compact_deep | 0,822 | 0,683 | 0,824 | 26868 |
| teacher | 0,822 | 0,689 | 0,815 | 13050 |
| teacher_deep | 0,820 | 0,687 | 0,824 | 26826 |

Une branche volumique compacte à grille 64³ est également testée. Elle utilise un encodeur-décodeur 3D à convolutions séparables et une supervision de masque 32³, fraction et côtés. Rééchantillonnage à aire dans le plan et en profondeur pour la réduction, interpolation linéaire en agrandissement. Elle est distincte du détecteur YOLO et agit exclusivement sur la couverture. Inspiration [V-Net](https://arxiv.org/abs/1606.04797) et [3D U-Net](https://arxiv.org/abs/1606.06650) pour la supervision volumique.

| Cube | F1 standard réglage | F1 partiel | F1 stress | Paramètres |
|---|---:|---:|---:|---:|
| cube_compact | 0,834 | 0,710 | 0,796 | 154026 |
| cube_teacher | 0,851 | 0,737 | 0,807 | 154026 |

Le DenseModel 96³ préentraîné (600 812 paramètres) est réévalué en tant que secours de couverture sur les 75 CT de réglage. On teste un mélange conditionnel selon la confiance et le contact au bord. Les anciennes performances de 95 % du dense concernaient des crops ciblés sur des masques intérieurs dans un autre protocole ; elles ne sont pas transférables au score primaire actuel. Les fusions qui ne progressent pas en validation groupée sont rejetées.

| Cascade dense | F1 standard réglé | F1 partiel | F1 standard hors pli | Taux deuxième passage | Retenue |
|---|---:|---:|---:|---:|---|
| dense-side_compact | 0,872 | 0,765 | 0,854 | 0,511 | False |
| dense-side_compact-standard | 0,872 | 0,765 | 0,854 | 0,511 | False |
| dense-student-teacher-0.25 | 0,867 | 0,762 | 0,854 | 0,360 | False |
| dense-teacher_gate | 0,852 | 0,737 | 0,847 | 0,287 | False |

Les corrections probabilistes sont réglées sur les 75 CT, via cinq plis groupés par sujet, avec des règles limitées : réduire les diagnostics partiels quand aucun masque crédible ne touche les faces, renforcer le partiel si une section importante touche la face, moduler hors champ selon la présence globale et le contexte original. Les corrections doivent améliorer le score combiné hors pli sans baisser le standard ni le partiel. Les têtes ayant déjà utilisé le réglage pour leur sélection, le hors-pli de calibration reste exploratoire.

| Candidat | Standard brut | Standard hors pli | Standard réglé | Partiel réglé |
|---|---:|---:|---:|---:|
| student-teacher-0.25 | 0,872 | 0,868 | 0,872 | 0,775 |
| refine_compact | 0,868 | 0,849 | 0,868 | 0,767 |
| refine_compact-standard | 0,868 | 0,849 | 0,868 | 0,767 |
| ensemble2 | 0,867 | 0,856 | 0,867 | 0,765 |
| side_compact | 0,868 | 0,875 | 0,879 | 0,778 |
| side_compact-standard | 0,868 | 0,875 | 0,879 | 0,778 |
| student-teacher-0.5 | 0,867 | 0,871 | 0,867 | 0,761 |
| ensemble3 | 0,864 | 0,861 | 0,864 | 0,761 |
| cube_teacher | 0,851 | 0,843 | 0,851 | 0,740 |
| teacher_gate | 0,851 | 0,843 | 0,851 | 0,736 |
| compact40 | 0,856 | 0,850 | 0,856 | 0,751 |
| tree-compact | 0,829 | 0,838 | 0,840 | 0,721 |

## Confirmation indépendante

Les candidats sont figés avant la première lecture des CT de confirmation. L’AP 3D est évaluée sur les originaux aux IoU 0,50 et 0,75, F1 HU sur originaux et corruptions. Le coût inclut préparation native, passages CNN, NMS et reconstruction. Pic GPU PyTorch allouée par modèle isolé. Latence intercalée après décodage avec deux répétitions par CT, ordre aléatoire et premier CT exclu. Des activités GPU externes étaient présentes pendant une partie du développement ; la mesure intercalée réduit les biais d’ordre mais ne constitue pas un benchmark multi-machine.

100 CT, GPU NVIDIA GeForce RTX 5080, PyTorch 2.9.1+cu128. 75 CT contiennent au moins un masque cible non vide ; supports AP foie 75, rein gauche 66, rein droit 61, rate 73.

| Candidat | AP50 | AP75 | F1 HU | F1 standard | F1 partiel | F1 stress | p50 ms | Pic Mio | Paramètres |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| reference_projection90 | 0,806 | 0,601 | 0,986 | 0,863 | 0,730 | 0,887 | 64,261 | 271,308 | 2686422 |
| best_standard95 | 0,806 | 0,601 | 0,986 | 0,891 | 0,786 | 0,889 | 59,112 | 266,220 | 2706272 |
| raw_compact | 0,806 | 0,601 | 0,986 | 0,871 | 0,738 | 0,901 | 59,232 | 266,220 | 2706272 |
| cube_context | 0,806 | 0,601 | 0,986 | 0,860 | 0,718 | 0,892 | 90,705 | 266,712 | 2840448 |
| best_standard95_fused | 0,806 | 0,601 | 0,986 | 0,893 | 0,790 | 0,889 | 54,393 | 236,792 | 2698584 |


| Candidat | Couvert | Partiel | Hors champ | IC95 macro | IC95 partiel |
|---|---:|---:|---:|---|---|
| reference_projection90 | 0,929 | 0,730 | 0,929 | [0,814 ; 0,903] | [0,635 ; 0,812] |
| best_standard95 | 0,945 | 0,786 | 0,942 | [0,851 ; 0,925] | [0,701 ; 0,853] |
| raw_compact | 0,923 | 0,738 | 0,951 | [0,826 ; 0,907] | [0,640 ; 0,816] |
| cube_context | 0,921 | 0,718 | 0,942 | [0,811 ; 0,901] | [0,618 ; 0,803] |
| best_standard95_fused | 0,946 | 0,790 | 0,942 | [0,853 ; 0,926] | [0,707 ; 0,856] |


| Candidat | Δ F1 standard (IC95) | Δ F1 stress (IC95) | Détections exactes | Logits HU exacts | Classes HU exactes |
|---|---|---|---:|---:|---:|
| reference_projection90 | Référence | Référence | 1000/1000 | 1000/1000 | 1000/1000 |
| best_standard95 | 0,028 [-0,001 ; 0,062] | 0,001 [-0,025 ; 0,028] | 1000/1000 | 1000/1000 | 1000/1000 |
| raw_compact | 0,008 [-0,020 ; 0,035] | 0,014 [-0,008 ; 0,040] | 1000/1000 | 1000/1000 | 1000/1000 |
| cube_context | -0,002 [-0,014 ; 0,008] | 0,005 [-0,005 ; 0,016] | 1000/1000 | 1000/1000 | 1000/1000 |
| best_standard95_fused | 0,030 [0,002 ; 0,065] | 0,001 [-0,025 ; 0,028] | 47/1000 | 390/1000 | 1000/1000 |

IC absolus : 2 000 bootstrap par sujet. IC des écarts : 500 bootstrap appariés par sujet. Les CT et variantes restent groupés. Les intervalles ne sont pas corrigés pour les comparaisons multiples. La fusion FP16 peut changer légèrement les coordonnées et logits, même si les AP et classes HU restent comparables.

### Pourquoi le partiel reste difficile

| Candidat | F1 standard, masque source intérieur | F1 standard, masque source au bord | F1 stress intérieur | p95 intercalée ms | Param. fixes supplémentaires | Nœuds arbres |
|---|---:|---:|---:|---:|---:|---:|
| reference_projection90 | 0,909 | 0,706 | 0,932 | 103,754 | 0 | 3764 |
| best_standard95 | 0,926 | 0,747 | 0,925 | 96,511 | 9216 | 0 |
| raw_compact | 0,940 | 0,671 | 0,947 | 102,088 | 9216 | 0 |
| cube_context | 0,914 | 0,690 | 0,945 | 138,622 | 0 | 3764 |
| best_standard95_fused | 0,928 | 0,747 | 0,925 | 102,602 | 9216 | 0 |

Le sous-groupe intérieur n’est qu’un contrôle de méthode. Un masque source peut déjà toucher une face native. La cible « couvert » signifie que le masque source est conservé, même si l’anatomie réelle est naturellement incomplète. Une image naturellement tronquée peut ressembler à un crop synthétique ; les deux situations ne sont pas nécessairement identifiables à partir des voxels visibles. Une valeur élevée sur les masques intérieurs ne résout pas cette limite.

| Fraction source conservée parmi les partiels | Nombre de cas | Référence correcte | Meilleur candidat correct |
|---|---:|---:|---:|
| [0.00, 0.25[ | 50 | 43 | 43 |
| [0.25, 0.75[ | 50 | 41 | 43 |
| [0.75, 0.95[ | 18 | 14 | 14 |
| [0.95, 1.00[ | 17 | 10 | 11 |

### Abstention pour le filtrage automatique (secondaire)

Seuils de confiance fixés avant confirmation. Les organes incertains restent à vérifier ; ces scores ne remplacent pas le F1 principal sur tous les organes connus. Le F1 macro est indéterminé si une des trois classes ne comporte aucun exemple accepté.

| Confiance minimale | Organes acceptés | Fraction acceptée | F1 macro accepté | F1 partiel accepté |
|---:|---:|---:|---:|---:|
| 0,600 | 719 | 0,872 | 0,935 | 0,867 |
| 0,700 | 635 | 0,770 | 0,956 | 0,914 |
| 0,800 | 414 | 0,502 | 0,951 | 0,870 |
| 0,900 | 1 | 0,001 | — | — |


| Candidat | Boîtes hors champ brutes | Après filtre | Boîtes visibles conservées |
|---|---:|---:|---:|
| reference_projection90 | 25/138 | 0 | 662/687 |
| best_standard95 | 25/138 | 0 | 669/687 |
| raw_compact | 25/138 | 1 | 671/687 |
| cube_context | 25/138 | 0 | 666/687 |
| best_standard95_fused | 25/138 | 0 | 669/687 |



## Bilan

Le meilleur candidat standard observé est best_standard95_fused. Le candidat de développement best_standard95 en exécution packed reste la recommandation si l’on exige des sorties de localisation et HU strictement identiques à la référence. Le moteur fused_fast est une alternative de coût, évaluée séparément car son calcul FP16 modifie certaines sorties numériques. La cible de 95 % sur la population entière reste non atteinte. Il faut retenir les performances de la cohorte indépendante, les coûts et les limites de mesure plutôt que les meilleurs scores sélectionnés en développement. La localisation et HU restent préservées lorsque les sorties packed sont exactes. Le gain éventuel du sous-groupe intérieur ou le F1 sélectif ne doit pas être présenté comme un gain global.

Une suite scientifique raisonnable consiste à superviser des repères anatomiques indépendants (niveaux vertébraux) et surtout à distinguer, avec une annotation clinique, les scans naturellement incomplets des crops artificiels. Les masques disponibles ne permettent pas cette distinction de manière certaine. Toute nouvelle optimisation à partir de ces observations nécessite une nouvelle cohorte réservée. Le test officiel n’a pas été utilisé.

## Reproduction

```bash
p=../prjiav-local
r=$p/coverage-v3
old=$p/coverage-v2
b=$p/fast-filter-v1/transfer-n/weights/best.pt
j=$p/coverage-research/head-train/distill.pt
python -m pip install -r requirements-coverage-v2.txt
exclude=()
for group in dense-cohort pilot-cohort hu-extra-holdout fast-filter-v1/joint-confirmation joint-research/confirmation coverage-research/confirmation coverage-v2/development coverage-v2/confirmation; do
  exclude+=(--exclude-manifest "$p/$group/manifest.json")
done
python -m prjiav.stage_zip ../Totalsegmentator_dataset_v300.zip "$r/confirmation" --train 100 --val 0 --seed 2045 "${exclude[@]}"
exclude+=(--exclude-manifest "$r/confirmation/manifest.json")
python -m prjiav.stage_zip ../Totalsegmentator_dataset_v300.zip "$r/tune" --train 75 --val 0 --seed 2046 "${exclude[@]}"
exclude+=(--exclude-manifest "$r/tune/manifest.json")
python -m prjiav.stage_zip ../Totalsegmentator_dataset_v300.zip "$r/train-extra" --train 90 --val 0 --seed 2047 "${exclude[@]}"
python -m scripts.coverage_v3_partition "$p" "$r/partitions.json"
python -m scripts.coverage_v3_seg_cache "$p" "$r/partitions.json" "$b" "$j" "$r/seg-cache"
python -m scripts.train_coverage_v3_seg "$r/seg-cache" "$r/seg-train" --epochs 18 --batch 128
mask=$r/seg-train/mask32.pt
python -m scripts.coverage_v3_feature_cache "$p" "$r/partitions.json" "$old/cache" "$old/projection-cache" "$b" "$j" "$mask" "$r/features" --seg-cache "$r/seg-cache" --exact-prefix 114
python -m scripts.train_coverage_v3 "$r/features" "$old/protocol.json" "$r/neural" --epochs 42 --batch 96 --device cuda
python -m scripts.coverage_v3_sides "$p" "$r/partitions.json" "$old/cache" "$r/features" "$r/sides"
python -m scripts.train_coverage_v3_sides "$r/features" "$r/sides" "$r/neural" "$r/side-train" --epochs 30 --device cuda
python -m scripts.train_coverage_v3_tree "$r/features" "$r/neural" "$r/tree"
python -m scripts.coverage_v3_dense_probe "$p" "$r/partitions.json" "$p/dense-tuned-2027/model.pt" "$r/dense-probe" --device cpu
python -m scripts.coverage_v3_cube_cache "$p" "$r/partitions.json" "$old/cache" "$r/features" "$r/cube-cache"
python -m scripts.train_coverage_v3_cube "$r/features" "$r/sides" "$r/cube-cache" "$r/neural" "$r/cube-train-final" --epochs 20 --batch 32 --device cuda
python -m scripts.coverage_v3_exact_prepare "$p" "$r/partitions.json" "$old/cache" "$r/features" "$r/exact-input"
python -m scripts.coverage_v3_exact_run "$r/exact-input" "$b" "$j" "$mask" "$r/exact-segment" --batch 48
python -m scripts.train_coverage_v3_sides "$r/features" "$r/sides" "$r/neural" "$r/refined" --epochs 18 --device cuda --exact-root "$r/exact-segment" --refine-from "$r/side-train" --partitions "$r/partitions.json"
python -m scripts.select_coverage_v3 "$r/features" "$r/neural" "$r/tree" "$old/protocol.json" "$r/selection-final.json" --side "$r/side-train" --refined "$r/refined" --dense-probe "$r/dense-probe" --dense-checkpoint "$p/dense-tuned-2027/model.pt" --cube-cache "$r/cube-cache" --cube-train "$r/cube-train-final" --device cuda
python -m scripts.freeze_coverage_v3 "$r" "$b" "$j" "$mask" "$old/protocol.json" "$r/selection-final.json" "$r/protocol.json"
python -m scripts.confirm_coverage_v3 "$r/confirmation" "$b" "$j" "$mask" "$old/protocol.json" "$r/protocol.json" "$r/confirmed"
python -m scripts.infer_coverage_v3 "$SCAN" "$b" "$j" "$mask" "$old/protocol.json" "$r/protocol.json" --candidate best_standard95
python -m scripts.report_coverage_v3 "$r" ../Rapport_PRJIAV/filtre_yolo/couverture_v3
python -m unittest discover -s tests -v
```

SHA256 protocole : `bbe7a327ad677861c0a7530bc45b0a636b1de98f6182cf857894430817f0e4ae`.

SHA256 manifeste : `4c47b2b21e05a6feb6df7bd80b047042e4c2c92af5248bb3011c0960825c22b1`.

SHA256 décodeur masque : `ee0867e391beae0e647199447722a338e193a3a16b32f163fe529452f23ead6e`.

Python 3.12.10, PyTorch 2.9.1+cu128, Ultralytics 8.3.228, NumPy 2.5.4, nibabel 5.5.0, OpenCV 5.1.0.95 et scikit-learn 1.10.0. Scans, poids et prédictions par cas restent hors Git. Source [TotalSegmentator v3](https://zenodo.org/records/22688904).
