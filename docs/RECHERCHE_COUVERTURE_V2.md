# Couverture anatomique : recherche d’un F1 macro de 90 %

## Résumé

Objectif principal atteint en confirmation indépendante. Meilleur candidat observé : projection_global, F1 macro standard 0.9044 (95 % bootstrap par sujet : 0.869 à 0.938), contre 0.8391 pour la tête distillée précédente. On conserve les scores AP3D et HU de la référence sur cette même cohorte ou on documente explicitement les éventuelles différences en FP16 fusionnée. L’objectif exige 0,90 sur l’ensemble des masques sources non vides, sans changer de définition après la mesure. Les troncatures supplémentaires et le sous-groupe de masques sources intérieurs sont des mesures secondaires.

Le gain apparié du meilleur candidat est de 6.53 points (IC95 2.03 à 11.14). L’intervalle absolu inclut 0,90 : le seuil est franchi en observation, sans garantie statistique que la population entière dépasse 90 %.

## Données et protocole

TotalSegmentator v3.0.0, archive MD5 `0728beea76475e92cdb3160e228265d1`. 550 nouveaux CT pour entraînement, 75 pour réglage (graine 2039), plus les 256 CT de la partition train dense-matched utilisée précédemment. Aucun des 30, 40 et 60 CT de confirmation antérieurs n’est utilisé pour régler les modèles. Le test officiel reste intact. Une nouvelle confirmation de 100 CT est réservée avant apprentissage, par tirage graine 2040 dans la population officielle train restante. Le manifeste d’extraction indique « train » car il s’agit d’un prélèvement dans cette population ; ces 100 CT occupent exclusivement le rôle de confirmation indépendante dans la présente étude.

Toutes les empreintes des CT décompressés et identifiants de sujets sont disjoints des manifestes d’exclusion et de la cohorte de développement. Pas d’identifiant patient, donc indépendance patient non démontrable. Les 171 CT d’entraînement sans masque cible non vide sont écartés du calcul de la perte de couverture ; les 635 autres fournissent les 6 790 situations d’apprentissage. Les 75 CT de réglage fournissent 450 situations clean/crop. Les troncatures d’apprentissage incluent retraits axiaux des deux côtés, 15/25/40/55/60 %, bilatéraux et retraits ciblés par la masse d’un masque. Les masques servent exclusivement aux labels et à la construction des variantes, jamais aux entrées du modèle.

Extraction des caractéristiques YOLO gelées : 401.3 s train et 30.4 s réglage. Les 40 coupes de 320 × 320 sont échantillonnées sur le bloc restant, sans zone vide. Deux coupes natives extrêmes sont évaluées en supplément pour les modèles concernés. Le protocole primaire est identique à la précédente campagne (original et deux troncatures ; quatre corruptions simulées Hu pour HU). Stress séparé : retrait inférieur/supérieur 15 % et inférieur 60 %. Les masques sources vides restent indéterminés. Pour la sous-analyse axiale intérieure, le masque source doit être non vide et ne toucher aucune des deux faces axiales natives ; ce critère est fixé dans le protocole avant confirmation, sans prétendre établir l’intégrité anatomique clinique.

## Nouveaux modèles

On repart du YOLO40 distillé. Aucun nouveau poids du détecteur ou de la tête HU n’est entraîné. On collecte, par plan axial, 256 caractéristiques visuelles gelées, les meilleures prédictions de score et géométrie par organe, les positions échantillonnées, les 42 caractéristiques de tête existante, les logits de référence et quatre indices physiques dérivés de la taille et du spacing natifs. La branche axiale encode les 40 ou 42 plans, avec projection dense, convolutions 1D et agrégation des quatre régions axiales et des extrémités. Elle prédit une correction résiduelle des trois logits ; les variantes multitâches ajoutent une régression de la fraction de masque conservée et une supervision de présence sur chaque coupe. Inspiration [Bai et al., 2018](https://arxiv.org/abs/1803.01271) pour les convolutions de séquence. Le modèle a été conçu pour les caractéristiques partagées du projet.

| Architecture | Paramètres ajoutés | Époque retenue | F1 standard | F1 stress |
|---|---:|---:|---:|---:|
| pool40 | 19759 | 33 | 0,858 | 0,886 |
| axial40_multi | 29495 | 18 | 0,864 | 0,879 |
| axial42_multi | 29495 | 39 | 0,862 | 0,897 |
| axial42_ce | 29495 | 18 | 0,874 | 0,900 |
| axial42_wide | 44263 | 39 | 0,867 | 0,903 |


Les labels des troncatures partielles étant fréquents en train, on teste un rééquilibrage des scénarios : sur-échantillonnage des originaux (4 ou 5 fois) et des retraits proches de 25/40/55 %, fine-tuning à taux plus faible à partir des têtes précédentes. Comparaison CE, focal et supervision fraction/occupation.

| Rééquilibrage | Époque | F1 standard | F1 stress |
|---|---:|---:|---:|
| weighted_ce | 21 | 0,876 | 0,903 |
| weighted_focal | 0 | 0,874 | 0,900 |
| weighted_multi | 24 | 0,873 | 0,905 |
| weighted_no_edge | 24 | 0,866 | 0,881 |

## Géométrie, calibration et contexte global

Quatre modèles de gradient boosting histogramme sont entraînés sur des statistiques de détection axiale, surfaces, extrémités, caractéristiques physiques et projection aléatoire des caractéristiques visuelles. Leur coût est faible en mémoire mais le standard progresse peu. Un deuxième classificateur estime si l’ensemble du scanner ressemble à une acquisition native ou à une troncature simulée. Son AUC de réglage standard est 0,822 ; ce signal est un proxy contextuel et ne permet pas de reconnaître de façon certaine une troncature clinique.

| Arbres | F1 standard | F1 stress | Nœuds |
|---|---:|---:|---:|
| compact | 0,824 | 0,895 | 8700 |
| balanced | 0,812 | 0,884 | 8700 |
| deep | 0,815 | 0,895 | 28820 |
| deep_balanced | 0,819 | 0,895 | 28860 |

On teste une correction probabiliste des logits à base de mélange avec la tête distillée, confiance de détection aux extrémités, probabilité de contexte original et biais de classes. La correction est réglée via cinq plis groupés par sujet sur la validation ; on ne retient un réglage que si le score combiné hors pli progresse et le F1 standard ne recule pas. Les architectures avaient déjà été sélectionnées sur les 75 CT, donc le hors-pli de calibration reste une mesure de développement, pas une confirmation indépendante.

| Candidat | Standard brut | Standard hors pli | Standard réglé | Stress réglé |
|---|---:|---:|---:|---:|
| ensemble3 | 0,877 | 0,881 | 0,894 | 0,913 |
| ensemble4 | 0,876 | 0,875 | 0,876 | 0,904 |
| weighted_ce | 0,876 | 0,874 | 0,876 | 0,903 |
| weighted_ce-standard | 0,876 | 0,874 | 0,876 | 0,903 |
| weighted_multi | 0,873 | 0,886 | 0,904 | 0,888 |
| weighted_multi-standard | 0,873 | 0,886 | 0,904 | 0,888 |
| ensemble2 | 0,871 | 0,885 | 0,899 | 0,910 |
| weighted_no_edge | 0,866 | 0,868 | 0,885 | 0,900 |

On teste enfin une petite branche CNN de contexte orthogonal. Elle échantillonne 64 plans et réduit leur grille dans le plan avec interpolation à aire, calcule trois projections coronales et trois sagittales (moyenne, écart type HU fenêtré et occupation corporelle), puis apprend une correction des logits de la tête axiale. La branche est entraînée sur les mêmes cas, avec fraction et statut original en supervision auxiliaire. La grille de projection demeure grossière ; la localisation YOLO et le calcul HU natif restent inchangés.

| Projection | Paramètres ajoutés à la tête axiale | F1 standard brut | F1 stress brut |
|---|---:|---:|---:|
| projection24 | 24891 | 0,869 | 0,900 |
| projection32 | 33675 | 0,882 | 0,910 |

## Sélection figée et confirmation (100 CT)

Les sept variantes sont figées dans le JSON de protocole avant la première inférence de confirmation. Le modèle de référence, l’axial léger sans extrémités, l’axial brut, le meilleur standard calibré, le compromis standard/stress, la projection globale et le runtime fusionné constituent des bras séparés. Le standard de réglage de la meilleure tête calibrée est 0,904.

Matériel NVIDIA GeForce RTX 5080, PyTorch 2.9.1+cu128. Sur les 100 CT, 61 contiennent au moins un masque connu. Supports d’AP : foie 60, rein gauche 54, rein droit 54, rate 60. Toutes les métriques sont calculées sur les mêmes sujets. AP50/AP75 calculées sur les originaux, F1 HU sur originaux et corruptions, F1 couverture sur originaux et troncatures. Le coût inclut préparation native, inférence, NMS et assemblage. Pic VRAM PyTorch allouée avec un seul modèle isolé. Profil intercalé en deux répétitions par CT, ordre aléatoire graine 2041 et premier volume exclu.

| Candidat | AP50 | AP75 | F1 HU | F1 standard | F1 stress | F1 intérieur standard | Latence p50 intercalée ms | VRAM Mio | Paramètres réseau | Nœuds arbre |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| reference40_distill | 0,832 | 0,632 | 0,986 | 0,839 | 0,762 | 0,890 | 38,299 | 222,497 | 2617268 | 0 |
| axial40_light | 0,832 | 0,632 | 0,986 | 0,864 | 0,886 | 0,949 | 39,730 | 222,614 | 2646763 | 0 |
| axial42_raw | 0,832 | 0,632 | 0,986 | 0,853 | 0,874 | 0,948 | 46,317 | 222,577 | 2646763 | 0 |
| axial42_calibrated | 0,832 | 0,632 | 0,986 | 0,896 | 0,856 | 0,953 | 47,378 | 222,633 | 2661531 | 3764 |
| axial42_balanced | 0,832 | 0,632 | 0,986 | 0,894 | 0,879 | 0,964 | 48,409 | 222,750 | 2691026 | 3764 |
| projection_global | 0,832 | 0,632 | 0,986 | 0,904 | 0,877 | 0,961 | 57,423 | 222,736 | 2686422 | 3764 |
| axial42_calibrated_fused | 0,832 | 0,632 | 0,986 | 0,898 | 0,857 | 0,953 | 43,138 | 193,955 | 2653843 | 3764 |


| Candidat | Couvert | Partiel | Hors champ | IC95 F1 standard |
|---|---:|---:|---:|---|
| reference40_distill | 0,895 | 0,720 | 0,902 | [0,777 ; 0,892] |
| axial40_light | 0,896 | 0,732 | 0,963 | [0,818 ; 0,908] |
| axial42_raw | 0,886 | 0,723 | 0,950 | [0,803 ; 0,904] |
| axial42_calibrated | 0,931 | 0,785 | 0,973 | [0,857 ; 0,932] |
| axial42_balanced | 0,928 | 0,784 | 0,969 | [0,850 ; 0,936] |
| projection_global | 0,936 | 0,801 | 0,976 | [0,869 ; 0,938] |
| axial42_calibrated_fused | 0,932 | 0,788 | 0,973 | [0,859 ; 0,933] |


### Contrôle de robustesse et coût

| Candidat | F1 combiné standard + stress | F1 stress intérieur | p95 intercalée ms | p50 total NIfTI ms | Δ médian traitement ms |
|---|---:|---:|---:|---:|---:|
| reference40_distill | 0,801 | 0,787 | 74,106 | 117,089 | 0,000 |
| axial40_light | 0,876 | 0,928 | 76,820 | 118,201 | 1,308 |
| axial42_raw | 0,864 | 0,916 | 83,433 | 123,418 | 8,733 |
| axial42_calibrated | 0,876 | 0,891 | 84,554 | 121,266 | 9,761 |
| axial42_balanced | 0,887 | 0,921 | 86,169 | 125,937 | 10,620 |
| projection_global | 0,891 | 0,909 | 96,258 | 126,390 | 18,311 |
| axial42_calibrated_fused | 0,877 | 0,893 | 79,430 | 119,803 | 5,468 |


| Candidat | Détections exactes | Logits HU exacts | Classes HU exactes | Δ F1 standard (IC95) | Δ F1 stress (IC95) |
|---|---:|---:|---:|---|---|
| reference40_distill | 1000/1000 | 1000/1000 | 1000/1000 | Référence | Référence |
| axial40_light | 1000/1000 | 1000/1000 | 1000/1000 | 0,025 [-0,022 ; 0,075] | 0,125 [0,078 ; 0,169] |
| axial42_raw | 1000/1000 | 1000/1000 | 1000/1000 | 0,014 [-0,033 ; 0,060] | 0,112 [0,070 ; 0,155] |
| axial42_calibrated | 1000/1000 | 1000/1000 | 1000/1000 | 0,057 [0,012 ; 0,103] | 0,094 [0,049 ; 0,139] |
| axial42_balanced | 1000/1000 | 1000/1000 | 1000/1000 | 0,055 [0,011 ; 0,104] | 0,118 [0,072 ; 0,162] |
| projection_global | 1000/1000 | 1000/1000 | 1000/1000 | 0,065 [0,020 ; 0,111] | 0,115 [0,074 ; 0,158] |
| axial42_calibrated_fused | 62/1000 | 367/1000 | 1000/1000 | 0,059 [0,013 ; 0,104] | 0,096 [0,049 ; 0,141] |

Les intervalles absolus proviennent de 2 000 tirages de sujets (graine 2044), les différences appariées de 500 tirages. Les variantes d’un même sujet restent ensemble. Ces intervalles exploratoires ne corrigent pas la multiplicité. La fusion FP16 peut changer les coordonnées numériques même si les AP et classes HU restent comparables.

| Candidat | Boîtes hors champ brutes | Après filtre couverture | Boîtes visibles conservées |
|---|---:|---:|---:|
| reference40_distill | 23/146 | 6 | 521/538 |
| axial40_light | 23/146 | 1 | 526/538 |
| axial42_raw | 23/146 | 2 | 525/538 |
| axial42_calibrated | 23/146 | 3 | 527/538 |
| axial42_balanced | 23/146 | 3 | 527/538 |
| projection_global | 23/146 | 3 | 527/538 |
| axial42_calibrated_fused | 23/146 | 3 | 527/538 |

Exemples sélectionnés après mesure pour illustrer des corrections et des erreurs résiduelles. Les rectangles proviennent des prédictions déjà calculées, les CT de la cohorte réservée. Aucune nouvelle hypothèse n’est réglée dessus.


## Conclusion scientifique

Le meilleur compromis standard observé correspond à projection_global. Le meilleur stress correspond à axial40_light. Le choix de profil dépend de la tolérance en coût ainsi que des scores des trois tâches. Les variantes qui ne modifient que les têtes de couverture peuvent maintenir exactement détection et HU, y compris les rangs AP. Les corrections restent fondées sur une estimation indirecte du champ de vue.

Le candidat projection_global atteint 90.44 % standard avec 69154 paramètres réseau supplémentaires (2.64 %), 222.7 Mio de VRAM et 57.4 ms de traitement médian. Le surcoût de la projection et des plans extrêmes est réel. La variante axiale fusionnée constitue un profil plus rapide et moins gourmand en mémoire, avec un F1 légèrement inférieur au seuil principal. La classe partielle reste la plus difficile ; son F1 atteint 80.1 %.

La totalité du masque source conservée ne prouve pas qu’un organe anatomique est intégralement visible. Certains CT natifs touchent déjà une face axiale et un cas naturellement tronqué peut ressembler à un crop synthétique. Le sous-groupe intérieur est donc utile comme contrôle méthodologique, mais ne remplace jamais le score principal. Les corruptions HU restent simulées. Les 100 CT ont été utilisés uniquement pour cette comparaison figée. Toute itération ultérieure réglée sur ces observations nécessite de nouveaux CT réservés.

Les figures, les exemples de CT et le rapport HTML autonome sont générés localement. Les images et prédictions par cas restent hors du dépôt.

## Reproduction

```bash
p=../prjiav-local
r=$p/coverage-v2
o=$p/fast-filter-v1
d=$p/external/datasets/dense-matched
base=$o/transfer-n/weights/best.pt
joint=$p/coverage-research/head-train/distill.pt
python -m pip install -r requirements-coverage-v2.txt
python -m prjiav.stage_zip ../Totalsegmentator_dataset_v300.zip "$r/development" --train 550 --val 75 --seed 2039 --exclude-manifest "$p/dense-cohort/manifest.json" --exclude-manifest "$p/pilot-cohort/manifest.json" --exclude-manifest "$p/hu-extra-holdout/manifest.json" --exclude-manifest "$o/joint-confirmation/manifest.json" --exclude-manifest "$p/joint-research/confirmation/manifest.json" --exclude-manifest "$p/coverage-research/confirmation/manifest.json"
python -m prjiav.stage_zip ../Totalsegmentator_dataset_v300.zip "$r/confirmation" --train 100 --val 0 --seed 2040 --exclude-manifest "$p/dense-cohort/manifest.json" --exclude-manifest "$p/pilot-cohort/manifest.json" --exclude-manifest "$p/hu-extra-holdout/manifest.json" --exclude-manifest "$o/joint-confirmation/manifest.json" --exclude-manifest "$p/joint-research/confirmation/manifest.json" --exclude-manifest "$p/coverage-research/confirmation/manifest.json" --exclude-manifest "$r/development/manifest.json"
python -m scripts.reserve_coverage_v2 "$p" "$r/reservation.json"
python -m scripts.coverage_v2_cache "$r/development" "$p/dense-cohort" "$d/partitions.json" "$base" "$joint" "$r/cache"
python -m scripts.train_coverage_v2 "$r/cache" "$r/train" --epochs 45 --batch 128
python -m scripts.train_coverage_v2_tree "$r/cache" "$r/tree"
python -m scripts.reweight_coverage_v2 "$r/cache" "$r/train" "$r/reweighted" --epochs 30
python -m scripts.train_coverage_v2_origin "$r/cache" "$r/origin"
python -m scripts.calibrate_coverage_v2 "$r/cache" "$r/train" "$r/reweighted" "$r/tree" "$r/origin" "$r/calibrated.json"
python -m scripts.coverage_v2_projection_cache "$r/development" "$p/dense-cohort" "$r/cache" "$r/projection-cache"
python -m scripts.train_coverage_v2_projection "$r/cache" "$r/projection-cache" "$r/reweighted/weighted_multi.pt" "$r/projection-train" --epochs 36
python -m scripts.select_coverage_v2_projection "$r/cache" "$r/projection-cache" "$r/reweighted/weighted_multi.pt" "$r/projection-train" "$r/origin" "$r/projection-selection.json"
python -m scripts.freeze_coverage_v2 "$r" "$base" "$joint" "$r/protocol.json"
python -m scripts.confirm_coverage_v2 "$r/confirmation" "$base" "$joint" "$r/protocol.json" "$r/confirmed"
python -m scripts.infer_coverage_v2 "$SCAN" "$base" "$joint" "$r/protocol.json" --candidate projection_global
python -m scripts.report_coverage_v2 "$r" ../Rapport_PRJIAV/filtre_yolo/couverture_v2
python -m unittest discover -s tests -v
```

SHA256 manifeste : `330fcb1a1b25d7691c2f33516a9dd23429212af290fe387553fce2ef38bbc685`.

SHA256 protocole : `181e3ff66aac95f1cb35b91940430ba7d50c31ed1ef6162912166701099a5723`.

SHA256 checkpoint distillé : `7725f4753e5a5efe7a216b5ca38641a926cac735b4ff59785765da2adfebc5c3`.

Python 3.12.10, PyTorch 2.9.1+cu128, Ultralytics 8.3.228, NumPy 2.5.4, nibabel 5.5.0, OpenCV 5.1.0.95, scikit-learn 1.10.0. Scans, poids et prédictions par cas restent hors Git. Source [TotalSegmentator v3](https://zenodo.org/records/22688904).

Campagne suivante : [Recherche couverture v3](RECHERCHE_COUVERTURE_V3.md).
