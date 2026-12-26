# Recherche de compromis pour le YOLO multitâche PRJIAV

## Question scientifique

On cherche un filtre rapide qui localise le foie, les deux reins et la rate, estime la couverture anatomique et détecte les anomalies HU simulées. Le modèle v3 est un YOLO transféré à quatre classes avec deux têtes auxiliaires sur les caractéristiques partagées. Il compte 2 617 268 paramètres ; la branche HU reçoit également 123 caractéristiques du volume natif. On part de 24 coupes axiales de 320 × 320, échantillonnées uniformément sur tout le champ de vue. Les boîtes 2D sont reconstruites en boîte 3D par organe. Les essais suivants modifient la densité, la reconstruction, la stratégie de passage et le runtime sans changer le checkpoint v3, sauf l’ablation de la branche axiale.

## Protocole avant évaluation

TotalSegmentator v3.0.0 (DOI 10.5281/zenodo.22688904, archive MD5 `0728beea76475e92cdb3160e228265d1`). 25 CT de réglage déjà disponibles, 64 CT d’entraînement pour l’ablation, et 40 CT supplémentaires réservés avant sélection. Les identifiants de sujets et SHA256 des CT décompressés ont été vérifiés contre les cohortes denses, pilote, HU et les 30 CT de confirmation précédents. Aucun chevauchement détecté. Les identifiants patient sont indisponibles. Le test officiel de 109 CT et les 30 CT antérieurs sont exclus du réglage et de cette confirmation.

Sept situations par CT (original, deux troncatures, offset HU, gain, clipping, quantification) avec graine 2032. On retire réellement les coupes, puis on échantillonne les restantes. La couverture est la fraction de masque source conservée, avec classe indéterminée si le masque source est vide. Les intensités natives servent à la tête HU ; les images YOLO utilisent une fenêtre −160/240 HU et sont redimensionnées en 320 × 320. AP3D calculée uniquement sur les originaux, aux IoU 0,50 et 0,75 ; F1 macro couverture sur original et troncatures, F1 macro HU sur original et quatre corruptions simulées. Les variantes d’un même sujet restent ensemble. 40 CT, 280 situations, 160 organes originaux possibles, 480 situations organe pour couverture, 200 exemples HU. Les masques absents d’origine sont ignorés.

En confirmation, 26 CT sur 40 contiennent au moins un masque cible non vide. Les supports d’AP sont 26 foies, 23 reins gauches, 22 reins droits et 25 rates, soit 96 organes. 192 situations organe sans masque source sont ignorées pour le F1 couverture, 288 sont évaluées. Les 14 CT sans masque cible contribuent au benchmark HU et de coût, mais pas à l’AP des organes.

Les seuils, stratégies et checkpoints sont figés avant confirmation. Critère de réglage : 0,5 AP50 + 0,25 F1 couverture + 0,25 F1 HU, budget équilibré ≤ 135 % du temps indicatif du modèle 24 coupes. Toutes les configurations figées sont ensuite rapportées. Bootstrap apparié par sujet, 500 tirages, graine 2034 ; intervalles exploratoires à 95 %, sans correction de multiplicité.

## Densité d’échantillonnage

Plus de coupes diminue la distance axiale entre observations, ce qui aide à trouver les limites supérieures et inférieures ; trop de coupes augmente le coût, et peut relier des faux positifs. Neuf densités testées avec le même checkpoint. Seuil et tolérance aux coupes manquées réglés sur les 25 CT.

| Coupes | AP50 | AP75 | F1 couverture | F1 HU | Forward + décodage p50 (ms) |
|---:|---:|---:|---:|---:|---:|
| 8 | 0,505 | 0,075 | 0,743 | 0,984 | 14,311 |
| 12 | 0,636 | 0,190 | 0,788 | 0,984 | 16,459 |
| 16 | 0,779 | 0,339 | 0,792 | 0,984 | 18,575 |
| 20 | 0,804 | 0,479 | 0,817 | 0,984 | 21,892 |
| 24 | 0,835 | 0,585 | 0,829 | 0,984 | 24,223 |
| 26 | 0,890 | 0,544 | 0,843 | 0,984 | 25,435 |
| 32 | 0,881 | 0,674 | 0,827 | 0,984 | 28,875 |
| 40 | 0,930 | 0,739 | 0,851 | 0,984 | 35,291 |
| 48 | 0,902 | 0,719 | 0,843 | 0,984 | 39,474 |


## Reconstruction et sélection adaptative

La reconstruction de référence choisit la séquence de coupes dont la somme des scores est maximale, puis prend l’enveloppe 3D. On teste une enveloppe robuste aux quantiles 10/90 %, un suivi dynamique de boîtes adjacentes qui exige un IoU 2D suffisant et pénalise les sauts, et leur combinaison. Les 3 modes alternatifs, 5 seuils et 3 tolérances sont évalués sur les prédictions mises en cache. On conserve une alternative par densité avec le meilleur AP50, puis AP75 en second critère.

On teste aussi six couples de densités en cascade. Le passage haute densité est déclenché par une faible confiance couverture ou HU, une boîte faible ou une incohérence entre présence de boîte et classe de couverture. Cette idée rejoint l’inférence à budget adaptatif (Berestizshevsky et Even, [Dynamically Controllable Deep Learning Networks](https://arxiv.org/abs/1805.10982)). Les seuils de la cascade sont réglés uniquement sur les 25 CT. Son coût de réglage est une estimation à deux passages, mesuré ensuite réellement sur la confirmation.

Meilleur score combiné sur réglage : 40 coupes, 0,924. Cascade équilibrée : 24 puis 40 coupes, score 0,904, déclenchée pour 20 % des originaux de réglage. Le suivi à 24 coupes donne AP50 0,855.

## Architecture alternative

Hypothèse : une branche Conv1D axiale résiduelle aide la couverture en conservant positions et voisinages. Elle encode chaque coupe sur huit dimensions, concatène les quatre confiances d’organes et la position, passe par deux convolutions 1D (dont une dilatée), pool six régions axiales et prédit 12 logits résiduels. Le résidu démarre à zéro, donc la sortie initiale est identique. Inspiration pour les convolutions de séquence : [Bai et al., 2018](https://arxiv.org/abs/1803.01271). C’est une adaptation spécifique au projet.

| Bras | Paramètres | Époque 0, score | Époque 2 | Époque 4 | Époque retenue |
|---|---:|---:|---:|---:|---:|
| reference | 2617268 | 0,871 | 0,870 | 0,857 | 0 |
| axial | 2622424 | 0,871 | 0,870 | 0,857 | 0 |

Les deux bras repartent des mêmes poids, sur les mêmes 64 sujets et quatre époques supplémentaires. Le meilleur score reste à l’époque zéro. La branche ajoute 5 156 paramètres mais n’apporte pas de gain dans cette ablation. Elle n’est donc pas sélectionnée pour confirmation. Ce résultat porte sur ce budget et cette initialisation ; un entraînement plus long ou un apprentissage à plusieurs densités pourrait donner une autre conclusion.

## Optimisation du runtime

Le runtime packed évite trois canaux CT temporaires avant le redimensionnement, utilise un histogramme HU à bins uniformes équivalent, puis regroupe le transfert GPU→CPU des résultats NMS. Sur les cas testés, pixels et caractéristiques HU exactement identiques ; packed reproduit les boîtes, scores et argmax. Les variantes fused fusionnent convolution et BatchNorm ; half stocke le détecteur en FP16 ; fast ajoute stockage channels-last et réduction des cartes avant sigmoid. Les variantes fusionnées ont les mêmes métriques sur réglage mais des écarts numériques de coordonnées, donc elles ne sont pas déclarées strictement identiques.

| Mode sur 25 CT | Traitement p50 ms | P95 ms | Pic alloué Mio | AP50 | AP75 | F1 couverture | F1 HU |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 46,087 | 59,987 | 151,072 | 0,835 | 0,585 | 0,829 | 0,984 |
| packed | 32,946 | 46,989 | 151,072 | 0,835 | 0,585 | 0,829 | 0,984 |
| fused | 33,981 | 50,389 | 150,187 | 0,835 | 0,585 | 0,829 | 0,984 |
| fused_half | 31,471 | 40,851 | 145,239 | 0,835 | 0,585 | 0,829 | 0,984 |
| fused_fast | 31,563 | 42,829 | 131,333 | 0,835 | 0,585 | 0,829 | 0,984 |

## Confirmation indépendante

RTX 5080, PyTorch 2.9.1+cu128. Tous les candidats ont été exécutés sur les mêmes 40 CT. Temps après décodage inclut les caractéristiques HU, l’échantillonnage, le passage GPU, le NMS et les boîtes 3D. Temps total inclut la lecture du NIfTI. Modèle chargé avant chronométrage, premier CT exclu, mesures 39 CT. Pic mémoire PyTorch allouée, modèle isolé. Le stockage, la décompression et les caches du système affectent le temps total. Les résultats des 25 CT ci-dessus sont exploratoires et ne sont pas mélangés avec ceux-ci.

| Candidat | AP50 | AP75 | F1 couverture | F1 HU | p50 traitement ms | p95 traitement ms | p50 total ms | Pic Mio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| reference24 | 0,800 | 0,472 | 0,807 | 0,990 | 34,765 | 58,884 | 118,912 | 151,072 |
| packed24 | 0,800 | 0,472 | 0,807 | 0,990 | 30,780 | 53,312 | 116,131 | 151,072 |
| track24 | 0,810 | 0,468 | 0,807 | 0,990 | 31,153 | 54,926 | 117,165 | 151,072 |
| static26 | 0,797 | 0,506 | 0,774 | 0,990 | 33,666 | 56,286 | 110,579 | 159,927 |
| static32 | 0,846 | 0,522 | 0,799 | 0,990 | 37,380 | 65,620 | 117,257 | 188,597 |
| static40 | 0,880 | 0,612 | 0,792 | 0,990 | 39,811 | 75,279 | 119,676 | 222,402 |
| adaptive24_40 | 0,872 | 0,530 | 0,792 | 0,990 | 42,340 | 94,916 | 139,644 | 222,603 |
| fused40 | 0,881 | 0,612 | 0,795 | 0,990 | 40,562 | 70,914 | 117,560 | 193,724 |


### AP50 par organe

| Candidat | Foie | Rein gauche | Rein droit | Rate |
|---|---:|---:|---:|---:|
| reference24 | 0,921 | 0,850 | 0,709 | 0,719 |
| packed24 | 0,921 | 0,850 | 0,709 | 0,719 |
| track24 | 0,921 | 0,850 | 0,709 | 0,760 |
| static26 | 0,919 | 0,853 | 0,651 | 0,765 |
| static32 | 0,862 | 0,845 | 0,779 | 0,896 |
| static40 | 0,919 | 0,947 | 0,751 | 0,902 |
| adaptive24_40 | 0,919 | 0,907 | 0,748 | 0,914 |
| fused40 | 0,919 | 0,950 | 0,751 | 0,902 |

### F1 par classe de couverture

| Candidat | Couvert (proxy) | Partiel | Hors champ simulé |
|---|---:|---:|---:|
| reference24 | 0,893 | 0,713 | 0,816 |
| packed24 | 0,893 | 0,713 | 0,816 |
| track24 | 0,893 | 0,713 | 0,816 |
| static26 | 0,863 | 0,650 | 0,808 |
| static32 | 0,878 | 0,678 | 0,842 |
| static40 | 0,886 | 0,667 | 0,825 |
| adaptive24_40 | 0,886 | 0,667 | 0,825 |
| fused40 | 0,889 | 0,673 | 0,825 |

### F1 par classe de qualité HU

| Candidat | Original | Offset | Gain | Clipping | Quantification |
|---|---:|---:|---:|---:|---:|
| reference24 | 0,987 | 0,976 | 0,987 | 1,000 | 1,000 |
| packed24 | 0,987 | 0,976 | 0,987 | 1,000 | 1,000 |
| track24 | 0,987 | 0,976 | 0,987 | 1,000 | 1,000 |
| static26 | 0,987 | 0,976 | 0,987 | 1,000 | 1,000 |
| static32 | 0,987 | 0,976 | 0,987 | 1,000 | 1,000 |
| static40 | 0,987 | 0,976 | 0,987 | 1,000 | 1,000 |
| adaptive24_40 | 0,987 | 0,976 | 0,987 | 1,000 | 1,000 |
| fused40 | 0,987 | 0,976 | 0,987 | 1,000 | 1,000 |

### Écarts vis-à-vis de reference24, bootstrap apparié

| Candidat | Δ AP50 [IC95] | Δ couverture [IC95] | Δ HU [IC95] |
|---|---|---|---|
| packed24 | 0,000 [0,000 ; 0,000] | 0,000 [0,000 ; 0,000] | 0,000 [0,000 ; 0,000] |
| track24 | 0,010 [0,000 ; 0,034] | 0,000 [0,000 ; 0,000] | 0,000 [0,000 ; 0,000] |
| static26 | -0,003 [-0,077 ; 0,073] | -0,034 [-0,076 ; 0,004] | 0,000 [0,000 ; 0,000] |
| static32 | 0,046 [0,001 ; 0,095] | -0,008 [-0,044 ; 0,026] | 0,000 [0,000 ; 0,000] |
| static40 | 0,080 [0,017 ; 0,161] | -0,015 [-0,047 ; 0,018] | 0,000 [0,000 ; 0,000] |
| adaptive24_40 | 0,073 [0,024 ; 0,142] | -0,015 [-0,049 ; 0,009] | 0,000 [0,000 ; 0,000] |
| fused40 | 0,081 [0,017 ; 0,163] | -0,012 [-0,044 ; 0,022] | 0,000 [0,000 ; 0,000] |

### Boîtes résiduelles lors d’une troncature simulée

| Candidat | Hors champ | Boîtes brutes hors champ | Après filtre couverture | Visibles | Boîtes visibles après filtre |
|---|---:|---:|---:|---:|---:|
| reference24 | 51 | 2 | 2 | 237 | 228 |
| packed24 | 51 | 2 | 2 | 237 | 228 |
| track24 | 51 | 2 | 2 | 237 | 228 |
| static26 | 51 | 2 | 2 | 237 | 225 |
| static32 | 51 | 2 | 2 | 237 | 230 |
| static40 | 51 | 6 | 2 | 237 | 231 |
| adaptive24_40 | 51 | 4 | 2 | 237 | 231 |
| fused40 | 51 | 6 | 2 | 237 | 231 |

La cascade a utilisé le deuxième passage sur 40.0 % des originaux et 47.5 % de l’ensemble des situations. Les AP du tableau utilisent les boîtes brutes au seuil figé ; le filtrage couverture est présenté séparément car il peut également supprimer un vrai organe visible.

### Boîtes sur origines indéterminées

Les 64 organes dont le masque source est vide ne sont pas annotés comme négatifs. Le nombre de boîtes émises reste un signal à inspecter, mais ne permet pas de calculer un taux de faux positifs anatomiques.

| Candidat | Boîtes pour 64 masques source vides |
|---|---:|
| reference24 | 11 |
| packed24 | 11 |
| track24 | 11 |
| static26 | 9 |
| static32 | 14 |
| static40 | 29 |
| adaptive24_40 | 25 |
| fused40 | 29 |

Le runtime packed24 reproduit exactement 280/280 lignes de prédiction du modèle de référence, y compris les probabilités et les boîtes.

## Lecture scientifique

Meilleur score combiné observé : fused40 (0,887). Plus rapide après décodage : packed24 (30,780 ms). Frontière descriptive qualité combinée/temps médian : packed24, track24, static32, static40, fused40. Ces observations comparent les candidats figés ; un nouveau réglage à partir de ces 40 CT nécessiterait une autre confirmation.

Pour une utilisation de filtrage rapide, packed24 est le choix conservateur : sorties identiques à la référence et latence inférieure. Pour un besoin de localisation plus précise, la configuration statique 40 coupes est préférable. Le runtime fused40 réduit la mémoire allouée avec des résultats très proches, mais la fusion modifie légèrement les sorties et demande une validation de déploiement. La cascade 24/40 ne respecte pas sa promesse de vitesse en confirmation, et le passage à 26 coupes ne généralise pas son gain de réglage. Le suivi 24 apporte surtout un petit gain d’AP50. 32 coupes constitue une étape intermédiaire. Les variantes 40 coupes progressent en AP, mais leur F1 couverture est légèrement inférieur et elles produisent davantage de boîtes sur masques source vides. On retient donc deux profils, pas une amélioration uniforme des trois tâches.

Les deux variantes 40 ont un intervalle bootstrap apparié positif pour le gain d’AP50 contre la référence. La différence de couverture reste incertaine ; le F1 HU est identique. Un contrôle des faux positifs hors champ et des volumes avec masque vide, ainsi qu’un entraînement à densité variable des têtes de couverture, sont les prochaines pistes prioritaires.

Les corruptions sont simulées, la couverture décrit la portion de masque connue conservée. Le modèle ne prouve pas l’intégrité anatomique des CT natifs ni la présence réelle d’artefacts cliniques. Une boîte par organe limite aussi la comparaison avec des détecteurs multi-instances. L’AP50 mesure une localisation grossière ; AP75 est plus exigeante. Les différences de coût incluent le matériel, les implémentations et les caches. Le score combiné facilite les décisions de budget, il ne remplace pas l’examen des trois tâches et du coût.

Les deux figures agrégées et le rapport HTML autonome sont générés par la commande de rapport ci-dessous, hors dépôt.

## Reproduction

```bash
p=../prjiav-local
r=$p/joint-research
o=$p/fast-filter-v1
d=$p/external/datasets/dense-matched
base=$o/transfer-n/weights/best.pt
joint=$o/joint-v3-final/joint.pt
python -m scripts.research_sampling "$p/dense-cohort" "$d/partitions.json" "$base" "$joint" "$r/sampling"
python -m scripts.research_policy "$r/sampling" "$r/policy"
python -m scripts.research_architecture "$p/dense-cohort" "$d/partitions.json" "$base" "$joint" "$r/architecture" --subjects 64 --count 24 --epochs 4 --seed 2032
python -m scripts.research_speed "$p/dense-cohort" "$d/partitions.json" "$base" "$joint" "$r/speed-gpu" --device cuda --repeats 2
python -m prjiav.stage_zip ../Totalsegmentator_dataset_v300.zip "$r/confirmation" --train 0 --val 40 --seed 2035 --exclude-manifest "$p/dense-cohort/manifest.json" --exclude-manifest "$p/pilot-cohort/manifest.json" --exclude-manifest "$p/hu-extra-holdout/manifest.json" --exclude-manifest "$o/joint-confirmation/manifest.json"
python -m scripts.research_freeze "$r" "$base" "$joint" "$r/protocol.json"
python -m scripts.research_confirmation "$r/confirmation" "$base" "$r/protocol.json" "$r/confirmed"
python -m scripts.research_inference "$SCAN" "$base" "$joint" "$r/protocol.json" --candidate packed24
python -m scripts.report_research "$r" ../Rapport_PRJIAV/filtre_yolo/recherche
python -m unittest discover -s tests -v
```

SHA256 manifeste confirmation : `94de8ba13bfb81df56a29326ccc25505da1ea8b6f832cd69c10ed8f0ff8884bc`.

SHA256 checkpoint v3 : `d953609c5c28c2dfc8074fc8afc7e0510f61430d041b2912317f49b91722c780`.

SHA256 protocole figé : `55c64753530e609e57052c616d511958adcbaf1f96474f8de92d66275c80f9f2`.

Environnement : Python 3.12.10, PyTorch 2.9.1+cu128, CUDA 12.8 (build PyTorch), Ultralytics 8.3.228, NumPy 2.5.4, nibabel 5.5.0, OpenCV 5.1.0.95. Les données, prédictions par cas, poids, logs et caches restent hors Git. Le code est portable vers une installation CUDA ou Apptainer compatible sur Juliet ; les temps sont ceux de la RTX 5080.

Références : [TotalSegmentator v3](https://zenodo.org/records/22688904), [Wasserthal et al., 2023](https://doi.org/10.1148/ryai.230024), et [code source Ultralytics](https://github.com/ultralytics/ultralytics). L’usage et la redistribution des composants Ultralytics restent soumis à leurs conditions de licence.

Campagne suivante : [amélioration ciblée de la couverture](RECHERCHE_COUVERTURE.md).
