# Amélioration ciblée de la couverture du YOLO multitâche

## Enjeu

Le modèle à 40 coupes est performant en localisation mais la classe « partiel » reste difficile. On cherche à améliorer la couverture sans réentraîner le détecteur ou la tête HU. On conserve les 40 coupes de 320 × 320, le seuil de confiance 0,1, la reconstruction 3D sans saut autorisé, la fenêtre et les caractéristiques HU natives. Le modèle de référence packed40 compte 2 617 268 paramètres. Les sorties de localisation et HU doivent rester identiques dans les variantes à précision inchangée.

## Protocole

Données TotalSegmentator v3.0.0, archive officielle MD5 `0728beea76475e92cdb3160e228265d1`. On utilise les partitions de développement déjà fixées, 128 CT train avec graine 2032 et 25 CT de réglage. Les 30 puis 40 CT des confirmations antérieures et le test officiel sont exclus. 60 CT de confirmation supplémentaires sont prélevés hors test officiel, graine 2036, avant sélection. Les identifiants de sujets et SHA256 NIfTI décompressés ne se recouvrent pas avec les cinq manifestes exclus (dense, pilote, HU, confirmation 30 et confirmation 40). Les 60 empreintes sont distinctes. Aucun identifiant patient disponible ; l’indépendance au niveau patient ne peut pas être démontrée.

Extraction des caractéristiques sur 767 situations train et 175 situations tune, en 93.4 et 34.5 secondes. Les exemples train comprennent les originaux, des troncatures axiales à 25/40 %, 55 %, bilatérales, et jusqu’à deux coupes guidées par la masse des masques pour augmenter la classe partielle. Les masques servent à créer les cibles et les variantes train. Ils ne sont jamais fournis au modèle. Supports d’entraînement connu : 1382 couverts, 1199 partiels et 487 hors champ simulés.

Réglage et confirmation standard utilisent les originaux, deux troncatures et quatre corruptions HU. Les troncatures retirent réellement les coupes, puis les coupes restantes sont échantillonnées sur 40 positions. La couverture estime la part du masque source conservée. Le masque vide d’origine est indéterminé, exclu des métriques de couverture. Les AP3D utilisent uniquement les originaux, les F1 couverture les originaux et troncatures, les F1 HU les originaux et corruptions. Trois troncatures supplémentaires pour la confirmation de robustesse, retrait de 15 % inférieur/supérieur et 60 % inférieur, sont évaluées séparément. Aucune de leurs métriques n’est utilisée pour régler les candidats.

## Piste A – réentraîner uniquement la tête existante

La tête reçoit, par organe, 42 valeurs issues des caractéristiques visuelles partagées (32) et des indices anatomiques (10). Elle applique une couche dense 42→32, SiLU, puis dense 32→3. Ses 1 475 paramètres sont les seuls optimisés. Les 42 valeurs sont mises en cache après un vrai forward CUDA à 40 coupes. Le réentraînement CPU teste l’entropie croisée, sa version pondérée, focal (γ=1,5), Dice + CE, une perte ordinale séparant hors champ puis partiel, et une régularisation par distillation. La variante distillée combine CE pondérée et 0,35 × T² × KL avec T=2 entre les distributions du modèle initial et de la tête entraînée. C’est une adaptation de la distillation pour conserver les connaissances initiales, pas une compression enseignant-élève. Références primaires [Hinton et al.](https://arxiv.org/abs/1503.02531), [Lin et al.](https://openaccess.thecvf.com/content_ICCV_2017/papers/Lin_Focal_Loss_for_ICCV_2017_paper.pdf), [Cao et al.](https://arxiv.org/abs/1901.07884) pour les approches focal et ordinales.

Budget maximal 80 époques, AdamW, taux 0.001, lots de 128 exemples organe, graine 2032. Époque choisie sur macro F1 puis F1 partiel. Le replay CPU FP16 de la tête d’origine est identique aux logits CUDA mis en cache sur les 175 situations de réglage. Aucun autre tenseur du checkpoint n’a changé.

| Fonction de perte | Époque retenue | F1 macro | Couvert | Partiel | Hors champ |
|---|---:|---:|---:|---:|---:|
| ce | 0 | 0,851 | 0,905 | 0,741 | 0,906 |
| weighted | 0 | 0,851 | 0,905 | 0,741 | 0,906 |
| focal | 0 | 0,851 | 0,905 | 0,741 | 0,906 |
| dice | 0 | 0,851 | 0,905 | 0,741 | 0,906 |
| ordinal | 0 | 0,851 | 0,905 | 0,741 | 0,906 |
| distill | 15 | 0,911 | 0,945 | 0,821 | 0,968 |


## Piste B – géométrie des détections sans nouveau CNN

On construit des caractéristiques à partir des boîtes par coupe déjà disponibles : confiance, surface, profil axial, surface relative aux extrémités, marge par rapport aux faces, étendue de la boîte 3D, identité de l’organe et logits des autres organes. On teste des corrections directes ou résiduelles et des MLP à huit ou seize unités. Les poids sont ajustés sur les mêmes 128 CT, avec normalisation apprise sur train. Les variantes utilisent les 25 CT pour sélectionner l’époque. La correction est exécutée sur CPU, sans passage supplémentaire du détecteur.

| Modèle | Paramètres ajoutés | F1 macro tune | Partiel | Coût CPU p50 (ms) |
|---|---:|---:|---:|---:|
| calibration | 24 | 0,836 | 0,697 | 0,026 |
| calibration_balanced | 24 | 0,823 | 0,688 | 0,027 |
| geometry_linear | 123 | 0,874 | 0,767 | 0,249 |
| geometry_residual | 123 | 0,860 | 0,752 | 0,252 |
| geometry_mlp8 | 355 | 0,864 | 0,750 | 0,330 |
| geometry_mlp16 | 707 | 0,876 | 0,771 | 0,258 |
| geometry_direct8 | 355 | 0,852 | 0,714 | 0,318 |

## Piste C – calibration et logique à seuils

On compare ajustements des logits, seuils ordinaux par classe et par organe, et règle légère combinant présence et incertitude. Validation croisée groupée par sujet, cinq plis sur les 25 CT. L’identité reste préférable ; la calibration réglée sur tous les CT semble parfois meilleure mais ne généralise pas aux plis tenus à l’écart. Cette piste est rejetée. Voir aussi la référence primaire [Guo et al., 2017](https://proceedings.mlr.press/v70/guo17a.html) pour la calibration des réseaux.

| Méthode | F1 hors pli | F1 réglage complet | Temps CPU (µs) |
|---|---:|---:|---:|
| identity | 0,851 | 0,851 | 0,761 |
| global_bias | 0,794 | 0,851 | 2,287 |
| ordinal | 0,794 | 0,851 | 6,599 |
| outside_first | 0,794 | 0,851 | 6,524 |
| organ_bias | 0,784 | 0,859 | 2,398 |
| uncertain_partial | 0,827 | 0,852 | 16,324 |

## Piste D – combinaison et mémoire

On teste la moyenne probabiliste des deux familles avec poids tête de 0,25/0,50/0,75 sur le réglage. Meilleur mélange figé : 0.75 pour distillation et complément pour geometry_mlp16. Ce candidat augmente légèrement les paramètres car il conserve une seconde tête. On teste aussi la fusion Conv/BN, le stockage FP16 et channels-last sur la tête distillée. Les critères de non-infériorité de réglage sont fixés avant confirmation : perte AP50/AP75 ≤ 0,015, HU ≤ 0,005, couverture ≤ 0,01 et pic mémoire inférieur.

| Précision, 25 CT | AP50 | AP75 | F1 couverture | F1 HU | p50 ms | Pic Mio |
|---|---:|---:|---:|---:|---:|---:|
| packed | 0,930 | 0,739 | 0,911 | 0,984 | 68,540 | 222,402 |
| fused_fast | 0,930 | 0,739 | 0,911 | 0,984 | 65,891 | 193,724 |

## Confirmation indépendante

60 CT, GPU NVIDIA GeForce RTX 5080, PyTorch 2.9.1+cu128. 36 CT contiennent au moins un organe cible avec masque non vide, supports AP [36, 28, 28, 32] pour foie, rein gauche, rein droit et rate. Les 24 autres CT restent utiles pour HU et temps. On rapporte tous les candidats figés. Latence de traitement après lecture inclut préparation native, HU, GPU, NMS, reconstruction et éventuelle tête supplémentaire. Le temps total comprend le décodage NIfTI. Modèle chargé avant mesure, premier CT exclu, pic mémoire allouée par PyTorch avec chaque modèle isolé.

| Candidat | AP50 | AP75 | F1 couverture | F1 HU | F1 stress | p50 traitement ms | p95 ms | p50 total ms | Pic Mio | Paramètres |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| reference40 | 0,850 | 0,721 | 0,772 | 0,987 | 0,459 | 39,957 | 76,923 | 108,580 | 222,402 | 2617268 |
| distill40 | 0,850 | 0,721 | 0,820 | 0,987 | 0,720 | 44,430 | 80,113 | 119,717 | 222,402 | 2617268 |
| geometry_linear | 0,850 | 0,721 | 0,744 | 0,987 | 0,838 | 43,925 | 76,556 | 115,819 | 222,402 | 2617391 |
| geometry_mlp16 | 0,850 | 0,721 | 0,738 | 0,987 | 0,807 | 41,571 | 77,405 | 99,157 | 222,402 | 2617975 |
| blend40 | 0,850 | 0,721 | 0,799 | 0,987 | 0,808 | 43,337 | 81,272 | 115,092 | 222,410 | 2619450 |
| distill40_fused | 0,850 | 0,721 | 0,816 | 0,987 | 0,720 | 38,748 | 62,409 | 110,750 | 193,724 | 2609580 |

### Latence intercalée, deux répétitions par CT

On charge chaque CT une seule fois puis on exécute tous les candidats dans un ordre aléatoire différent par répétition (graine 2038). Le premier CT est exclu. Les modèles sont résidents simultanément ; cette mesure compare le coût de traitement sans effet de lecture ou d’ordre fixe, tandis que le pic VRAM ci-dessus reste mesuré avec un seul modèle isolé.

| Candidat | p50 ms | p95 ms | Δ médian apparié vs référence (ms) |
|---|---:|---:|---:|
| reference40 | 39,390 | 62,434 | 0,000 |
| distill40 | 38,844 | 64,870 | 0,344 |
| geometry_linear | 39,504 | 66,578 | 0,252 |
| geometry_mlp16 | 39,961 | 64,311 | 0,402 |
| blend40 | 39,684 | 63,887 | 0,573 |
| distill40_fused | 37,503 | 67,086 | -2,456 |


| Candidat | Couvert | Partiel | Hors champ | F1 macro |
|---|---:|---:|---:|---:|
| reference40 | 0,876 | 0,583 | 0,857 | 0,772 |
| distill40 | 0,906 | 0,661 | 0,892 | 0,820 |
| geometry_linear | 0,813 | 0,549 | 0,870 | 0,744 |
| geometry_mlp16 | 0,809 | 0,542 | 0,864 | 0,738 |
| blend40 | 0,881 | 0,625 | 0,892 | 0,799 |
| distill40_fused | 0,904 | 0,650 | 0,892 | 0,816 |


### Robustesse à des troncatures supplémentaires

| Candidat | Retrait inférieur 15 % | Retrait supérieur 15 % | Retrait inférieur 60 % | Macro combiné |
|---|---:|---:|---:|---:|
| reference40 | 0,279 | 0,760 | 0,218 | 0,459 |
| distill40 | 0,538 | 0,806 | 0,522 | 0,720 |
| geometry_linear | 0,768 | 0,689 | 0,801 | 0,838 |
| geometry_mlp16 | 0,750 | 0,654 | 0,749 | 0,807 |
| blend40 | 0,719 | 0,755 | 0,682 | 0,808 |
| distill40_fused | 0,538 | 0,806 | 0,522 | 0,720 |


### Contrôle de conservation des sorties

Égalité exacte évaluée sur chaque situation standard et stress, avant filtrage des boîtes par couverture. Une variation FP16 fusionnée peut modifier légèrement les coordonnées ; seuls les bras packed permettent une garantie d’identité stricte. Les AP du tableau portent sur les boîtes brutes afin d’isoler la localisation.

| Candidat | Détections exactes | Logits HU exacts | Classes HU exactes |
|---|---:|---:|---:|
| reference40 | 600/600 | 600/600 | 600/600 |
| distill40 | 600/600 | 600/600 | 600/600 |
| geometry_linear | 600/600 | 600/600 | 600/600 |
| geometry_mlp16 | 600/600 | 600/600 | 600/600 |
| blend40 | 600/600 | 600/600 | 600/600 |
| distill40_fused | 26/600 | 219/600 | 600/600 |

### Intervalles bootstrap appariés

500 tirages par sujet, graines 2034 et 2037. Intervalles exploratoires à 95 %, sans correction de multiplicité. Un intervalle contenant zéro ne démontre pas de différence.

| Candidat | Δ F1 couverture [IC95] | Δ F1 stress [IC95] | Δ AP50 [IC95] | Δ F1 HU [IC95] |
|---|---|---|---|---|
| distill40 | 0,048 [0,006 ; 0,090] | 0,260 [0,177 ; 0,357] | 0,000 [0,000 ; 0,000] | 0,000 [0,000 ; 0,000] |
| geometry_linear | -0,028 [-0,112 ; 0,036] | 0,379 [0,267 ; 0,496] | 0,000 [0,000 ; 0,000] | 0,000 [0,000 ; 0,000] |
| geometry_mlp16 | -0,033 [-0,112 ; 0,029] | 0,347 [0,248 ; 0,461] | 0,000 [0,000 ; 0,000] | 0,000 [0,000 ; 0,000] |
| blend40 | 0,028 [-0,044 ; 0,085] | 0,349 [0,240 ; 0,467] | 0,000 [0,000 ; 0,000] | 0,000 [0,000 ; 0,000] |
| distill40_fused | 0,044 [0,004 ; 0,084] | 0,260 [0,177 ; 0,357] | 0,000 [0,000 ; 0,000] | 0,000 [0,000 ; 0,000] |

### Analyse des erreurs et des organes

| Candidat | F1 foie | F1 rein gauche | F1 rein droit | F1 rate | Boîtes hors champ brutes | Après filtre | Boîtes visibles conservées |
|---|---:|---:|---:|---:|---:|---:|---:|
| reference40 | 0,744 | 0,796 | 0,747 | 0,790 | 10/59 | 2 | 299/313 |
| distill40 | 0,783 | 0,859 | 0,828 | 0,801 | 10/59 | 1 | 300/313 |
| geometry_linear | 0,683 | 0,851 | 0,760 | 0,701 | 10/59 | 2 | 298/313 |
| geometry_mlp16 | 0,693 | 0,847 | 0,723 | 0,697 | 10/59 | 2 | 297/313 |
| blend40 | 0,762 | 0,873 | 0,828 | 0,740 | 10/59 | 1 | 300/313 |
| distill40_fused | 0,783 | 0,859 | 0,810 | 0,801 | 10/59 | 1 | 300/313 |

### Exemples visuels

Trois cas sélectionnés après évaluation pour illustrer une correction, une erreur résiduelle et un avantage de la géométrie. Les rectangles proviennent des boîtes déjà évaluées ; les images sont tirées directement des volumes tronqués. Les exemples sont illustratifs, pas une estimation de fréquence.


## Bilan

Le meilleur F1 standard observé correspond à distill40 (0,820), le meilleur sur les troncatures supplémentaires à geometry_linear (0,838). La tête distillée modifie quatre tenseurs seulement et conserve la taille du modèle. La version fusionnée réduit la mémoire allouée mais les différences numériques de localisation et de qualité doivent être considérées séparément. On compare donc les profils selon les critères de couverture, AP, HU et coût.

Les 372 situations organe connues du protocole standard comprennent 258 couvertes, 55 partielles, 59 hors champ. Les 372 situations connues du stress comprennent 216 couvertes, 76 partielles et 80 hors champ. Ces supports expliquent pourquoi la macro F1 par variante dépend aussi de la fréquence des classes.

La configuration distill40 est le choix principal pour conserver strictement la localisation et les sorties HU dans le protocole standard. Son gain macro est confirmé par l’intervalle bootstrap apparié ; le F1 partiel progresse aussi. La version distill40_fused constitue le profil de faible mémoire : mêmes AP et classes HU sur cette cohorte, mais une légère modification numérique des boîtes et logits. Les corrections géométriques résistent fortement aux retraits supplémentaires, notamment du côté inférieur, alors que leur F1 standard baisse. Le mélange est un compromis pour divers types de troncatures, mais son gain standard reste incertain. Aucun réentraînement du détecteur n’a été nécessaire.

La couverture reste une estimation de la fraction de masque connue conservée en simulation. Un masque vide d’origine ne permet pas de trancher entre organe absent, hors champ et annotation manquante. Les corruptions HU sont simulées, pas des défauts cliniques annotés. Un modèle à boîte 3D unique par organe et des troncatures axiales uniquement limitent les conclusions. Les résultats des 60 CT sont destinés à la confirmation : tout nouveau réglage à partir de ces observations nécessiterait de nouveaux sujets. Les 109 CT de test officiel restent intacts.

Les figures, exemples de CT et le rapport HTML autonome sont générés localement par la commande de rapport ci-dessous. Les images CT et sorties détaillées restent hors dépôt.

## Reproduction

```bash
p=../prjiav-local
r=$p/coverage-research
o=$p/fast-filter-v1
d=$p/external/datasets/dense-matched
base=$o/transfer-n/weights/best.pt
joint=$o/joint-v3-final/joint.pt
python -m scripts.coverage_head_cache "$p/dense-cohort" "$d/partitions.json" "$base" "$joint" "$r/head-cache" --subjects 128
python -m scripts.train_coverage_head "$r/head-cache" "$joint" "$r/head-train" --epochs 80 --lr .001
python -m scripts.coverage_geometry "$r/head-cache/train.jsonl.gz" "$r/head-cache/tune.jsonl.gz" "$d/partitions.json" "$r/geometry" --seed 2032
python -m scripts.coverage_calibration "$p/joint-research/sampling" "$r/calibration-expanded"
python -m scripts.coverage_precision "$p/dense-cohort" "$d/partitions.json" "$base" "$joint" "$r/head-train/distill.pt" "$r/precision"
python -m prjiav.stage_zip ../Totalsegmentator_dataset_v300.zip "$r/confirmation" --train 0 --val 60 --seed 2036 --exclude-manifest "$p/dense-cohort/manifest.json" --exclude-manifest "$p/pilot-cohort/manifest.json" --exclude-manifest "$p/hu-extra-holdout/manifest.json" --exclude-manifest "$o/joint-confirmation/manifest.json" --exclude-manifest "$p/joint-research/confirmation/manifest.json"
python -m scripts.coverage_freeze "$r" "$base" "$joint" "$r/protocol.json"
python -m scripts.coverage_confirmation "$r/confirmation" "$base" "$joint" "$r/protocol.json" "$r/confirmed"
python -m scripts.coverage_latency "$r/confirmation" "$base" "$joint" "$r/protocol.json" "$r/latency.json" --repeats 2
python -m scripts.coverage_inference "$SCAN" "$base" "$joint" "$r/protocol.json" --candidate distill40
python -m scripts.report_coverage "$r" ../Rapport_PRJIAV/filtre_yolo/couverture
python -m unittest discover -s tests -v
```

SHA256 manifeste : `7e5e773d612d88fc2a6ff347415eccf3f2fd1f3130c5a589d29956a99f03c304`.

SHA256 protocole : `31e45d41e3ff2ac1ca8518be825c783ece3dfd68e38c5aafe141857645a986b2`.

SHA256 checkpoint initial : `d953609c5c28c2dfc8074fc8afc7e0510f61430d041b2912317f49b91722c780`.

Environnement : Python 3.12.10, PyTorch 2.9.1+cu128, Ultralytics 8.3.228, NumPy 2.5.4, nibabel 5.5.0, OpenCV 5.1.0.95. Scans, poids, logs et sorties par cas restent hors Git. Source [TotalSegmentator v3](https://zenodo.org/records/22688904).

Campagne suivante : [objectif 90 % de couverture, 100 CT réservés](RECHERCHE_COUVERTURE_V2.md).
