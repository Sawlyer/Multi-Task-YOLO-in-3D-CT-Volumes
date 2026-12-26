# Amélioration du YOLO multitâche

## Protocole

Le pilote précédent à 12 coupes obtenait 0,652 de mAP50 3D, 0,740 de F1 macro couverture et 0,977 de F1 macro HU sur les 60 CT exploratoires. On conserve son architecture, donc son nombre de paramètres, en passant à 24 coupes de 320 pixels. Le détecteur repart des poids AMOS affinés à quatre classes. Les têtes auxiliaires repartent du pilote conjoint. Les premières couches du backbone restent gelées et le neck, la détection et les têtes auxiliaires sont optimisés ensemble. La détection utilise un taux d'apprentissage de 3e-5, la couverture 8e-4 et la tête HU 1e-4. Les termes de perte ont des poids 1, 0,8 et 0,35 respectivement. L'objectif est de conserver la précision du détecteur préentraîné, d'améliorer la couverture et d'éviter une forte dégradation du classificateur HU.

On utilise 128 CT parmi les 256 sujets d'entraînement, 25 de réglage, huit époques et la graine 2032. On sélectionne le checkpoint selon la moyenne pondérée de mAP50 3D (50 %), F1 couverture (25 %) et F1 HU (25 %) sur le réglage. Le seuil de confiance et le nombre de coupes manquées tolérées sont également choisis sur ce groupe. Les corrections de logits de couverture et HU sont sélectionnées dans une petite grille sur ces mêmes 25 CT. On conserve les 60 cas historiques uniquement pour mesurer la progression exploratoire.

Le nouvel entraînement améliore la localisation et la couverture par rapport à 12 coupes, mais le contrôle HU recule sur les cas exploratoires. On compare donc six mélanges de poids sur les 25 CT de réglage, à 24 coupes. Les blocs détecteur, auxiliaires et HU ont leurs coefficients propres. Une interpolation avec le classificateur HU spécialisé conserve une contribution non nulle des caractéristiques visuelles. On retient la meilleure moyenne pondérée parmi les configurations dont les F1 couverture et HU restent à moins de 0,005 du modèle précédent réévalué avec 24 coupes. Les offsets auxiliaires sont ensuite calibrés sur le réglage. Les 30 CT de confirmation restent fermés jusqu'à la sélection finale.

Une cohorte de confirmation supplémentaire comporte 30 CT prélevés hors test officiel, à partir de la graine 2034, avant calcul des scores du nouveau modèle. Les manifestes des cohortes denses, du premier pilote et du contrôle HU supplémentaire sont exclus. Les identifiants de sujets et les SHA256 des fichiers NIfTI décompressés ne se recouvrent pas avec ces trois cohortes. Les scans visuellement audités précédemment sont également absents. L'archive locale est la même que celle auditée auparavant. Les groupes de taille et CRC identiques sont exclus par l'outil d'extraction. Ce contrôle n'établit pas l'indépendance par patient, puisqu'aucun identifiant patient n'est disponible.

Pour la confirmation, les deux checkpoints et leurs paramètres sont enregistrés dans un protocole local avant calcul des métriques. Les mêmes simulations HU et troncatures sont générées avec la même graine pour les deux modèles. Les intervalles sont calculés par bootstrap apparié de 500 tirages de sujets, avec graine 2034. Le test officiel de 109 CT n'est pas réutilisé pour choisir cette variante.

Les F1 de couverture concernent la fraction de masque source conservée et les F1 HU concernent les corruptions simulées. Les mesures de coût comprennent le décodage NIfTI et le filtre conjoint, avec préchargement du modèle, synchronisation GPU, et exclusion du premier scanner des chronométrages.

## Commandes

```bash
p=../prjiav-local
o=$p/fast-filter-v1
d=$p/external/datasets/dense-matched
python -m scripts.improve_joint_filter "$p/dense-cohort" "$d" "$o/transfer-n/weights/best.pt" "$o/joint-end-to-end-v2/joint.pt" "$o/joint-v3" --subjects 128 --epochs 8 --count 24
python -m scripts.select_joint_weights "$p/dense-cohort" "$d/partitions.json" "$o/transfer-n/weights/best.pt" "$o/joint-end-to-end-v2/joint.pt" "$o/joint-v3/joint.pt" "$p/hu-wide-2027/model.pt" "$o/joint-v3-mix"
python -m scripts.calibrate_joint_filter "$p/dense-cohort" "$d/partitions.json" "$o/transfer-n/weights/best.pt" "$o/joint-v3-mix/joint.pt" "$o/joint-v3-final"
python -m prjiav.stage_zip ../Totalsegmentator_dataset_v300.zip "$o/joint-confirmation" --train 0 --val 30 --seed 2034 --exclude-manifest "$p/dense-cohort/manifest.json" --exclude-manifest "$p/pilot-cohort/manifest.json" --exclude-manifest "$p/hu-extra-holdout/manifest.json"
python -m scripts.confirm_joint_filter "$o/joint-confirmation" "$o/transfer-n/weights/best.pt" "$o/joint-end-to-end-v2/joint.pt" "$o/joint-v3-final/joint.pt" "$o/joint-v3-confirmation-final"
python -m scripts.plot_joint_improvement ..
python -m prjiav.joint_yolo "$SCAN" "$o/transfer-n/weights/best.pt" "$o/joint-v3-final/joint.pt" --device cuda
```

Les scans, sorties détaillées, configurations locales et checkpoints restent hors Git.

## Résultats

Le checkpoint sélectionné sur le réglage est celui de la huitième époque, avec mAP50 0,835, couverture 0,829 et HU 0,984. Les six mélanges de poids ont été évalués. Le modèle réentraîné non mélangé est retenu et les offsets auxiliaires sont nuls. Le seuil de confiance est 0,40 et la reconstruction tolère deux coupes manquées. Le gain provient donc du modèle appris, du contexte augmenté et des réglages de reconstruction, sans modification de l'architecture.

| Évaluation exploratoire, 60 CT | mAP50 | mAP75 | F1 couverture | F1 HU |
|---|---:|---:|---:|---:|
| Ancien, 12 coupes | 0,652 | 0,143 | 0,740 | 0,977 |
| Ancien, 24 coupes, seuil historique | 0,826 | 0,466 | 0,775 | 0,977 |
| Nouveau, 24 coupes | 0,781 | 0,421 | 0,820 | 0,960 |

Ce contrôle montre que l'augmentation du nombre de coupes explique une partie importante du gain de localisation par rapport au pilote 12 coupes. Le réentraînement améliore surtout la couverture. Il réduit légèrement la qualité HU et dégrade l'AP par rapport à l'ancien modèle à 24 coupes, sur ces cas exploratoires. La sélection du checkpoint est cependant faite sur le réglage, sans utiliser les 30 CT nouveaux.

| Confirmation, 30 CT nouveaux | Ancien 12 coupes | Nouveau 24 coupes | Différence |
|---|---:|---:|---:|
| mAP50 3D | 0,733 | 0,811 | +0,078 |
| mAP75 3D | 0,269 | 0,568 | +0,299 |
| F1 couverture | 0,624 | 0,810 | +0,186 |
| F1 HU | 0,966 | 0,973 | +0,007 |

Intervalles bootstrap appariés à 95 % sur les différences : mAP50 [−0,047 ; +0,204], couverture [+0,085 ; +0,323], HU [−0,013 ; +0,034]. Les trois scores progressent sur cette cohorte, mais seul le gain de couverture exclut clairement zéro avec cet effectif. La précision des limites bénéficie aussi de l'échantillonnage doublé. Les organes entièrement retirés par simulation sont au nombre de 29 ; les boîtes brutes faussement émises passent de 2 à 1. Le nombre de boîtes conservées après le filtre sur les 169 organes encore visibles passe de 154 à 164.

| Ressources, confirmation | Ancien | Nouveau |
|---|---:|---:|
| Paramètres | 2 617 268 | 2 617 268 |
| Traitement médian après décodage | 25,4 ms | 38,9 ms |
| Traitement P95 | 31,6 ms | 56,6 ms |
| Temps total médian avec décodage | 90,7 ms | 105,5 ms |
| Pic GPU alloué | 97,4 Mio | 151,1 Mio |

Le nombre de paramètres reste identique et le traitement demeure inférieur à 40 ms en médiane sur la RTX 5080. La mémoire et la latence augmentent avec le nombre de coupes. Le coût inclut préparation, tête HU, tête couverture, localisation et reconstruction. La version 24 coupes est le candidat multitâche retenu pour la suite. Les contrôles anatomiques et HU restent évalués sur des simulations, pas sur des défauts cliniques annotés.

Une première exécution de confirmation a échoué à cause d'un nom de variable réutilisé dans le chronométrage. La relance utilise le même protocole JSON, dont le SHA256 est `7b494ba7ba1a5da29f52314ed1816de79d0fec06cd8e042b79d3cbec16925819`. Aucun poids ni seuil n'a changé entre les tentatives.

Campagne de recherche suivante : [compromis qualité/coût sur 40 CT indépendants](RECHERCHE_YOLO_MULTITACHE.md).
