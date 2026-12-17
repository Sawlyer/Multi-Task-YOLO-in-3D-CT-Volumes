# Protocole figé du test officiel

## Périmètre

Évaluation de la localisation 3D du foie, des deux reins et de la rate sur les 109 CT du test officiel TotalSegmentator v3.0.0. Le protocole est défini avant le calcul des métriques officielles. Il couvre le modèle dense et les ablations de résolution et de filtre. Les expériences YOLO par coupe, HU et couverture simulée restent séparées.

Le résultat principal est la mAP 3D à IoU 0,50 du dense linéaire 128³. Ce modèle avait la meilleure mAP50 des quatre variantes denses entraînées sur la même cohorte exploratoire de 256 CT avec 25 CT de réglage. Comparateurs secondaires figés avant évaluation. Les 60 cas réservés lors du développement ont servi aux décisions exploratoires puis sont exclus du test officiel.

| Variante | Seuil de composante | Rôle |
|---|---:|---|
| Linéaire 128³ | 0,50 | Principal |
| Linéaire 96³ | 0,50 | Comparateur historique à budget commun |
| Lanczos 128³ | 0,35 | Ablation du filtre à 128³ |
| Lanczos 96³ | 0,65 | Ablation du filtre à 96³ |

Seuils issus des checkpoints retenus sur les 25 CT de réglage. Le fichier [JSON](protocols/official_localization_v1.json) fixe aussi les SHA256 des quatre checkpoints et des partitions de développement. Aucun réentraînement et aucun choix de seuil sur le test. Approche habituelle du modèle dense, plus grande composante par organe, classement par score moyen de composante, aucun filtre supplémentaire de confiance. Les masques source vides ou indéterminés sont exclus de la métrique de cet organe. Les boîtes cibles viennent de la grille native.

Mesures secondaires à IoU 0,25 et 0,75, AP, rappel et IoU moyenne par organe, supports, intervalle bootstrap par sujet pour la mAP50 principale et pour la différence linéaire 128³ contre linéaire 96³. 500 tirages, graine 2027. Les autres contrastes sont descriptifs. Le temps par volume couvre le forward et la conversion en boîtes sur entrée déjà préparée. Le pic d’allocation PyTorch inclut le cache des volumes GPU.

## Contrôle des doublons avant évaluation

Le script confirme le MD5 officiel, l’inventaire et les 109 CT du test. Il inspecte chaque CT de l’archive. Vérifications d’identité sur taille et CRC ZIP, SHA256 des octets NIfTI décompressés et SHA256 des voxels HU canoniques float32 avec leur forme, séparés de l’affine. Pour le dépistage de quasi doublons, comparaison de tous les CT du test avec les autres CT et entre eux, via grille 24³ sans recalage et avec intensités bornées à [−1000, 1000] HU. Un candidat atteint une corrélation ≥0,97 et une différence absolue moyenne ≤100 HU. Un groupe identique ou un candidat suspend l’évaluation pour examen sans utiliser les prédictions ni les métriques du test. Le dépistage ne peut pas exclure deux examens du même patient avec un cadrage, une pose ou une acquisition différents.

Audit préalable sur 1 939 CT. Un seul groupe touche le test. Il relie un CT officiel du test à une copie hors test, identique au niveau NIfTI et voxel, également retrouvée par la comparaison approximative. Les deux copies étaient déjà exclues des cohortes locales d’après les manifestes des 600 CT denses, du premier pilote et du contrôle HU supplémentaire. Elles sont aussi absentes des partitions des quatre checkpoints. On conserve les 109 sujets officiels, avec une seule occurrence du doublon et aucune exposition dans le développement. Le lanceur vérifie les empreintes des manifestes et rejette tout autre candidat. Les effectifs 1 631/199 hors test correspondent à la subdivision d’inventaire avec la graine 2027, distincte de la cohorte d’entraînement figée 256/25.

```bash
p=../prjiav-local
o=$p/test-officiel-v1
archive=../Totalsegmentator_dataset_v300.zip
python -m prjiav.split_audit "$archive" "$o/split-audit.json" --workers 6
python -m prjiav.official_test "$archive" "$o/split-audit.json" docs/protocols/official_localization_v1.json "$p" "$p/external/datasets/dense-matched/partitions.json" "$o/evaluation" --workers 5
```

Le dossier d’évaluation doit être neuf. Les scans et masques du test ne sont extraits qu’une fois le contrôle passé. Les fichiers d’empreintes, prédictions et logs restent hors Git. Les quatre checkpoints proviennent des entraînements antérieurs décrits dans [la reproduction des essais](Reproduction_reunion.md).
