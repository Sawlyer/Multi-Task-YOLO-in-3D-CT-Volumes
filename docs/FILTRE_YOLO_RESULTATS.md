# Résultats du filtre YOLO rapide

## Choix de la méthode

Le meilleur compromis doit tenir compte de la précision de la boîte, du temps par volume et du coût complet du contrôle. On reprend les trois poids réellement entraînés par l'équipe précédente sur [AMOS22](https://arxiv.org/abs/2206.08023), puis on mesure leur transfert sur TotalSegmentator. Les poids Nano, Medium et XLarge ont respectivement 2 592 960, 20 065 344 et 56 892 256 paramètres. Les poids ne sont pas redistribués.

Sur les 25 CT de réglage, les conventions XY testées changent fortement le résultat. Nano à 320 pixels et 24 coupes obtient 0,024, 0,058 et 0,737 mAP50 avec les trois orientations étudiées. L'inversion des deux axes de l'image brute est retenue et sa transformation inverse est appliquée aux boîtes. Les essais suivants fixent cette convention. On choisit le point rapide Nano qui dépasse 0,70 de mAP50 en réglage et le point de précision à 48 coupes.

| Transfert direct, 60 CT exploratoires | mAP50 3D | mAP75 3D |
|---|---:|---:|
| Nano, 24 coupes | 0,814 | 0,436 |
| Nano, 48 coupes | 0,858 | 0,669 |
| Medium, 24 coupes | 0,840 | 0,456 |
| XLarge, 24 coupes | 0,830 | 0,429 |

Ce résultat dépasse les essais YOLO entraînés depuis une initialisation aléatoire du début du projet. Les poids d'AMOS tirent parti d'une supervision externe. Les références 3D précédentes restent utiles : sur le même groupe de 60 CT, la référence dense linéaire 96³ entraînée sur 256 CT atteint 0,722 mAP50, le linéaire 128³ 0,774, RadYOLO 0,508, MedYOLO 0,205 et nnU-Net 0,363. Les budgets et la préformation diffèrent.

## Affinage et comparaison 2D/2,5D

Les trois entraînements utilisent les mêmes 256 CT d'entraînement, 25 de réglage et 60 réservés, 8 époques, batch 16 et 320 pixels. Pour l'entrée 2,5D, les trois canaux contiennent les coupes natives précédente, centrale et suivante au lieu de trois copies de la même coupe. Le chargement du modèle AMOS et l'adaptation à quatre classes transférèrent 493/499 éléments de poids et buffers.

| Nano, 8 époques | mAP50 à 24 coupes | mAP50 à 48 coupes | mAP75 à 48 coupes |
|---|---:|---:|---:|
| Affinage 2D | 0,837 | 0,875 | 0,705 |
| Initialisation aléatoire 2D | 0,771 | 0,852 | 0,611 |
| Affinage 2,5D | 0,828 | 0,876 | 0,631 |

Le transfert 2D améliore le score par rapport à l'initialisation aléatoire à budget égal. On ne constate pas de gain clair du 2,5D par rapport au 2D sur cette expérimentation. Les 60 cas restent exploratoires et une seule graine a été exécutée.

## Test officiel du filtre rapide

Le protocole a été publié au commit `4b1c935` avant les scores. Nano AMOS, 320 pixels, 24 coupes, seuil 0,30, un trou toléré entre coupes. Les têtes auxiliaires gelées ont été entraînées sur 96 CT puis sélectionnées sur les 25 de réglage. Le contrôle réutilise l'audit des 1 939 CT et conserve les 109 test officiels sans exposition locale. L'éventuelle redondance de la base AMOS avec TotalSegmentator n'a pas pu être mesurée.

| Modèle sur les 109 CT | mAP25 | mAP50 | mAP75 |
|---|---:|---:|---:|
| YOLO Nano 24, localisation brute | 0,878 | 0,805 | 0,514 |
| YOLO Nano 24, filtre des têtes partagées | 0,870 | 0,801 | 0,511 |
| Dense linéaire 96³ | 0,909 | 0,819 | 0,363 |
| Dense linéaire 128³ | 0,927 | 0,836 | 0,488 |
| Dense Lanczos 128³ | 0,925 | 0,8695 | 0,522 |

L'intervalle de confiance bootstrap 95 % de la mAP50 brute YOLO est [0,727, 0,876]. Les AP50 sont 0,808 pour le foie, 0,781 pour le rein gauche, 0,784 pour le rein droit et 0,848 pour la rate. Les supports sont 83, 78, 73 et 78 masques renseignés. Les masques source vides ne sont pas considérés comme absence anatomique confirmée.

## Couverture et qualité

Les troncatures sont générées avant l'inférence sur les CT natifs. Sur le test officiel, le détecteur émet 3 boîtes pour 201 masques entièrement retirés. La règle géométrique de couverture obtient un F1 macro 0,790 si une absence de détection est comptée comme proxy hors champ dans la simulation. La tête partagée obtient 0,685 et ne réduit pas ces trois fausses boîtes. Dans la CLI d'utilisation, une absence de détection est renvoyée comme indéterminée.

Sur les défauts HU globaux simulés du test officiel, le classificateur spécialisé obtient 0,993 de F1 macro, contre 0,852 pour la tête HU conjointe à backbone gelé. Cela favorise le petit classificateur spécialisé sur les intensités natives. Le réseau HU global a 6 197 paramètres.

Le contrôle spatial réutilise la même architecture légère sur huit zones axiales. Après calibration sur les 25 CT, on le compare à des zones chevauchantes. Voici les scores de perturbations décalées par rapport aux limites des zones, sur 60 CT exploratoires.

| Fraction axiale corrompue | HU global | 8 zones | 15 zones chevauchantes |
|---|---:|---:|---:|
| 6,25 % | 0,067 | 0,433 | 0,483 |
| 12,5 % | 0,073 | 0,733 | 0,828 |
| 25 % | 0,141 | 0,928 | 0,921 |

Les F1 sont calculés sur cinq classes équilibrées, avec les paramètres des simulations de stress. Le contrôle spatial reste sensible à la taille et à la position du défaut, particulièrement à l'écrêtage partiel. Sur 60 CT déjà décodés, les médianes de traitement HU sont 3,70 ms pour le global, 4,30 ms pour huit zones et 6,77 ms pour quinze fenêtres chevauchantes, sur CPU à deux threads. Chaque variante utilise 6 197 paramètres.

## Entraînement commun des trois tâches

On part de Nano affiné à quatre classes. Les dix premiers modules du backbone sont gelés. Les couches suivantes, le neck et la tête de détection sont entraînés avec les deux têtes auxiliaires par un backward commun. L'architecture combine les douze coupes natif rééchantillonnées sur des images carrées de 320 pixels et des caractéristiques HU natives. Les boîtes cibles par coupe et les labels de couverture proviennent des masques du scanner recadré. Le premier pilote utilise trois époques ; le second utilise huit époques, une pondération des classes, des indices axiaux dérivés des logits de détection et l'initialisation HU à partir du classificateur spécialisé. On entraîne chaque comparateur détection seule sur les mêmes cas et au même budget.

| Modèle, 64 train / 25 réglage / 60 réservés | mAP50 | mAP75 | F1 couverture | F1 HU |
|---|---:|---:|---:|---:|
| Détection seule, 3 époques | 0,638 | 0,153 | — | — |
| Multitâche, 3 époques | 0,637 | 0,153 | 0,242 | 0,390 |
| Détection seule, 8 époques | 0,623 | 0,157 | — | — |
| Multitâche, 8 époques | 0,652 | 0,143 | 0,740 | 0,977 |

Le pic de mémoire PyTorch à l'entraînement du second pilote est de 272 Mio en détection seule et 288 Mio dans la version conjointe. La localisation à IoU 0,50 progresse de 0,029 dans le comparatif de huit époques, tandis que le score à IoU 0,75 baisse. L'amélioration des tâches auxiliaires entre les deux pilotes est importante. Ce résultat valide la faisabilité d'un entraînement YOLO conjoint. Il reste exploratoire, à 12 coupes, avec un budget réduit et une seule graine. Le modèle rapide de transfert à 24 coupes reste plus précis pour la localisation. Les paramètres et checkpoints des premières expériences restent conservés.

## Coût du filtre complet

On mesure les étapes sur les mêmes 60 CT exploratoires avec les modèles déjà chargés sur RTX 5080. Une série mesure les allocations mémoire avec un seul modèle chargé. Une seconde mesure les temps appariés avec le CT chargé une fois et l'ordre des modèles aléatoire. La lecture/décompression est incluse dans le total, le temps de préparation, le forward, la conversion en boîte et le contrôle HU sont inclus dans le traitement.

| Pipeline | Traitement apparié médian | Total apparié médian | Pic GPU seul |
|---|---:|---:|---:|
| Nano AMOS 24 coupes, règle, HU global | 50,3 ms | 212,1 ms | 72 Mio |
| Nano AMOS 48 coupes, règle, HU global | 96,8 ms | 271,7 ms | 72 Mio |
| Nano affiné 24 coupes, règle, HU global | 49,2 ms | 217,7 ms | — |
| Dense linéaire 96³, HU global | 55,9 ms | 213,3 ms | 84 Mio |
| Dense linéaire 128³, HU global | 94,3 ms | 250,6 ms | 148 Mio |
| YOLO conjoint 12 coupes, 8 époques | 25,2 ms | 177,4 ms | — |

Le décodage NIfTI prend 148 ms en médiane dans la mesure appariée. Le gain de traitement du Nano 24 face au dense 96³ est donc modeste en temps total. Le Nano 24 offre une meilleure précision des boîtes à IoU 0,75 dans les protocoles officiels et un pic GPU plus faible. Par rapport au dense 128³, son traitement est presque deux fois plus rapide. Le modèle conjoint 12 coupes est encore plus rapide, avec une précision de localisation moindre. Les pics manquants correspondent aux modèles seulement évalués dans le chronométrage apparié avec modèles résidents. Les P95 varient sensiblement avec la lecture des volumes et sont conservés dans le résultat local.

Sur CPU, le Nano 24 avec règle et HU global prend 272 ms par volume en médiane, sur 12 CT et 8 threads observés. Le contrôle par 15 fenêtres HU chevauchantes est utilisable avec la même localisation et ajoute environ 3 ms au classificateur HU global sur un CT décodé. Le coût total avec cette combinaison reste à mesurer directement.

**Choix pratique.** Nano AMOS à 24 coupes est le filtre de référence évalué sur l'officiel. L'affinage 2D à 24 coupes est un candidat prometteur sur les 60 exploratoires. Les variantes 48 coupes et les têtes conjointes matérialisent d'autres compromis. La CLI accepte le contrôle HU global ou spatial. Les masques incomplets et les défauts HU sont évalués sur simulations, et la prise en charge DICOM classique est vérifiée sur des fixtures.
