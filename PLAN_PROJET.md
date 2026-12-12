# PRJIAV — Plan d’exécution pour une IA

## Mission

Construire un pipeline de recherche reproductible pour localiser des organes dans des CT, estimer leur complétude et repérer des erreurs de conversion d’intensité. Comparer une approche YOLO 2.5D et une approche 3D. Livrer aussi un outil léger d’audit des données, utilisable indépendamment de l’entraînement.

Lis `AGENTS.md` et `WORKFLOW.md`, puis le PDF de cadrage et `info.txt` dans le dossier parent. Le PDF fixe les livrables et le mail oriente le démarrage. Les notes sur le fémur servent de pistes. Examine le dépôt et l’état réel de Juliet. Exécute les étapes dans l’ordre et consigne les résultats et les obstacles avec les commandes permettant de les reproduire. Continue les travaux indépendants si une décision scientifique reste ouverte.

## 0. Exploiter le chat de recherche

Lis [projet_recherche_yolo_ct_chat.md](../projet_recherche_yolo_ct_chat.md) avant de choisir les modèles de référence ou de figer le protocole. Repère les architectures 2.5D et 3D proposées, les méthodes de simulation de troncatures et d’erreurs HU, ainsi que les pièges de normalisation et les idées de benchmark. Retiens ce qui répond au cadrage et consigne brièvement les choix et leurs raisons.

Traite le document comme une source d’hypothèses. Vérifie les articles et dépôts d’origine avant de citer un résultat, de reprendre une métrique ou d’intégrer une architecture. Vérifie notamment si un défaut simulé reste visible après le prétraitement. Les pistes exploratoires, comme la prédiction du pourcentage d’organe visible, peuvent attendre le premier audit et une discussion avec Sébastien.

## 1. Auditer les données

- Utiliser TotalSegmentator v3.0.0, Zenodo 22688904, dans le répertoire `ready` sur Juliet. Commencer sur des sujets publiés. Vérifier le marqueur global avant de figer la cohorte complète. Documenter provenance, licence et checksum.
- Produire un inventaire des CT, masques et métadonnées. Sur quelques cas, relever dimensions, espacement, orientation, affine, mise à l’échelle et quantiles d’intensité. Vérifier CT et masques dans le même repère. Générer des coupes orthogonales avec contours et histogrammes. Comparer les distributions sans déduire d’un histogramme seul que les HU sont correctes.
- Versionner le manifeste de séparation ou sa recette. Grouper par patient quand l’identifiant le permet, au minimum par sujet. Détecter les doublons possibles et garder crops, coupes et corruptions dérivés dans le même groupe. Si le lien patient est indisponible, documenter cette limite.
- **Sortie attendue** — Rapport d’audit, visualisations et manifeste reproductible. Les échecs de lecture et les données manquantes sont comptés.

## 2. Construire des références simples

- Dériver les boîtes de détection des masques du foie, des deux reins et de la rate. Fixer la convention voxel et millimètre, le repère physique et les bornes. Tester les transformations avec volumes et masques artificiels.
- Pour la complétude, distinguer complet, tronqué, hors champ et indéterminé selon les preuves disponibles. Contact avec un bord ou masque vide sont des indices. Fabriquer des crops contrôlés de cas suffisamment couverts et vérifier les transformations. Traiter le fémur comme une piste pilote à confirmer avec Sébastien.
- Pour la conversion, commencer par des règles simples et des corruptions reproductibles (offset, gain, clipping, quantification). Vérifier que les taux de défaut et les familles de corruption sont documentés et que les variantes restent dans leur partition. Évaluer séparément les artefacts simulés et les défauts réels annotés s’ils sont disponibles.
- **Sortie attendue** — Générateur d’annotations et de corruptions, audit en ligne de commande et rapport des limites des labels. Faire valider le protocole de complétude et la disponibilité de cas réels avant toute conclusion scientifique.

## 3. Entraîner un premier modèle et ajouter les tâches

- Commencer par une détection 2.5D avec coupes adjacentes et prédictions ramenées au volume. Documenter la règle d’agrégation des boîtes et son effet sur les mesures. Faire d’abord tourner un petit lot et vérifier qu’un entraînement peut surapprendre quelques cas.
- Ajouter la tête de complétude par organe et la tête qualité par volume. Masquer les labels inconnus dans les pertes. Mesurer chaque tâche seule puis ensemble pour repérer les effets du partage des couches.
- Ajouter l’approche 3D, en documentant les couches adaptées, la résolution, la stratégie de patchs et le coût mémoire. Conserver les mêmes groupes de sujets et la même définition des cibles. Si le coût empêche une comparaison complète, livrer les mesures obtenues et expliciter les écarts de protocole.
- Développer d’abord le chemin NIfTI sur TotalSegmentator. Ajouter le chemin DICOM avec fixtures synthétiques ou données autorisées, et vérifier l’ordre des coupes, la géométrie et l’application unique de la mise à l’échelle. Vérifier les conditions de réutilisation d’Ultralytics avant distribution.
- **Sortie attendue** — Commandes de préparation, d’entraînement et d’inférence, configurations et scripts Slurm. Produire des résultats et journaux identifiables pour chaque exécution.

## 4. Comparer, analyser et livrer

- Figer le protocole avant le test final. Sur les mêmes cas, mesurer mAP avec seuils IoU explicités et approximation 3D éventuelle, F1 par classe et macro pour la complétude et la qualité, pic VRAM, temps d’inférence par volume et débit. Documenter le matériel, les répétitions, les budgets et les cas indéterminés. Inclure les règles simples comme référence et rapporter l’incertitude si l’effectif le permet.
- Examiner des exemples réussis et des erreurs par organe, couverture et type de dégradation. Distinguer les résultats sur données simulées et réelles. AbdomenCT-1K peut servir à une validation externe après obtention de l’accès et vérification de la compatibilité des labels.
- Livrer un README de reproduction, le pipeline PyTorch/Ultralytics, l’outil d’audit, un tableau comparatif et le rapport de limites. Archiver les configurations, versions de code et dépendances, graines, identifiants Slurm et provenance des données. Garder CT, poids et résultats volumineux hors de Git. Soumettre les calculs à Slurm avec le conteneur PyTorch déjà validé sur Juliet.

## Premier résultat à produire

Un rapport sur quelques volumes et leurs masques avec trois vues par sujet, les quantiles d’intensité, la cohérence géométrique et quelques boîtes dérivées des masques. Ce premier résultat doit permettre de choisir avec Sébastien une tâche pilote et un protocole avant d’engager les entraînements longs.
