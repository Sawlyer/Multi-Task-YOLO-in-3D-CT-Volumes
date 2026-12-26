# Filtre rapide YOLO — protocole et rendu

## Objectif

Le filtre doit fonctionner avant un traitement médical coûteux. L'objectif est de localiser les quatre organes rapidement, fournir un indicateur de couverture et vérifier les intensités natives. Le coût inclut le décodage NIfTI, la préparation des coupes, le modèle, la reconstruction des boîtes et les contrôles.

Les trois poids transmis par l'équipe précédente sont les véritables modèles YOLO11 Nano, Medium et XLarge d'AMOS22. Leurs métadonnées indiquent une résolution 640 et 50 époques. Ils sont conservés dans le stockage local autorisé, hors Git. Le ZIP a pour SHA256 `0a089b5e0a5a3e520a79e458e02e2d6f859303851fb49279c253055b7cb87673`. Les classifieurs comportent 16 classes incluant le fond. On ne garde que les quatre organes qui nous intéressent et on reconstruit en coordonnées XYZ canoniques.

La référence de préparation est le [code fourni par l'équipe précédente](https://github.com/hex9t/PRIAV/tree/6e27cd4d65b926beaa7acd5da0029f68bd8c244f). Une fenêtre abdominale [−160, 240] HU suivie d'une conversion par coupe sur huit bits reproduit la recette de leur générateur. L'orientation des données brutes AMOS n'est pas présumée. Trois conventions sont comparées sur les 25 CT de réglage, avec inversion correspondante des coordonnées de boîte. On utilise le [chargeur Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/).

## Comparaison de transfert

Les 256 CT de développement, 25 de réglage et 60 réservés sont ceux du benchmark dense. La configuration de chaque taille est choisie sur les 25 CT, en prenant la plus rapide à moins de 0,03 de mAP50 du meilleur réglage de cette taille. Le seuil des boîtes et la tolérance d'une coupe manquée sont optimisés sur le réglage. Les 60 cas restent une évaluation exploratoire, car ils ont été vus dans des essais précédents.

Un second point de fonctionnement Nano privilégie la vitesse. C'est l'option la plus rapide avec mAP50 de réglage au moins 0,70. On échantillonne uniformément les coupes, on ramène quatre ensembles de boîtes 2D vers des boîtes 3D, sans écrire de fichiers raster pour l'inférence. Chaque modèle est préchargé une fois.

## Têtes auxiliaires

Le backbone YOLO et le détecteur AMOS restent gelés. Dans le même forward, un hook extrait la dernière carte convolutionnelle avant la tête de détection. La moyenne et le maximum des caractéristiques entre les coupes alimentent un petit réseau partagé de 32 neurones, avec une tête de couverture par organe et une tête HU globale. La couverture utilise aussi les caractéristiques de la boîte proposée. La qualité utilise les caractéristiques des HU avant le fenêtrage. Les deux têtes apprennent conjointement par entropie croisée, avec masquage des labels inconnus. La tête de détection ne reçoit pas de gradient dans cette expérience. Le contrôle spécialisé HU déjà entraîné et la règle de couverture restent des références.

Entraînement des têtes sur 96 CT tirés de l'entraînement avec graine 2028, réglage sur 25 CT et évaluation sur 60 CT exploratoires. Les coupes retirées le sont en espace natif, les perturbations sont appliquées aux échantillons HU et aux coupes visualisées par YOLO. Les catégories couverture désignent la fraction de masque source conservée. Les défauts HU sont simulés. Le checkpoint conjoint n'est pas assimilé à un réseau appris de bout en bout.

## Test officiel

Le [protocole JSON](protocols/official_fast_filter_v1.json) fixe les poids AMOS Nano, les têtes auxiliaires, le contrôle HU de référence et les paramètres sélectionnés sur les 25 CT de réglage. Le résultat principal est la mAP50 3D brute ; l'effet du filtre de couverture, les F1 des simulations et les latences sont secondaires. Le test officiel utilise les 109 sujets déjà contrôlés dans l'[audit de séparation](TEST_OFFICIEL.md). Ils sont disjoints du développement local. L'origine AMOS22 des anciens poids est connue, mais les CT AMOS ne sont pas disponibles ici pour vérifier une éventuelle redondance entre bases. Les résultats d'officialisation sont donc à interpréter comme un transfert de poids externes, et ce test a déjà servi à mesurer les références denses.

Graine 2028, 320 pixels, 24 coupes, Nano AMOS, FP16 CUDA pour YOLO. Aucune modification du réglage à partir du test. Aucun scan, fichier d'empreintes, prédiction individuelle, checkpoint ou lien de transfert privé inclus dans le dépôt.

Le [bilan des résultats](FILTRE_YOLO_RESULTATS.md) et les [commandes de reproduction](REPRODUIRE_FILTRE.md) couvrent aussi l'affinage 2D et 2,5D, le contrôle HU global et spatial, et l'ablation multitâche avec gradients communs au neck YOLO. Pour l'utilisation légère, la CLI offre également la reconstruction géométrique et le classificateur HU spécialisé.
