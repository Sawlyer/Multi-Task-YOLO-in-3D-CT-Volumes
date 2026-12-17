# Résultats du test officiel TotalSegmentator v3.0.0

Évaluation de localisation sur les 109 CT officiels, avec le [protocole figé](TEST_OFFICIEL.md) au commit `5b588af` avant le calcul des scores. L’audit a inspecté 1 939 CT. Un doublon exact touchait le test. Les deux copies étaient absentes du développement, et une seule figure dans le test. Les 109 CT ont été conservés.

| Modèle | mAP 3D à IoU 0,25 | mAP 3D à IoU 0,50 | mAP 3D à IoU 0,75 | Médiane forward et boîtes |
|---|---:|---:|---:|---:|
| Linéaire 128³, résultat principal | 0,927 | 0,836 | 0,488 | 9,42 ms |
| Linéaire 96³ | 0,909 | 0,819 | 0,363 | 4,60 ms |
| Lanczos 128³ | 0,925 | 0,870 | 0,522 | 9,79 ms |
| Lanczos 96³ | 0,911 | 0,830 | 0,310 | 4,16 ms |

Pour le résultat principal, l’intervalle bootstrap à 95 % de la mAP à IoU 0,50 va de 0,779 à 0,884. Le gain apparié du linéaire 128³ par rapport au linéaire 96³ à ce seuil est de +0,017, avec un intervalle à 95 % de −0,020 à +0,051. À IoU 0,75, l’écart descriptif est de +0,125. Lanczos 128³ a obtenu le meilleur score observé à IoU 0,50 et 0,75 parmi les comparateurs. Les écarts entre filtres restent descriptifs dans ce protocole.

Pour le modèle principal, l’AP50 est de 0,926 pour le foie (83 masques renseignés), 0,649 pour le rein gauche (78), 0,838 pour le rein droit (73) et 0,929 pour la rate (78). Les masques vides sont traités comme indéterminés et exclus pour l’organe concerné. Le rein gauche est la priorité de l’analyse d’erreurs.

Exécution locale sur RTX 5080, PyTorch 2.9.1+cu128. Le temps par volume présenté commence sur une entrée déjà préparée et couvre le forward et la conversion en boîtes. Logs et prédictions par sujet restent dans `prjiav-local/test-officiel-v1/`. Cette évaluation porte sur la localisation dense. Les seuils de couverture et le contrôle HU ne sont pas évalués ici.
