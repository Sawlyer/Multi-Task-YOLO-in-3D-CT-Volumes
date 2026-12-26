"""Export aggregate research figures and a French report from completed experiments."""
import argparse
import base64
import hashlib
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read(root, name):
    return json.loads((root / name).read_text(encoding='utf-8-sig'))


def fmt(value):
    return f'{value:.3f}'.replace('.', ',')


def scores(m):
    return [m['ap3d']['0.5']['mean'], m['ap3d']['0.75']['mean'], m['coverage']['macro'], m['hu']['macro']]


def line(values):
    return '| ' + ' | '.join(str(v) for v in values) + ' |'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('research', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    root, out = args.research, args.output
    out.mkdir(parents=True, exist_ok=True)
    sampling = read(root, 'sampling/summary.json')
    policy = read(root, 'policy/results.json')
    architecture = read(root, 'architecture/results.json')
    speed = read(root, 'speed-gpu/results.json')
    confirmation = read(root, 'confirmed/results.json')
    protocol = read(root, 'protocol.json')
    results = confirmation['results']
    names = [c['name'] for c in protocol['candidates']]
    if set(names) != set(results) or confirmation['subjects'] != 40:
        raise ValueError('Confirmation incomplete')
    def cases(name):
        with gzip.open(root / 'confirmed' / f'{name}.jsonl.gz', 'rt', encoding='utf-8') as file:
            return [json.loads(row) for row in file]
    reference_rows = cases('reference24')
    packed_rows = cases('packed24')
    original_rows = [r for r in reference_rows if r['original']]
    known = np.sum(np.asarray([r['present'] for r in original_rows]) == 1, axis=0).tolist()
    known_ct = sum(any(v == 1 for v in r['present']) for r in original_rows)
    identical = sum(a == b for a,b in zip(reference_rows, packed_rows))
    unknown_boxes = {name: sum(p is not None for r in cases(name) if r['original']
                              for p,t in zip(r['proposals'],r['present']) if t < 0) for name in names}
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'figure.dpi': 130, 'axes.grid': True, 'grid.alpha': .2})
    counts = sorted(int(k) for k in sampling['results'])
    rows = [sampling['results'][str(n)] for n in counts]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    ys = np.asarray([scores(r['tuned']) for r in rows])
    for i, label in enumerate(['AP50 3D', 'AP75 3D', 'F1 couverture', 'F1 HU']):
        axs[0].plot(counts, ys[:, i], '-o', label=label)
    axs[0].set(xlabel='Coupes axiales par CT', ylabel='Score', ylim=(0, 1.04), title='Qualité sur 25 CT de réglage')
    axs[0].legend(loc='lower right', fontsize=8)
    axs[1].plot(counts, [r['latency_ms']['p50'] for r in rows], '-o', color='#356b92')
    axs[1].set(xlabel='Coupes axiales par CT', ylabel='Temps médian (ms)', title='Forward, décodage et assemblage')
    fig.savefig(out / 'densite_coupes.png', bbox_inches='tight'); plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(12, 5), layout='constrained')
    for name in names:
        r = results[name]
        x, y = r['p50_ms'][1], r['metrics']['ap3d']['0.5']['mean']
        axs[0].scatter(x, y, s=35+r['peak_mib']/5)
        offsets = {'reference24': (5, -12), 'packed24': (-5, -15), 'track24': (-5, 8),
                   'static26': (4, -12), 'static32': (4, 8), 'static40': (5, 8),
                   'adaptive24_40': (4, -15), 'fused40': (-6, -16)}
        off = offsets.get(name, (4, 4))
        axs[0].annotate(name, (x, y), xytext=off, textcoords='offset points', fontsize=8,
                        ha='right' if off[0] < 0 else 'left')
    axs[0].set(xlabel='Traitement CT médian (ms)', ylabel='AP50 3D', ylim=(.785,.89), xlim=(30,44), title='Compromis sur 40 CT indépendants')
    x = np.arange(len(names)); width=.19
    data = np.asarray([scores(results[n]['metrics']) for n in names])
    for j, lab in enumerate(['AP50', 'AP75', 'F1 couverture', 'F1 HU']):
        axs[1].bar(x+(j-1.5)*width, data[:, j], width, label=lab)
    axs[1].set(xticks=x, xticklabels=names, ylim=(0,1.05), title='Mesures des trois tâches')
    axs[1].tick_params(axis='x', labelrotation=55); axs[1].legend(fontsize=8, loc='lower right', framealpha=1)
    fig.savefig(out / 'confirmation_compromis.png', bbox_inches='tight'); plt.close(fig)
    t = ['# Recherche de compromis pour le YOLO multitâche PRJIAV', '',
         '## Question scientifique', '',
         'On cherche un filtre rapide qui localise le foie, les deux reins et la rate, estime la couverture anatomique et détecte les anomalies HU simulées. Le modèle v3 est un YOLO transféré à quatre classes avec deux têtes auxiliaires sur les caractéristiques partagées. Il compte 2 617 268 paramètres ; la branche HU reçoit également 123 caractéristiques du volume natif. On part de 24 coupes axiales de 320 × 320, échantillonnées uniformément sur tout le champ de vue. Les boîtes 2D sont reconstruites en boîte 3D par organe. Les essais suivants modifient la densité, la reconstruction, la stratégie de passage et le runtime sans changer le checkpoint v3, sauf l’ablation de la branche axiale.', '',
         '## Protocole avant évaluation', '',
         'TotalSegmentator v3.0.0 (DOI 10.5281/zenodo.22688904, archive MD5 `0728beea76475e92cdb3160e228265d1`). 25 CT de réglage déjà disponibles, 64 CT d’entraînement pour l’ablation, et 40 CT supplémentaires réservés avant sélection. Les identifiants de sujets et SHA256 des CT décompressés ont été vérifiés contre les cohortes denses, pilote, HU et les 30 CT de confirmation précédents. Aucun chevauchement détecté. Les identifiants patient sont indisponibles. Le test officiel de 109 CT et les 30 CT antérieurs sont exclus du réglage et de cette confirmation.', '',
         'Sept situations par CT (original, deux troncatures, offset HU, gain, clipping, quantification) avec graine 2032. On retire réellement les coupes, puis on échantillonne les restantes. La couverture est la fraction de masque source conservée, avec classe indéterminée si le masque source est vide. Les intensités natives servent à la tête HU ; les images YOLO utilisent une fenêtre −160/240 HU et sont redimensionnées en 320 × 320. AP3D calculée uniquement sur les originaux, aux IoU 0,50 et 0,75 ; F1 macro couverture sur original et troncatures, F1 macro HU sur original et quatre corruptions simulées. Les variantes d’un même sujet restent ensemble. 40 CT, 280 situations, 160 organes originaux possibles, 480 situations organe pour couverture, 200 exemples HU. Les masques absents d’origine sont ignorés.', '',
         f'En confirmation, {known_ct} CT sur 40 contiennent au moins un masque cible non vide. Les supports d’AP sont {known[0]} foies, {known[1]} reins gauches, {known[2]} reins droits et {known[3]} rates, soit {sum(known)} organes. 192 situations organe sans masque source sont ignorées pour le F1 couverture, 288 sont évaluées. Les 14 CT sans masque cible contribuent au benchmark HU et de coût, mais pas à l’AP des organes.', '',
         'Les seuils, stratégies et checkpoints sont figés avant confirmation. Critère de réglage : 0,5 AP50 + 0,25 F1 couverture + 0,25 F1 HU, budget équilibré ≤ 135 % du temps indicatif du modèle 24 coupes. Toutes les configurations figées sont ensuite rapportées. Bootstrap apparié par sujet, 500 tirages, graine 2034 ; intervalles exploratoires à 95 %, sans correction de multiplicité.', '',
         '## Densité d’échantillonnage', '',
         'Plus de coupes diminue la distance axiale entre observations, ce qui aide à trouver les limites supérieures et inférieures ; trop de coupes augmente le coût, et peut relier des faux positifs. Neuf densités testées avec le même checkpoint. Seuil et tolérance aux coupes manquées réglés sur les 25 CT.', '',
         '| Coupes | AP50 | AP75 | F1 couverture | F1 HU | Forward + décodage p50 (ms) |', '|---:|---:|---:|---:|---:|---:|']
    for n,r in zip(counts,rows):
        t.append(line([n,*map(fmt,scores(r['tuned'])),fmt(r['latency_ms']['p50'])]))
    t += ['', '![Effet du nombre de coupes](densite_coupes.png)', '',
          '## Reconstruction et sélection adaptative', '',
          'La reconstruction de référence choisit la séquence de coupes dont la somme des scores est maximale, puis prend l’enveloppe 3D. On teste une enveloppe robuste aux quantiles 10/90 %, un suivi dynamique de boîtes adjacentes qui exige un IoU 2D suffisant et pénalise les sauts, et leur combinaison. Les 3 modes alternatifs, 5 seuils et 3 tolérances sont évalués sur les prédictions mises en cache. On conserve une alternative par densité avec le meilleur AP50, puis AP75 en second critère.', '',
          'On teste aussi six couples de densités en cascade. Le passage haute densité est déclenché par une faible confiance couverture ou HU, une boîte faible ou une incohérence entre présence de boîte et classe de couverture. Cette idée rejoint l’inférence à budget adaptatif (Berestizshevsky et Even, [Dynamically Controllable Deep Learning Networks](https://arxiv.org/abs/1805.10982)). Les seuils de la cascade sont réglés uniquement sur les 25 CT. Son coût de réglage est une estimation à deux passages, mesuré ensuite réellement sur la confirmation.', '',
          f"Meilleur score combiné sur réglage : 40 coupes, {fmt(policy['selected']['best']['utility'])}. Cascade équilibrée : 24 puis 40 coupes, score {fmt(policy['selected']['balanced']['utility'])}, déclenchée pour {100*policy['selected']['balanced']['original_escalation_rate']:.0f} % des originaux de réglage. Le suivi à 24 coupes donne AP50 {fmt(policy['selected']['fast']['metrics']['ap3d']['0.5']['mean'])}.", '',
          '## Architecture alternative', '',
          'Hypothèse : une branche Conv1D axiale résiduelle aide la couverture en conservant positions et voisinages. Elle encode chaque coupe sur huit dimensions, concatène les quatre confiances d’organes et la position, passe par deux convolutions 1D (dont une dilatée), pool six régions axiales et prédit 12 logits résiduels. Le résidu démarre à zéro, donc la sortie initiale est identique. Inspiration pour les convolutions de séquence : [Bai et al., 2018](https://arxiv.org/abs/1803.01271). C’est une adaptation spécifique au projet.', '',
          '| Bras | Paramètres | Époque 0, score | Époque 2 | Époque 4 | Époque retenue |', '|---|---:|---:|---:|---:|---:|']
    for name,arm in architecture['arms'].items():
        ranks = {h['epoch']:h['rank'] for h in arm['history'] if 'rank' in h}
        t.append(line([name,arm['parameters'],fmt(arm['selected_rank']),fmt(ranks[2]),fmt(ranks[4]),arm['selected_epoch']]))
    t += ['', 'Les deux bras repartent des mêmes poids, sur les mêmes 64 sujets et quatre époques supplémentaires. Le meilleur score reste à l’époque zéro. La branche ajoute 5 156 paramètres mais n’apporte pas de gain dans cette ablation. Elle n’est donc pas sélectionnée pour confirmation. Ce résultat porte sur ce budget et cette initialisation ; un entraînement plus long ou un apprentissage à plusieurs densités pourrait donner une autre conclusion.', '',
          '## Optimisation du runtime', '',
          'Le runtime packed évite trois canaux CT temporaires avant le redimensionnement, utilise un histogramme HU à bins uniformes équivalent, puis regroupe le transfert GPU→CPU des résultats NMS. Sur les cas testés, pixels et caractéristiques HU exactement identiques ; packed reproduit les boîtes, scores et argmax. Les variantes fused fusionnent convolution et BatchNorm ; half stocke le détecteur en FP16 ; fast ajoute stockage channels-last et réduction des cartes avant sigmoid. Les variantes fusionnées ont les mêmes métriques sur réglage mais des écarts numériques de coordonnées, donc elles ne sont pas déclarées strictement identiques.', '',
          '| Mode sur 25 CT | Traitement p50 ms | P95 ms | Pic alloué Mio | AP50 | AP75 | F1 couverture | F1 HU |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,r in speed['variants'].items():
        t.append(line([name,*map(fmt,r['processing_ms_p50_p95']),fmt(r['peak_allocated_mib']),*map(fmt,scores(r['metrics']))]))
    t += ['', '## Confirmation indépendante', '',
          f"RTX 5080, PyTorch {confirmation['torch']}. Tous les candidats ont été exécutés sur les mêmes 40 CT. Temps après décodage inclut les caractéristiques HU, l’échantillonnage, le passage GPU, le NMS et les boîtes 3D. Temps total inclut la lecture du NIfTI. Modèle chargé avant chronométrage, premier CT exclu, mesures 39 CT. Pic mémoire PyTorch allouée, modèle isolé. Le stockage, la décompression et les caches du système affectent le temps total. Les résultats des 25 CT ci-dessus sont exploratoires et ne sont pas mélangés avec ceux-ci.", '',
          '| Candidat | AP50 | AP75 | F1 couverture | F1 HU | p50 traitement ms | p95 traitement ms | p50 total ms | Pic Mio |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name in names:
        r=results[name]
        t.append(line([name,*map(fmt,scores(r['metrics'])),fmt(r['p50_ms'][1]),fmt(r['p95_ms'][1]),fmt(r['p50_ms'][2]),fmt(r['peak_mib'])]))
    t += ['', '![Compromis confirmation](confirmation_compromis.png)', '', '### AP50 par organe', '',
          '| Candidat | Foie | Rein gauche | Rein droit | Rate |', '|---|---:|---:|---:|---:|']
    for name in names:
        t.append(line([name,*map(fmt,results[name]['metrics']['ap3d']['0.5']['by_organ'])]))
    t += ['', '### F1 par classe de couverture', '', '| Candidat | Couvert (proxy) | Partiel | Hors champ simulé |', '|---|---:|---:|---:|']
    for name in names:
        t.append(line([name,*map(fmt,results[name]['metrics']['coverage']['by_class'].values())]))
    t += ['', '### F1 par classe de qualité HU', '', '| Candidat | Original | Offset | Gain | Clipping | Quantification |', '|---|---:|---:|---:|---:|---:|']
    for name in names:
        t.append(line([name,*map(fmt,results[name]['metrics']['hu']['by_class'].values())]))
    t += ['', '### Écarts vis-à-vis de reference24, bootstrap apparié', '', '| Candidat | Δ AP50 [IC95] | Δ couverture [IC95] | Δ HU [IC95] |', '|---|---|---|---|']
    for name,r in confirmation['paired_bootstrap'].items():
        t.append(line([name,*[f"{fmt(r[k]['delta'])} [{fmt(r[k]['ci95'][0])} ; {fmt(r[k]['ci95'][1])}]" for k in ('ap50','coverage_f1','hu_f1')]]))
    t += ['', '### Boîtes résiduelles lors d’une troncature simulée', '', '| Candidat | Hors champ | Boîtes brutes hors champ | Après filtre couverture | Visibles | Boîtes visibles après filtre |', '|---|---:|---:|---:|---:|---:|']
    for name in names:
        r=results[name]['simulated_coverage_boxes']
        t.append(line([name,r['outside'],r['outside_boxes'],r['outside_boxes_after_gate'],r['visible'],r['visible_boxes_after_gate']]))
    adaptive = results['adaptive24_40']
    t += ['', f"La cascade a utilisé le deuxième passage sur {100*adaptive['clean_escalation_rate']:.1f} % des originaux et {100*adaptive['all_escalation_rate']:.1f} % de l’ensemble des situations. Les AP du tableau utilisent les boîtes brutes au seuil figé ; le filtrage couverture est présenté séparément car il peut également supprimer un vrai organe visible.", '',
          '### Boîtes sur origines indéterminées', '',
          'Les 64 organes dont le masque source est vide ne sont pas annotés comme négatifs. Le nombre de boîtes émises reste un signal à inspecter, mais ne permet pas de calculer un taux de faux positifs anatomiques.', '',
          '| Candidat | Boîtes pour 64 masques source vides |', '|---|---:|']
    for name in names:
        t.append(line([name, unknown_boxes[name]]))
    t += ['', f'Le runtime packed24 reproduit exactement {identical}/{len(reference_rows)} lignes de prédiction du modèle de référence, y compris les probabilités et les boîtes.', '',
          '## Lecture scientifique', '']
    best_observed = max(names,key=lambda n:results[n]['utility'])
    fastest = min(names,key=lambda n:results[n]['p50_ms'][1])
    pareto = [n for n in names if not any(results[m]['p50_ms'][1]<=results[n]['p50_ms'][1] and results[m]['utility']>=results[n]['utility'] and (results[m]['p50_ms'][1]<results[n]['p50_ms'][1] or results[m]['utility']>results[n]['utility']) for m in names)]
    t += [f"Meilleur score combiné observé : {best_observed} ({fmt(results[best_observed]['utility'])}). Plus rapide après décodage : {fastest} ({fmt(results[fastest]['p50_ms'][1])} ms). Frontière descriptive qualité combinée/temps médian : {', '.join(pareto)}. Ces observations comparent les candidats figés ; un nouveau réglage à partir de ces 40 CT nécessiterait une autre confirmation.", '',
          'Pour une utilisation de filtrage rapide, packed24 est le choix conservateur : sorties identiques à la référence et latence inférieure. Pour un besoin de localisation plus précise, la configuration statique 40 coupes est préférable. Le runtime fused40 réduit la mémoire allouée avec des résultats très proches, mais la fusion modifie légèrement les sorties et demande une validation de déploiement. La cascade 24/40 ne respecte pas sa promesse de vitesse en confirmation, et le passage à 26 coupes ne généralise pas son gain de réglage. Le suivi 24 apporte surtout un petit gain d’AP50. 32 coupes constitue une étape intermédiaire. Les variantes 40 coupes progressent en AP, mais leur F1 couverture est légèrement inférieur et elles produisent davantage de boîtes sur masques source vides. On retient donc deux profils, pas une amélioration uniforme des trois tâches.', '',
          'Les deux variantes 40 ont un intervalle bootstrap apparié positif pour le gain d’AP50 contre la référence. La différence de couverture reste incertaine ; le F1 HU est identique. Un contrôle des faux positifs hors champ et des volumes avec masque vide, ainsi qu’un entraînement à densité variable des têtes de couverture, sont les prochaines pistes prioritaires.', '',
          'Les corruptions sont simulées, la couverture décrit la portion de masque connue conservée. Le modèle ne prouve pas l’intégrité anatomique des CT natifs ni la présence réelle d’artefacts cliniques. Une boîte par organe limite aussi la comparaison avec des détecteurs multi-instances. L’AP50 mesure une localisation grossière ; AP75 est plus exigeante. Les différences de coût incluent le matériel, les implémentations et les caches. Le score combiné facilite les décisions de budget, il ne remplace pas l’examen des trois tâches et du coût.', '',
          '## Reproduction', '',
          '```bash', 'p=../prjiav-local', 'r=$p/joint-research', 'o=$p/fast-filter-v1', 'd=$p/external/datasets/dense-matched', 'base=$o/transfer-n/weights/best.pt', 'joint=$o/joint-v3-final/joint.pt',
          'python -m scripts.research_sampling "$p/dense-cohort" "$d/partitions.json" "$base" "$joint" "$r/sampling"',
          'python -m scripts.research_policy "$r/sampling" "$r/policy"',
          'python -m scripts.research_architecture "$p/dense-cohort" "$d/partitions.json" "$base" "$joint" "$r/architecture" --subjects 64 --count 24 --epochs 4 --seed 2032',
          'python -m scripts.research_speed "$p/dense-cohort" "$d/partitions.json" "$base" "$joint" "$r/speed-gpu" --device cuda --repeats 2',
          'python -m prjiav.stage_zip ../Totalsegmentator_dataset_v300.zip "$r/confirmation" --train 0 --val 40 --seed 2035 --exclude-manifest "$p/dense-cohort/manifest.json" --exclude-manifest "$p/pilot-cohort/manifest.json" --exclude-manifest "$p/hu-extra-holdout/manifest.json" --exclude-manifest "$o/joint-confirmation/manifest.json"',
          'python -m scripts.research_freeze "$r" "$base" "$joint" "$r/protocol.json"',
          'python -m scripts.research_confirmation "$r/confirmation" "$base" "$r/protocol.json" "$r/confirmed"',
          'python -m scripts.research_inference "$SCAN" "$base" "$joint" "$r/protocol.json" --candidate packed24',
          'python -m scripts.report_research "$r" ../Rapport_PRJIAV/filtre_yolo/recherche', 'python -m unittest discover -s tests -v', '```', '',
          'SHA256 manifeste confirmation : `'+protocol['manifest_sha256']+'`.', '',
          'SHA256 checkpoint v3 : `'+protocol['candidates'][0]['sha256']+'`.', '',
          'SHA256 protocole figé : `'+hashlib.sha256((root/'protocol.json').read_bytes()).hexdigest()+'`.', '',
          'Environnement : Python '+sampling['python']+', PyTorch '+sampling['torch']+', CUDA 12.8 (build PyTorch), Ultralytics 8.3.228, NumPy 2.5.4, nibabel 5.5.0, OpenCV 5.1.0.95. Les données, prédictions par cas, poids, logs et caches restent hors Git. Le code est portable vers une installation CUDA ou Apptainer compatible sur Juliet ; les temps sont ceux de la RTX 5080.', '',
          'Références : [TotalSegmentator v3](https://zenodo.org/records/22688904), [Wasserthal et al., 2023](https://doi.org/10.1148/ryai.230024), et [code source Ultralytics](https://github.com/ultralytics/ultralytics). L’usage et la redistribution des composants Ultralytics restent soumis à leurs conditions de licence.']
    report='\n'.join(t)+'\n'
    (out/'Recherche_YOLO_multitache.md').write_text(report,encoding='utf-8')
    import markdown
    html=markdown.markdown(report,extensions=['tables','fenced_code'])
    for image in ('densite_coupes.png','confirmation_compromis.png'):
        html=html.replace('src="'+image+'"','src="data:image/png;base64,'+base64.b64encode((out/image).read_bytes()).decode()+'"')
    style='body{font:16px/1.6 system-ui,sans-serif;max-width:1060px;margin:40px auto;padding:0 24px;color:#172e3e} h1,h2{color:#21526f} h2{margin-top:42px;border-bottom:1px solid #d6e0e6} table{width:100%;border-collapse:collapse;font-size:14px} th,td{padding:8px;border-bottom:1px solid #d6e0e6;text-align:right} th:first-child,td:first-child{text-align:left} th{background:#e8f1f5} img{max-width:100%;height:auto} pre{overflow:auto;background:#edf3f7;padding:15px} code{overflow-wrap:anywhere} a{color:#206391}'
    (out/'Recherche_YOLO_multitache.html').write_text('<!doctype html><html lang="fr"><meta charset="utf-8"><title>Recherche YOLO multitâche</title><style>'+style+'</style><body>'+html+'</body></html>',encoding='utf-8')


if __name__ == '__main__':
    main()
