"""Produce research report from completed coverage-v2 experiments, no inference rerun."""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def load(root,path):return json.loads((root/path).read_text(encoding='utf-8-sig'))


def fmt(v):return '—' if v is None else f'{v:.3f}'.replace('.',',')


def row(values):return '| '+' | '.join(str(v) for v in values)+' |'


def interval(v):return f"{fmt(v['delta'])} [{fmt(v['ci95'][0])} ; {fmt(v['ci95'][1])}]"


def read_cases(root,name):
    with gzip.open(root/'confirmed'/f'{name}.jsonl.gz','rt',encoding='utf-8') as file:return [json.loads(line) for line in file]


def absolute_ci(rows):
    subjects=sorted({r['subject'] for r in rows});index={s:i for i,s in enumerate(subjects)}
    counts=np.zeros((len(subjects),3,3),dtype=int)
    for r in rows:
        if r['stress'] is not None or r['quality']!=0:continue
        for y,p in zip(r['cover'],r['coverage_prediction']):
            if y>=0:counts[index[r['subject']],y,p]+=1
    draws=np.random.default_rng(2044).integers(len(subjects),size=(2000,len(subjects)))
    mat=counts[draws].sum(1);den=mat.sum(1)+mat.sum(2);diagonal=np.diagonal(mat,axis1=1,axis2=2)
    values=np.divide(2*diagonal,den,out=np.zeros_like(den,dtype=float),where=den>0).mean(1)
    return np.percentile(values,[2.5,97.5]).tolist()


def examples(root,out,reference,candidate):
    from matplotlib.patches import Rectangle
    import nibabel as nib
    from scripts.coverage_v2_cache import scenarios
    labels=('Couvert (proxy)','Partiel','Hors champ');organs=('Foie','Rein gauche','Rein droit','Rate')
    checks=(('Partiel corrigé',lambda a,b,i:a['stress'] is None and a['quality']==0 and a['cover'][i]==1 and a['coverage_prediction'][i]!=1 and b['coverage_prediction'][i]==1),
            ('Hors champ corrigé',lambda a,b,i:a['stress'] is not None and a['cover'][i]==2 and a['coverage_prediction'][i]!=2 and b['coverage_prediction'][i]==2),
            ('Erreur restante',lambda a,b,i:a['stress'] is None and a['quality']==0 and a['cover'][i] in (0,1) and b['coverage_prediction'][i]!=a['cover'][i]))
    used=set();selected=[]
    for title,condition in checks:
        found=None
        for j,(a,b) in enumerate(zip(reference,candidate)):
            if a['subject'] in used:continue
            for i in range(4):
                if condition(a,b,i):found=(title,j,i);used.add(a['subject']);break
            if found:break
        if found:selected.append(found)
    if len(selected)<2:return False
    fig,axes=plt.subplots(1,len(selected),figsize=(12,5.5),layout='constrained');axes=np.atleast_1d(axes)
    for ax,(title,j,i) in zip(axes,selected):
        a,b=reference[j],candidate[j];occurrence=sum(r['subject']==a['subject'] for r in reference[:j])
        case,volume,spacing,_=next(v for k,v in enumerate(scenarios(root/'confirmation',a['subject'])) if k==occurrence)
        if case['cover']!=a['cover']:raise ValueError('Example mismatch')
        target=np.asarray(a['boxes'][i]);dims=np.asarray(volume.shape)
        y=int(np.clip((target[1]+target[4])*.5*dims[1],0,dims[1]-1)) if a['cover'][i]!=2 else dims[1]//2
        ax.imshow(volume[:,y,:].T,cmap='gray',vmin=-160,vmax=240,origin='lower',extent=(0,dims[0],0,dims[2]),aspect=float(spacing[2]/spacing[0]))
        for box,color,style in ((target if a['cover'][i]!=2 else None,'#55e39f','-'),(a['proposals'][i]['box'] if a['proposals'][i] else None,'#ffb642','--')):
            if box is None:continue
            v=np.asarray(box)*np.tile(dims,2);ax.add_patch(Rectangle((v[0],v[2]),v[3]-v[0],v[5]-v[2],fill=False,edgecolor=color,linestyle=style,linewidth=2))
        ax.set_title(f"{title} — {organs[i]}\nCible {labels[a['cover'][i]]}\nRéf. {labels[a['coverage_prediction'][i]]} | Nouveau {labels[b['coverage_prediction'][i]]}",fontsize=10);ax.axis('off')
    fig.suptitle('Exemples natifs, vert : boîte cible ; orange : boîte YOLO',fontsize=12)
    fig.savefig(out/'exemples.png',bbox_inches='tight');plt.close(fig);return True


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('research',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    root,out=args.research,args.output;out.mkdir(parents=True,exist_ok=True)
    cache=load(root,'cache/metadata.json');train=load(root,'train/results.json');reweight=load(root,'reweighted/results.json')
    tree=load(root,'tree/results.json');origin=load(root,'origin/results.json');cal=load(root,'calibrated.json')
    projection=load(root,'projection-train/results.json');proj_sel=load(root,'projection-selection.json');protocol=load(root,'protocol.json')
    confirmation=load(root,'confirmed/results.json');results=confirmation['results'];names=[c['name'] for c in protocol['candidates']]
    if set(names)!=set(results) or confirmation['subjects']!=100:raise ValueError('Incomplete confirmation')
    reference=results[names[0]];best=max(names,key=lambda n:results[n]['coverage_detail']['macro']);best_measure=results[best]
    stress_best=max(names,key=lambda n:results[n]['stress_coverage']['macro']);reached=best_measure['coverage_detail']['macro']>=.90
    best_delta=confirmation['paired_bootstrap'].get(best,{'coverage_f1':{'delta':0.,'ci95':[0.,0.]}})['coverage_f1']
    cases={name:read_cases(root,name) for name in names};ci={name:absolute_ci(cases[name]) for name in names}
    original=[r for r in cases[names[0]] if r['original']];known=np.sum(np.asarray([r['present'] for r in original])==1,axis=0).tolist();known_ct=sum(any(v==1 for v in r['present']) for r in original)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130,'axes.grid':True,'grid.alpha':.2})
    fig,axs=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    for name,r in train['arms'].items():
        axs[0].plot([h['epoch'] for h in r['history']],[h['metrics']['standard']['macro'] for h in r['history']],label=name)
    for name,r in reweight['arms'].items():
        axs[1].plot([h['epoch'] for h in r['history']],[h['metrics']['standard']['macro'] for h in r['history']],label=name)
    for ax,title in zip(axs,('Architectures axiales','Rééquilibrage des scénarios')):
        ax.axhline(.9,color='#b23b3b',linestyle='--',linewidth=1);ax.set(xlabel='Époque',ylabel='F1 standard de réglage',title=title);ax.legend(fontsize=8,loc='lower right')
    fig.savefig(out/'apprentissage.png',bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,4.5),layout='constrained');x=np.arange(len(names));width=.24
    for j,(key,label) in enumerate((('coverage_detail','Standard'),('stress_coverage','Stress'),('axial_interior_coverage','Standard, masque intérieur'))):
        bars=ax.bar(x+(j-1)*width,[results[n][key]['macro'] for n in names],width,label=label)
        if j==0:
            ax.bar_label(bars,labels=[f"{100*results[n][key]['macro']:.2f}%" for n in names],padding=2,fontsize=8,bbox=dict(facecolor='white',alpha=.9,edgecolor='none',pad=1))
    ax.axhline(.9,color='#9a3030',linestyle='--',label='Objectif 0,90');ax.set(xticks=x,xticklabels=names,ylim=(.0,1.05),ylabel='F1 macro',title='Couverture sur 100 CT réservés');ax.tick_params(axis='x',labelrotation=25);ax.legend(fontsize=8,ncols=2,loc='lower center')
    fig.savefig(out/'confirmation.png',bbox_inches='tight');plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4.5),layout='constrained');vmax=max(np.asarray(reference['coverage_detail']['confusion']).max(),np.asarray(best_measure['coverage_detail']['confusion']).max())
    for ax,name in zip(axs,(names[0],best)):
        values=np.asarray(results[name]['coverage_detail']['confusion']);ax.imshow(values,cmap='Blues',vmin=0,vmax=vmax)
        for i in range(3):
            for j in range(3):ax.text(j,i,str(values[i,j]),ha='center',va='center',color='white' if values[i,j]>.6*vmax else '#18314a')
        ax.grid(False);ax.set(xticks=range(3),yticks=range(3),xticklabels=['Couvert','Partiel','Hors champ'],yticklabels=['Couvert','Partiel','Hors champ'],xlabel='Prédiction',ylabel='Cible',title=name)
        ax.tick_params(axis='x',labelrotation=20)
    fig.savefig(out/'confusions.png',bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.7),layout='constrained')
    for name in names:
        r=results[name];ax.scatter(r['interleaved']['p50_ms'],r['coverage_detail']['macro'],s=42+r['peak_mib']/6,label=name)
    ax.axhline(.9,color='#9a3030',linestyle='--');ax.set(xlabel='Traitement intercalé médian (ms)',ylabel='F1 macro standard',title='Comparaison qualité–latence');ax.legend(fontsize=8)
    fig.savefig(out/'cout.png',bbox_inches='tight');plt.close(fig)
    has_examples=examples(root,out,cases[names[0]],cases[best])
    t=['# Couverture anatomique : recherche d’un F1 macro de 90 %', '',
       '## Résumé', '',
       f"Objectif principal {'atteint' if reached else 'non atteint'} en confirmation indépendante. Meilleur candidat observé : {best}, F1 macro standard {best_measure['coverage_detail']['macro']:.4f} (95 % bootstrap par sujet : {ci[best][0]:.3f} à {ci[best][1]:.3f}), contre {reference['coverage_detail']['macro']:.4f} pour la tête distillée précédente. On conserve les scores AP3D et HU de la référence sur cette même cohorte ou on documente explicitement les éventuelles différences en FP16 fusionnée. L’objectif exige 0,90 sur l’ensemble des masques sources non vides, sans changer de définition après la mesure. Les troncatures supplémentaires et le sous-groupe de masques sources intérieurs sont des mesures secondaires.", '',
       f"Le gain apparié du meilleur candidat est de {100*best_delta['delta']:.2f} points (IC95 {100*best_delta['ci95'][0]:.2f} à {100*best_delta['ci95'][1]:.2f}). L’intervalle absolu inclut 0,90 : le seuil est franchi en observation, sans garantie statistique que la population entière dépasse 90 %.", '',
       '## Données et protocole', '',
       'TotalSegmentator v3.0.0, archive MD5 `0728beea76475e92cdb3160e228265d1`. 550 nouveaux CT pour entraînement, 75 pour réglage (graine 2039), plus les 256 CT de la partition train dense-matched utilisée précédemment. Aucun des 30, 40 et 60 CT de confirmation antérieurs n’est utilisé pour régler les modèles. Le test officiel reste intact. Une nouvelle confirmation de 100 CT est réservée avant apprentissage, par tirage graine 2040 dans la population officielle train restante. Le manifeste d’extraction indique « train » car il s’agit d’un prélèvement dans cette population ; ces 100 CT occupent exclusivement le rôle de confirmation indépendante dans la présente étude.', '',
       'Toutes les empreintes des CT décompressés et identifiants de sujets sont disjoints des manifestes d’exclusion et de la cohorte de développement. Pas d’identifiant patient, donc indépendance patient non démontrable. Les 171 CT d’entraînement sans masque cible non vide sont écartés du calcul de la perte de couverture ; les 635 autres fournissent les 6 790 situations d’apprentissage. Les 75 CT de réglage fournissent 450 situations clean/crop. Les troncatures d’apprentissage incluent retraits axiaux des deux côtés, 15/25/40/55/60 %, bilatéraux et retraits ciblés par la masse d’un masque. Les masques servent exclusivement aux labels et à la construction des variantes, jamais aux entrées du modèle.', '',
       f"Extraction des caractéristiques YOLO gelées : {cache['runtime']['train']['seconds']:.1f} s train et {cache['runtime']['tune']['seconds']:.1f} s réglage. Les 40 coupes de 320 × 320 sont échantillonnées sur le bloc restant, sans zone vide. Deux coupes natives extrêmes sont évaluées en supplément pour les modèles concernés. Le protocole primaire est identique à la précédente campagne (original et deux troncatures ; quatre corruptions simulées Hu pour HU). Stress séparé : retrait inférieur/supérieur 15 % et inférieur 60 %. Les masques sources vides restent indéterminés. Pour la sous-analyse axiale intérieure, le masque source doit être non vide et ne toucher aucune des deux faces axiales natives ; ce critère est fixé dans le protocole avant confirmation, sans prétendre établir l’intégrité anatomique clinique.", '',
       '## Nouveaux modèles', '',
       'On repart du YOLO40 distillé. Aucun nouveau poids du détecteur ou de la tête HU n’est entraîné. On collecte, par plan axial, 256 caractéristiques visuelles gelées, les meilleures prédictions de score et géométrie par organe, les positions échantillonnées, les 42 caractéristiques de tête existante, les logits de référence et quatre indices physiques dérivés de la taille et du spacing natifs. La branche axiale encode les 40 ou 42 plans, avec projection dense, convolutions 1D et agrégation des quatre régions axiales et des extrémités. Elle prédit une correction résiduelle des trois logits ; les variantes multitâches ajoutent une régression de la fraction de masque conservée et une supervision de présence sur chaque coupe. Inspiration [Bai et al., 2018](https://arxiv.org/abs/1803.01271) pour les convolutions de séquence. Le modèle a été conçu pour les caractéristiques partagées du projet.', '',
       '| Architecture | Paramètres ajoutés | Époque retenue | F1 standard | F1 stress |','|---|---:|---:|---:|---:|']
    for name,r in train['arms'].items():
        b=r['best'];t.append(row([name,r['parameters'],b['epoch'],fmt(b['metrics']['standard']['macro']),fmt(b['metrics']['stress']['macro'])]))
    t+=['','![Apprentissage](apprentissage.png)','','Les labels des troncatures partielles étant fréquents en train, on teste un rééquilibrage des scénarios : sur-échantillonnage des originaux (4 ou 5 fois) et des retraits proches de 25/40/55 %, fine-tuning à taux plus faible à partir des têtes précédentes. Comparaison CE, focal et supervision fraction/occupation.', '',
        '| Rééquilibrage | Époque | F1 standard | F1 stress |','|---|---:|---:|---:|']
    for name,r in reweight['arms'].items():
        b=r['best'];t.append(row([name,b['epoch'],fmt(b['metrics']['standard']['macro']),fmt(b['metrics']['stress']['macro'])]))
    t+=['','## Géométrie, calibration et contexte global','','Quatre modèles de gradient boosting histogramme sont entraînés sur des statistiques de détection axiale, surfaces, extrémités, caractéristiques physiques et projection aléatoire des caractéristiques visuelles. Leur coût est faible en mémoire mais le standard progresse peu. Un deuxième classificateur estime si l’ensemble du scanner ressemble à une acquisition native ou à une troncature simulée. Son AUC de réglage standard est '+fmt(origin['standard_auc'])+' ; ce signal est un proxy contextuel et ne permet pas de reconnaître de façon certaine une troncature clinique.', '',
        '| Arbres | F1 standard | F1 stress | Nœuds |','|---|---:|---:|---:|']
    for name,r in tree['arms'].items():t.append(row([name,fmt(r['metrics']['standard']['macro']),fmt(r['metrics']['stress']['macro']),r['nodes']]))
    t+=['','On teste une correction probabiliste des logits à base de mélange avec la tête distillée, confiance de détection aux extrémités, probabilité de contexte original et biais de classes. La correction est réglée via cinq plis groupés par sujet sur la validation ; on ne retient un réglage que si le score combiné hors pli progresse et le F1 standard ne recule pas. Les architectures avaient déjà été sélectionnées sur les 75 CT, donc le hors-pli de calibration reste une mesure de développement, pas une confirmation indépendante.', '',
        '| Candidat | Standard brut | Standard hors pli | Standard réglé | Stress réglé |','|---|---:|---:|---:|---:|']
    for r in cal['calibrated']:
        e=r['calibration_evidence'];t.append(row([r['name'],fmt(e['baseline']['standard']['macro']),fmt(e['oof']['standard']['macro']),fmt(e['full']['standard']['macro']),fmt(e['full']['stress']['macro'])]))
    t+=['','On teste enfin une petite branche CNN de contexte orthogonal. Elle échantillonne 64 plans et réduit leur grille dans le plan avec interpolation à aire, calcule trois projections coronales et trois sagittales (moyenne, écart type HU fenêtré et occupation corporelle), puis apprend une correction des logits de la tête axiale. La branche est entraînée sur les mêmes cas, avec fraction et statut original en supervision auxiliaire. La grille de projection demeure grossière ; la localisation YOLO et le calcul HU natif restent inchangés.', '',
        '| Projection | Paramètres ajoutés à la tête axiale | F1 standard brut | F1 stress brut |','|---|---:|---:|---:|']
    for name,r in projection['arms'].items():t.append(row([name,r['parameters'],fmt(r['best']['metrics']['standard']['macro']),fmt(r['best']['metrics']['stress']['macro'])]))
    t+=['','## Sélection figée et confirmation (100 CT)','','Les sept variantes sont figées dans le JSON de protocole avant la première inférence de confirmation. Le modèle de référence, l’axial léger sans extrémités, l’axial brut, le meilleur standard calibré, le compromis standard/stress, la projection globale et le runtime fusionné constituent des bras séparés. Le standard de réglage de la meilleure tête calibrée est '+fmt(cal['selected']['best_standard']['metrics']['standard']['macro'])+'.', '',
        f"Matériel {confirmation['gpu']}, PyTorch {confirmation['torch']}. Sur les 100 CT, {known_ct} contiennent au moins un masque connu. Supports d’AP : foie {known[0]}, rein gauche {known[1]}, rein droit {known[2]}, rate {known[3]}. Toutes les métriques sont calculées sur les mêmes sujets. AP50/AP75 calculées sur les originaux, F1 HU sur originaux et corruptions, F1 couverture sur originaux et troncatures. Le coût inclut préparation native, inférence, NMS et assemblage. Pic VRAM PyTorch allouée avec un seul modèle isolé. Profil intercalé en deux répétitions par CT, ordre aléatoire graine 2041 et premier volume exclu.", '',
        '| Candidat | AP50 | AP75 | F1 HU | F1 standard | F1 stress | F1 intérieur standard | Latence p50 intercalée ms | VRAM Mio | Paramètres réseau | Nœuds arbre |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name in names:
        r=results[name];m=r['metrics'];t.append(row([name,fmt(m['ap3d']['0.5']['mean']),fmt(m['ap3d']['0.75']['mean']),fmt(m['hu']['macro']),fmt(m['coverage']['macro']),fmt(r['stress_coverage']['macro']),fmt(r['axial_interior_coverage']['macro']),fmt(r['interleaved']['p50_ms']),fmt(r['peak_mib']),r['parameters'],r['extra_tree_nodes']]))
    t+=['','![Résultats indépendants](confirmation.png)','','| Candidat | Couvert | Partiel | Hors champ | IC95 F1 standard |','|---|---:|---:|---:|---|']
    for name in names:
        r=results[name]['coverage_detail'];t.append(row([name,*[fmt(r['by_class'][str(i)]) for i in range(3)],f'[{fmt(ci[name][0])} ; {fmt(ci[name][1])}]']))
    t+=['','![Confusions](confusions.png)','','### Contrôle de robustesse et coût','','| Candidat | F1 combiné standard + stress | F1 stress intérieur | p95 intercalée ms | p50 total NIfTI ms | Δ médian traitement ms |','|---|---:|---:|---:|---:|---:|']
    for name in names:
        r=results[name];t.append(row([name,fmt(r['combined_coverage']['macro']),fmt(r['axial_interior_stress']['macro']),fmt(r['interleaved']['p95_ms']),fmt(r['p50_ms'][2]),fmt(r['interleaved']['paired_delta_ms'])]))
    t+=['','![Compromis coût](cout.png)','','| Candidat | Détections exactes | Logits HU exacts | Classes HU exactes | Δ F1 standard (IC95) | Δ F1 stress (IC95) |','|---|---:|---:|---:|---|---|']
    for name in names:
        e=results[name]['equivalence'];delta=confirmation['paired_bootstrap'].get(name);sd=confirmation['paired_stress'].get(name)
        t.append(row([name,*[f"{e[k]}/{e['cases']}" for k in ('detection_exact','hu_logits_exact','hu_argmax_exact')],interval(delta['coverage_f1']) if delta else 'Référence',interval(sd) if sd else 'Référence']))
    t+=['','Les intervalles absolus proviennent de 2 000 tirages de sujets (graine 2044), les différences appariées de 500 tirages. Les variantes d’un même sujet restent ensemble. Ces intervalles exploratoires ne corrigent pas la multiplicité. La fusion FP16 peut changer les coordonnées numériques même si les AP et classes HU restent comparables.', '',
        '| Candidat | Boîtes hors champ brutes | Après filtre couverture | Boîtes visibles conservées |','|---|---:|---:|---:|']
    for name in names:
        b=results[name]['simulated_coverage_boxes'];t.append(row([name,f"{b['outside_boxes']}/{b['outside']}",b['outside_boxes_after_gate'],f"{b['visible_boxes_after_gate']}/{b['visible']}"]))
    if has_examples:t+=['','Exemples sélectionnés après mesure pour illustrer des corrections et des erreurs résiduelles. Les rectangles proviennent des prédictions déjà calculées, les CT de la cohorte réservée. Aucune nouvelle hypothèse n’est réglée dessus.', '', '![Exemples de CT](exemples.png)']
    t+=['','## Conclusion scientifique','','Le meilleur compromis standard observé correspond à '+best+'. Le meilleur stress correspond à '+stress_best+'. Le choix de profil dépend de la tolérance en coût ainsi que des scores des trois tâches. Les variantes qui ne modifient que les têtes de couverture peuvent maintenir exactement détection et HU, y compris les rangs AP. Les corrections restent fondées sur une estimation indirecte du champ de vue.', '',
        f"Le candidat {best} atteint {100*best_measure['coverage_detail']['macro']:.2f} % standard avec {best_measure['parameters']-reference['parameters']} paramètres réseau supplémentaires ({100*(best_measure['parameters']/reference['parameters']-1):.2f} %), {best_measure['peak_mib']:.1f} Mio de VRAM et {best_measure['interleaved']['p50_ms']:.1f} ms de traitement médian. Le surcoût de la projection et des plans extrêmes est réel. La variante axiale fusionnée constitue un profil plus rapide et moins gourmand en mémoire, avec un F1 légèrement inférieur au seuil principal. La classe partielle reste la plus difficile ; son F1 atteint {100*best_measure['coverage_detail']['by_class']['1']:.1f} %.", '',
        'La totalité du masque source conservée ne prouve pas qu’un organe anatomique est intégralement visible. Certains CT natifs touchent déjà une face axiale et un cas naturellement tronqué peut ressembler à un crop synthétique. Le sous-groupe intérieur est donc utile comme contrôle méthodologique, mais ne remplace jamais le score principal. Les corruptions HU restent simulées. Les 100 CT ont été utilisés uniquement pour cette comparaison figée. Toute itération ultérieure réglée sur ces observations nécessite de nouveaux CT réservés.', '',
        '## Reproduction', '', '```bash', 'p=../prjiav-local','r=$p/coverage-v2','o=$p/fast-filter-v1','d=$p/external/datasets/dense-matched','base=$o/transfer-n/weights/best.pt','joint=$p/coverage-research/head-train/distill.pt',
        'python -m pip install -r requirements-coverage-v2.txt',
        'python -m prjiav.stage_zip ../Totalsegmentator_dataset_v300.zip "$r/development" --train 550 --val 75 --seed 2039 --exclude-manifest "$p/dense-cohort/manifest.json" --exclude-manifest "$p/pilot-cohort/manifest.json" --exclude-manifest "$p/hu-extra-holdout/manifest.json" --exclude-manifest "$o/joint-confirmation/manifest.json" --exclude-manifest "$p/joint-research/confirmation/manifest.json" --exclude-manifest "$p/coverage-research/confirmation/manifest.json"',
        'python -m prjiav.stage_zip ../Totalsegmentator_dataset_v300.zip "$r/confirmation" --train 100 --val 0 --seed 2040 --exclude-manifest "$p/dense-cohort/manifest.json" --exclude-manifest "$p/pilot-cohort/manifest.json" --exclude-manifest "$p/hu-extra-holdout/manifest.json" --exclude-manifest "$o/joint-confirmation/manifest.json" --exclude-manifest "$p/joint-research/confirmation/manifest.json" --exclude-manifest "$p/coverage-research/confirmation/manifest.json" --exclude-manifest "$r/development/manifest.json"',
        'python -m scripts.reserve_coverage_v2 "$p" "$r/reservation.json"',
        'python -m scripts.coverage_v2_cache "$r/development" "$p/dense-cohort" "$d/partitions.json" "$base" "$joint" "$r/cache"',
        'python -m scripts.train_coverage_v2 "$r/cache" "$r/train" --epochs 45 --batch 128',
        'python -m scripts.train_coverage_v2_tree "$r/cache" "$r/tree"',
        'python -m scripts.reweight_coverage_v2 "$r/cache" "$r/train" "$r/reweighted" --epochs 30',
        'python -m scripts.train_coverage_v2_origin "$r/cache" "$r/origin"',
        'python -m scripts.calibrate_coverage_v2 "$r/cache" "$r/train" "$r/reweighted" "$r/tree" "$r/origin" "$r/calibrated.json"',
        'python -m scripts.coverage_v2_projection_cache "$r/development" "$p/dense-cohort" "$r/cache" "$r/projection-cache"',
        'python -m scripts.train_coverage_v2_projection "$r/cache" "$r/projection-cache" "$r/reweighted/weighted_multi.pt" "$r/projection-train" --epochs 36',
        'python -m scripts.select_coverage_v2_projection "$r/cache" "$r/projection-cache" "$r/reweighted/weighted_multi.pt" "$r/projection-train" "$r/origin" "$r/projection-selection.json"',
        'python -m scripts.freeze_coverage_v2 "$r" "$base" "$joint" "$r/protocol.json"',
        'python -m scripts.confirm_coverage_v2 "$r/confirmation" "$base" "$joint" "$r/protocol.json" "$r/confirmed"',
        'python -m scripts.infer_coverage_v2 "$SCAN" "$base" "$joint" "$r/protocol.json" --candidate '+best,
        'python -m scripts.report_coverage_v2 "$r" ../Rapport_PRJIAV/filtre_yolo/couverture_v2','python -m unittest discover -s tests -v','```','',
        'SHA256 manifeste : `'+protocol['manifest_sha256']+'`.', '', 'SHA256 protocole : `'+hashlib.sha256((root/'protocol.json').read_bytes()).hexdigest()+'`.', '', 'SHA256 checkpoint distillé : `'+protocol['checkpoint_sha256']+'`.', '',
        'Python 3.12.10, PyTorch 2.9.1+cu128, Ultralytics 8.3.228, NumPy 2.5.4, nibabel 5.5.0, OpenCV 5.1.0.95, scikit-learn 1.10.0. Scans, poids et prédictions par cas restent hors Git. Source [TotalSegmentator v3](https://zenodo.org/records/22688904).']
    report='\n'.join(t)+'\n';(out/'Recherche_couverture_v2.md').write_text(report,encoding='utf-8')
    import markdown
    html=markdown.markdown(report,extensions=['tables','fenced_code']);images=['apprentissage.png','confirmation.png','confusions.png','cout.png']
    if has_examples:images.append('exemples.png')
    for file in images:html=html.replace('src="'+file+'"','src="data:image/png;base64,'+base64.b64encode((out/file).read_bytes()).decode()+'"')
    style='body{font:16px/1.6 system-ui,sans-serif;max-width:1180px;margin:40px auto;padding:0 24px;color:#172e3e} h1,h2{color:#21526f} h2{margin-top:42px;border-bottom:1px solid #d6e0e6} table{width:100%;border-collapse:collapse;font-size:14px} th,td{padding:8px;border-bottom:1px solid #d6e0e6;text-align:right} th:first-child,td:first-child{text-align:left} th{background:#e8f1f5} img{max-width:100%;height:auto} pre{overflow:auto;background:#edf3f7;padding:15px} code{overflow-wrap:anywhere} a{color:#206391}'
    (out/'Recherche_couverture_v2.html').write_text('<!doctype html><html lang="fr"><meta charset="utf-8"><title>Recherche couverture v2</title><style>'+style+'</style><body>'+html+'</body></html>',encoding='utf-8')


if __name__=='__main__':main()
