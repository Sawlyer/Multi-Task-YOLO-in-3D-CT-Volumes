"""Report coverage-v3 experiments from measured, frozen results."""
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

from prjiav.research_policy import softmax
from prjiav.train import f1


def load(root,path):return json.loads((root/path).read_text(encoding='utf-8-sig'))


def fmt(value):return '—' if value is None else f'{value:.3f}'.replace('.',',')


def row(values):return '| '+' | '.join(str(v) for v in values)+' |'


def interval(v):return f"{fmt(v['delta'])} [{fmt(v['ci95'][0])} ; {fmt(v['ci95'][1])}]"


def read_cases(root,name):
    with gzip.open(root/'confirmed'/f'{name}.jsonl.gz','rt',encoding='utf-8') as file:return [json.loads(line) for line in file]


def absolute_ci(rows):
    subjects=sorted({r['subject'] for r in rows});index={s:i for i,s in enumerate(subjects)};counts=np.zeros((len(subjects),3,3),dtype=int)
    for r in rows:
        if r['stress'] is not None or r['quality']!=0:continue
        for y,p in zip(r['cover'],r['coverage_prediction']):
            if y>=0:counts[index[r['subject']],y,p]+=1
    draws=np.random.default_rng(2051).integers(len(subjects),size=(2000,len(subjects)))
    matrix=counts[draws].sum(1);den=matrix.sum(1)+matrix.sum(2);diagonal=np.diagonal(matrix,axis1=1,axis2=2)
    values=np.divide(2*diagonal,den,out=np.zeros_like(den,dtype=float),where=den>0)
    return dict(macro=np.percentile(values.mean(1),[2.5,97.5]).tolist(),partial=np.percentile(values[:,1],[2.5,97.5]).tolist())


def selective(rows,thresholds):
    clean=[r for r in rows if r['stress'] is None and r['quality']==0];y=np.asarray([r['cover'] for r in clean]).ravel();p=np.asarray([r['coverage_prediction'] for r in clean]).ravel()
    confidence=softmax(np.asarray([r['coverage_logits'] for r in clean])).max(-1).ravel();known=y>=0;results=[]
    for t in thresholds:
        accepted=known&(confidence>=t);m=f1(y[accepted],p[accepted],range(3))
        results.append(dict(threshold=t,accepted=int(accepted.sum()),coverage=float(accepted.sum()/known.sum()),macro=m['macro'] if all(np.any(y[accepted]==i) for i in range(3)) else None,partial=m['by_class']['1'] if np.any(y[accepted]==1) else None))
    return results


def severity(rows,bins):
    clean=[r for r in rows if r['stress'] is None and r['quality']==0];y=np.asarray([r['cover'] for r in clean]).ravel();p=np.asarray([r['coverage_prediction'] for r in clean]).ravel();fraction=np.asarray([r['fraction'] for r in clean]).ravel()
    results=[]
    for a,b in zip(bins[:-1],bins[1:]):
        selected=(y==1)&(fraction>=a)&(fraction<b);count=int(selected.sum());results.append((a,b,count,int((selected&(p==1)).sum())))
    return results


def examples(root,out,reference,candidate):
    from matplotlib.patches import Rectangle
    from scripts.coverage_v2_cache import scenarios
    labels=('Couvert (proxy)','Partiel','Hors champ');organs=('Foie','Rein gauche','Rein droit','Rate');used=set();selected=[]
    checks=(('Partiel corrigé',lambda a,b,i:a['stress'] is None and a['quality']==0 and a['cover'][i]==1 and a['coverage_prediction'][i]!=1 and b['coverage_prediction'][i]==1),
            ('Hors champ corrigé',lambda a,b,i:a['cover'][i]==2 and a['coverage_prediction'][i]!=2 and b['coverage_prediction'][i]==2),
            ('Contact natif ambigu',lambda a,b,i:a['stress'] is None and a['quality']==0 and a['cover'][i]==0 and not a['source_axial_interior'][i] and b['coverage_prediction'][i]!=0))
    for title,condition in checks:
        found=None
        for j,(a,b) in enumerate(zip(reference,candidate)):
            if a['subject'] in used:continue
            for i in range(4):
                if condition(a,b,i):found=(title,j,i);used.add(a['subject']);break
            if found:break
        if found:selected.append(found)
    if len(selected)<2:return False
    fig,axes=plt.subplots(1,len(selected),figsize=(12,5.4),layout='constrained');axes=np.atleast_1d(axes)
    for ax,(title,j,i) in zip(axes,selected):
        a,b=reference[j],candidate[j];occurrence=sum(r['subject']==a['subject'] for r in reference[:j]);case,volume,spacing,_=next(v for k,v in enumerate(scenarios(root/'confirmation',a['subject'])) if k==occurrence)
        if case['cover']!=a['cover']:raise ValueError('Example mismatch')
        target=np.asarray(a['boxes'][i]);dims=np.asarray(volume.shape);y=int(np.clip((target[1]+target[4])*.5*dims[1],0,dims[1]-1)) if a['cover'][i]!=2 else dims[1]//2
        ax.imshow(volume[:,y,:].T,cmap='gray',vmin=-160,vmax=240,origin='lower',extent=(0,dims[0],0,dims[2]),aspect=float(spacing[2]/spacing[0]))
        for box,color,style in ((target if a['cover'][i]!=2 else None,'#55e39f','-'),(a['proposals'][i]['box'] if a['proposals'][i] else None,'#ffb642','--')):
            if box is None:continue
            v=np.asarray(box)*np.tile(dims,2);ax.add_patch(Rectangle((v[0],v[2]),v[3]-v[0],v[5]-v[2],fill=False,edgecolor=color,linestyle=style,linewidth=2))
        ax.set_title(f"{title} — {organs[i]}\nCible {labels[a['cover'][i]]}\nRéf. {labels[a['coverage_prediction'][i]]} | Nouveau {labels[b['coverage_prediction'][i]]}",fontsize=10);ax.axis('off')
    fig.suptitle('CT réservés : vert, boîte source conservée ; orange, détection YOLO',fontsize=12);fig.savefig(out/'exemples.png',bbox_inches='tight');plt.close(fig);return True


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('research',type=Path);p.add_argument('output',type=Path);args=p.parse_args();root,out=args.research,args.output;out.mkdir(parents=True,exist_ok=True)
    partition=load(root,'partitions.json');seg=load(root,'seg-train/results.json');features=load(root,'features/metadata.json');neural=load(root,'neural/results.json');side=load(root,'side-train/results.json');tree=load(root,'tree/results.json')
    cube=load(root,'cube-train-final/results.json') if (root/'cube-train-final/results.json').exists() else None
    refined=load(root,'refined/results.json') if (root/'refined/results.json').exists() else None
    exact=load(root,'exact-segment/metadata.json') if (root/'exact-segment/metadata.json').exists() else None
    selection=load(root,'selection-final.json');protocol=load(root,'protocol.json');confirmation=load(root,'confirmed/results.json');results=confirmation['results'];names=[c['name'] for c in protocol['candidates']]
    if set(names)!=set(results) or confirmation['subjects']!=100:raise ValueError('Incomplete confirmation')
    ref=results[names[0]];best=max(names,key=lambda n:results[n]['coverage_detail']['macro']);best_partial=max(names,key=lambda n:results[n]['coverage_detail']['by_class']['1']);m=results[best];target=m['coverage_detail']['macro']>=.95
    cases={name:read_cases(root,name) for name in names};ci={name:absolute_ci(cases[name]) for name in names};thresholds=protocol['selective_thresholds'];bins=protocol['partial_fraction_bins']
    delta=confirmation['paired_bootstrap'].get(best,{'coverage_f1':{'delta':0.,'ci95':[0.,0.]}})['coverage_f1']
    original=[r for r in cases[names[0]] if r['original']];known=np.sum(np.asarray([r['present'] for r in original])==1,axis=0).tolist();known_ct=sum(any(v==1 for v in r['present']) for r in original)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130,'axes.grid':True,'grid.alpha':.2})
    fig,ax=plt.subplots(figsize=(11,4.7),layout='constrained');x=np.arange(len(names));width=.24
    for j,(label,values) in enumerate([('Standard',[results[n]['coverage_detail']['macro'] for n in names]),('Partiel',[results[n]['coverage_detail']['by_class']['1'] for n in names]),('Stress',[results[n]['stress_coverage']['macro'] for n in names])]):
        bars=ax.bar(x+(j-1)*width,values,width,label=label)
        if j==0:ax.bar_label(bars,labels=[f'{100*v:.2f}%' for v in values],padding=2,fontsize=8,bbox=dict(facecolor='white',alpha=.9,edgecolor='none',pad=1))
    ax.axhline(.95,color='#9a3030',linestyle='--',label='Objectif 0,95');ax.set(xticks=x,xticklabels=names,ylim=(0,1.05),ylabel='F1',title='Confirmation sur 100 CT réservés');ax.tick_params(axis='x',labelrotation=25);ax.legend(loc='lower center',ncols=4,fontsize=8)
    fig.savefig(out/'confirmation.png',bbox_inches='tight');plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4.6),layout='constrained');vmax=max(np.asarray(ref['coverage_detail']['confusion']).max(),np.asarray(m['coverage_detail']['confusion']).max())
    for ax,name in zip(axs,(names[0],best)):
        matrix=np.asarray(results[name]['coverage_detail']['confusion']);ax.imshow(matrix,cmap='Blues',vmin=0,vmax=vmax)
        for i in range(3):
            for j in range(3):ax.text(j,i,str(matrix[i,j]),ha='center',va='center',color='white' if matrix[i,j]>.6*vmax else '#18314a')
        ax.grid(False);ax.set(xticks=range(3),yticks=range(3),xticklabels=['Couvert','Partiel','Hors champ'],yticklabels=['Couvert','Partiel','Hors champ'],xlabel='Prédiction',ylabel='Cible',title=name);ax.tick_params(axis='x',labelrotation=20)
    fig.savefig(out/'confusions.png',bbox_inches='tight');plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for name in names:
        r=results[name];axs[0].scatter(r['interleaved']['p50_ms'],r['coverage_detail']['macro'],s=42+r['peak_mib']/6,label=name)
    axs[0].axhline(.95,color='#9a3030',linestyle='--');axs[0].set(xlabel='Traitement intercalé médian (ms)',ylabel='F1 standard',title='Frontière coût / qualité');axs[0].legend(fontsize=8,loc='best')
    for name in (names[0],best):
        values=selective(cases[name],thresholds);axs[1].plot([v['coverage'] for v in values],[v['macro'] for v in values],'-o',label=name)
    axs[1].set(xlabel='Fraction des organes acceptés',ylabel='F1 macro sélectif',title='Abstention, analyse secondaire',ylim=(0,1.04));axs[1].legend(fontsize=8)
    fig.savefig(out/'compromis.png',bbox_inches='tight');plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
    for name,r in neural['arms'].items():axs[0].plot([h['epoch'] for h in r['history']],[h['metrics']['standard']['macro'] for h in r['history']],label=name)
    for name,r in side['arms'].items():axs[1].plot([h['epoch'] for h in r['history']],[h['metrics']['standard']['macro'] for h in r['history']],label=name)
    if refined:
        for name,r in refined['arms'].items():axs[1].plot([h['epoch'] for h in r['history']],[h['metrics']['standard']['macro'] for h in r['history']],'--',label=name)
    for ax,title in zip(axs,('Têtes avec profils de masque','Supervision des côtés et raffinement')):ax.set(xlabel='Époque',ylabel='F1 standard de réglage',title=title);ax.axhline(.95,color='#9a3030',linestyle='--');ax.legend(fontsize=8)
    fig.savefig(out/'apprentissage.png',bbox_inches='tight');plt.close(fig)
    example=examples(root,out,cases[names[0]],cases[best]);images=['confirmation.png','confusions.png','compromis.png','apprentissage.png']+(['exemples.png'] if example else [])
    t=['# Couverture anatomique : recherche d’un F1 de 95 %','','## Résultat principal','',
       f"Objectif global de 95 % {'atteint' if target else 'non atteint'} sur la nouvelle confirmation indépendante. Meilleur candidat observé : {best}, F1 macro {m['coverage_detail']['macro']:.4f}, F1 partiel {m['coverage_detail']['by_class']['1']:.4f}. La référence issue de la campagne à 90 % donne {ref['coverage_detail']['macro']:.4f} sur ces mêmes 100 CT ; cette différence de cohorte interdit de comparer directement les 90,44 % historiques aux nouveaux scores. Le gain apparié du meilleur candidat est de {100*delta['delta']:.2f} points (IC95 {100*delta['ci95'][0]:.2f} à {100*delta['ci95'][1]:.2f}). Meilleur F1 partiel observé : {best_partial}, {results[best_partial]['coverage_detail']['by_class']['1']:.4f}.", '',
       '## Données et contrôle de séparation','',
       'TotalSegmentator v3.0.0, archive MD5 `0728beea76475e92cdb3160e228265d1`. On reprend 806 CT de développement train et les 75 sujets de réglage v2, désormais affectés au train pour cette nouvelle campagne. 90 CT supplémentaires (graine 2047), 75 nouveaux CT de réglage (2046) et 100 CT pour confirmation (2045) sont prélevés dans la population officielle train restante. Les partitions ont été fixées avant les entraînements. Les manifestes des confirmations 30, 40, 60 et 100 précédentes, ainsi que le test officiel, sont exclus. Les comparaisons d’identifiants sujets et de SHA256 NIfTI décompressés ne révèlent aucun doublon entre les nouvelles cohortes ou avec les manifestes exclus. Aucun identifiant patient disponible.', '',
       f"Les {len(partition['train'])} sujets train disponibles donnent {features['runtime']['train']['cases']} situations avec au moins un masque annoté source connu ; {features['runtime']['train']['skipped']} CT sans masque cible non vide sont écartés. Les 75 CT de réglage donnent {features['runtime']['tune']['cases']} situations. Les troncatures sont générées sur les volumes natifs, avec retraits bilatéraux, pourcentages variés et ciblage de fractions. Les cibles sont la fraction de masque conservée et les côtés où des voxels source ont été retirés. Aucun masque ni indice de crop d’origine n’est donné au modèle.", '',
       'Le protocole primaire est inchangé : original et deux crops simulés, F1 macro sur tous les masques sources non vides. Les quatre corruptions simulées servent au F1 HU, les originaux aux AP3D. Trois crops stress distincts, le sous-groupe de masques sources intérieurs aux faces axiales, la sévérité des pertes partielles et les seuils de confiance sont des analyses secondaires. Le score primaire n’est pas filtré par difficulté ou confiance.', '',
       '## Segmentation légère et profils aux faces','',
       'On ajoute au YOLO40 distillé un décodeur de masques supervisé à la résolution de la carte P3 (40 × 40). Les trois cartes du neck P3/P4/P5 (64/128/256 canaux) sont projetées de façon fixe en 32/24/16 canaux, puis fusionnées dans une petite tête à convolutions. Le détecteur et la tête HU restent gelés. Les cibles sont des masques source redimensionnés par interpolation à aire, et la perte combine Dice et BCE pondérée. Inspiration : [Mask R-CNN](https://openaccess.thecvf.com/content_ICCV_2017/papers/He_Mask_R-CNN_ICCV_2017_paper.pdf), ajout de branche masques parallèle ; notre tête partage les caractéristiques YOLO et n’utilise pas d’instances Faster R-CNN.', '',
       f"{seg['train_planes']} coupes annotées d’entraînement, {seg['tune_planes']} de réglage. Les 14 positions utilisées pour le profil incluent les deux faces natives et 12 positions parmi les 40 coupes, avec interpolation des caractéristiques intermédiaires. Ce choix réduit le coût du décodeur. La segmentation ne remplace jamais les boîtes de détection.", '',
       '| Largeur | Paramètres | Dice | F1 présence moyen | Époque |','|---:|---:|---:|---:|---:|']
    for name,r in seg['arms'].items():t.append(row([name,r['parameters'],fmt(r['metrics']['mean_dice']),fmt(float(np.mean(r['metrics']['presence_f1']))),r['best_epoch']]))
    t+=['',f"Première série de profils : {features['runtime']['train']['approximate_segment_cases']} cas train utilisent une interpolation des prédictions de masques de coupes natives précalculées, afin de réduire le temps de préparation. Les cas de réglage et de confirmation utilisent les positions exactes. {('Le raffinement ultérieur remplace '+str(exact['cases'])+' profils par leurs prédictions exactes aux positions requises.') if exact else ''} La segmentation apprend l’occupation et la taille des sections ; elle ne sait pas directement si un morceau anatomique est absent hors champ.", '',
        '## Têtes anatomiques et distillation','','Les caractéristiques de masque comprennent surface, probabilité, centre, dispersion et périmètre, auxquelles on ajoute les ratios par rapport à la surface maximale et une estimation du volume physique visible. Une tête axiale résiduelle apprend les trois classes, la fraction conservée, le volume/longueur du masque source, la présence par coupe et un contexte global de crop. Les étudiants compacts distillent le modèle projection_global précédent avec KL à température 2 ([Hinton et al.](https://arxiv.org/abs/1503.02531)). Les bras teacher utilisent ses logits comme point de départ. Le modèle teacher n’est pas réentraîné, et les confirmations précédentes ne sont pas chargées.', '',
        '| Méthode | F1 standard réglage | F1 partiel | F1 stress | Paramètres ajoutés |','|---|---:|---:|---:|---:|']
    for name,r in neural['arms'].items():
        b=r['best_standard']['metrics'];t.append(row([name,fmt(b['standard']['macro']),fmt(b['standard']['by_class']['1']),fmt(b['stress']['macro']),r['parameters']]))
    t+=['','La supervision par côté estime si une partie du masque source manque avant la face inférieure ou après la face supérieure, et si l’organe est encore visible. Une distribution hiérarchique combine présence, probabilité de manque sur au moins une face, et logits directs. Les trois classes restent identiques.', '',
        '| Tête par côté | F1 standard réglage | F1 partiel | F1 stress |','|---|---:|---:|---:|']
    for name,r in side['arms'].items():
        b=r['best_standard']['metrics'];t.append(row([name,fmt(b['standard']['macro']),fmt(b['standard']['by_class']['1']),fmt(b['stress']['macro'])]))
    if refined:
        for name,r in refined['arms'].items():
            b=r['best_standard']['metrics'];t.append(row([name+' (profils exacts)',fmt(b['standard']['macro']),fmt(b['standard']['by_class']['1']),fmt(b['stress']['macro'])]))
    t+=['','![Apprentissage](apprentissage.png)','','## Autres approches examinées','','On compare quatre arbres de gradient boosting histogramme sur les statistiques de segmentation, les indices YOLO, le volume apparent et, selon la variante, les logits teacher.', '', '| Arbres | F1 standard réglage | F1 partiel | F1 stress | Nœuds |','|---|---:|---:|---:|---:|']
    for name,r in tree['arms'].items():
        b=r['metrics'];t.append(row([name,fmt(b['standard']['macro']),fmt(b['standard']['by_class']['1']),fmt(b['stress']['macro']),r['nodes']]))
    if cube:
        t+=['','Une branche volumique compacte à grille 64³ est également testée. Elle utilise un encodeur-décodeur 3D à convolutions séparables et une supervision de masque 32³, fraction et côtés. Rééchantillonnage à aire dans le plan et en profondeur pour la réduction, interpolation linéaire en agrandissement. Elle est distincte du détecteur YOLO et agit exclusivement sur la couverture. Inspiration [V-Net](https://arxiv.org/abs/1606.04797) et [3D U-Net](https://arxiv.org/abs/1606.06650) pour la supervision volumique.', '', '| Cube | F1 standard réglage | F1 partiel | F1 stress | Paramètres |','|---|---:|---:|---:|---:|']
        for name,r in cube['arms'].items():
            b=r['best_standard']['metrics'];t.append(row([name,fmt(b['standard']['macro']),fmt(b['standard']['by_class']['1']),fmt(b['stress']['macro']),r['parameters']]))
    t+=['','Le DenseModel 96³ préentraîné (600 812 paramètres) est réévalué en tant que secours de couverture sur les 75 CT de réglage. On teste un mélange conditionnel selon la confiance et le contact au bord. Les anciennes performances de 95 % du dense concernaient des crops ciblés sur des masques intérieurs dans un autre protocole ; elles ne sont pas transférables au score primaire actuel. Les fusions qui ne progressent pas en validation groupée sont rejetées.', '', '| Cascade dense | F1 standard réglé | F1 partiel | F1 standard hors pli | Taux deuxième passage | Retenue |','|---|---:|---:|---:|---:|---|']
    for r in selection.get('dense_results',[]):t.append(row([r['name'],fmt(r['metrics']['standard']['macro']),fmt(r['metrics']['standard']['by_class']['1']),fmt(r['dense_oof']['standard']['macro']),fmt(r['escalation_rate']),r['accepted']]))
    t+=['','Les corrections probabilistes sont réglées sur les 75 CT, via cinq plis groupés par sujet, avec des règles limitées : réduire les diagnostics partiels quand aucun masque crédible ne touche les faces, renforcer le partiel si une section importante touche la face, moduler hors champ selon la présence globale et le contexte original. Les corrections doivent améliorer le score combiné hors pli sans baisser le standard ni le partiel. Les têtes ayant déjà utilisé le réglage pour leur sélection, le hors-pli de calibration reste exploratoire.', '', '| Candidat | Standard brut | Standard hors pli | Standard réglé | Partiel réglé |','|---|---:|---:|---:|---:|']
    for r in selection['calibrated']:
        if 'calibration_evidence' not in r:continue
        e=r['calibration_evidence'];t.append(row([r['name'],fmt(e['baseline']['standard']['macro']),fmt(e['oof']['standard']['macro']),fmt(r['metrics']['standard']['macro']),fmt(r['metrics']['standard']['by_class']['1'])]))
    t+=['','## Confirmation indépendante','','Les candidats sont figés avant la première lecture des CT de confirmation. L’AP 3D est évaluée sur les originaux aux IoU 0,50 et 0,75, F1 HU sur originaux et corruptions. Le coût inclut préparation native, passages CNN, NMS et reconstruction. Pic GPU PyTorch allouée par modèle isolé. Latence intercalée après décodage avec deux répétitions par CT, ordre aléatoire et premier CT exclu. Des activités GPU externes étaient présentes pendant une partie du développement ; la mesure intercalée réduit les biais d’ordre mais ne constitue pas un benchmark multi-machine.', '',
        f"{confirmation['subjects']} CT, GPU {confirmation['gpu']}, PyTorch {confirmation['torch']}. {known_ct} CT contiennent au moins un masque cible non vide ; supports AP foie {known[0]}, rein gauche {known[1]}, rein droit {known[2]}, rate {known[3]}.", '',
        '| Candidat | AP50 | AP75 | F1 HU | F1 standard | F1 partiel | F1 stress | p50 ms | Pic Mio | Paramètres |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name in names:
        r=results[name];metric=r['metrics'];t.append(row([name,fmt(metric['ap3d']['0.5']['mean']),fmt(metric['ap3d']['0.75']['mean']),fmt(metric['hu']['macro']),fmt(r['coverage_detail']['macro']),fmt(r['coverage_detail']['by_class']['1']),fmt(r['stress_coverage']['macro']),fmt(r['interleaved']['p50_ms']),fmt(r['peak_mib']),r['parameters']]))
    t+=['','![Confirmation indépendante](confirmation.png)','','| Candidat | Couvert | Partiel | Hors champ | IC95 macro | IC95 partiel |','|---|---:|---:|---:|---|---|']
    for name in names:
        r=results[name]['coverage_detail'];t.append(row([name,*[fmt(r['by_class'][str(i)]) for i in range(3)],f"[{fmt(ci[name]['macro'][0])} ; {fmt(ci[name]['macro'][1])}]",f"[{fmt(ci[name]['partial'][0])} ; {fmt(ci[name]['partial'][1])}]"]))
    t+=['','![Matrices de confusion](confusions.png)','','| Candidat | Δ F1 standard (IC95) | Δ F1 stress (IC95) | Détections exactes | Logits HU exacts | Classes HU exactes |','|---|---|---|---:|---:|---:|']
    for name in names:
        e=results[name]['equivalence'];d=confirmation['paired_bootstrap'].get(name);s=confirmation['paired_stress'].get(name)
        t.append(row([name,interval(d['coverage_f1']) if d else 'Référence',interval(s) if s else 'Référence',*[f"{e[k]}/{e['cases']}" for k in ('detection_exact','hu_logits_exact','hu_argmax_exact')]]))
    t+=['','IC absolus : 2 000 bootstrap par sujet. IC des écarts : 500 bootstrap appariés par sujet. Les CT et variantes restent groupés. Les intervalles ne sont pas corrigés pour les comparaisons multiples. La fusion FP16 peut changer légèrement les coordonnées et logits, même si les AP et classes HU restent comparables.', '', '### Pourquoi le partiel reste difficile', '',
        '| Candidat | F1 standard, masque source intérieur | F1 standard, masque source au bord | F1 stress intérieur | p95 intercalée ms | Param. fixes supplémentaires | Nœuds arbres |','|---|---:|---:|---:|---:|---:|---:|']
    for name in names:
        r=results[name];t.append(row([name,fmt(r['axial_interior_coverage']['macro']),fmt(r['axial_contact_coverage']['macro']),fmt(r['axial_interior_stress']['macro']),fmt(r['interleaved']['p95_ms']),r['fixed_projection_coefficients'],r['extra_tree_nodes']]))
    t+=['','Le sous-groupe intérieur n’est qu’un contrôle de méthode. Un masque source peut déjà toucher une face native. La cible « couvert » signifie que le masque source est conservé, même si l’anatomie réelle est naturellement incomplète. Une image naturellement tronquée peut ressembler à un crop synthétique ; les deux situations ne sont pas nécessairement identifiables à partir des voxels visibles. Une valeur élevée sur les masques intérieurs ne résout pas cette limite.', '', '| Fraction source conservée parmi les partiels | Nombre de cas | Référence correcte | Meilleur candidat correct |','|---|---:|---:|---:|']
    for a,b in zip(severity(cases[names[0]],bins),severity(cases[best],bins)):
        t.append(row([f'[{a[0]:.2f}, {a[1]:.2f}[',a[2],a[3],b[3]]))
    t+=['','### Abstention pour le filtrage automatique (secondaire)','','Seuils de confiance fixés avant confirmation. Les organes incertains restent à vérifier ; ces scores ne remplacent pas le F1 principal sur tous les organes connus. Le F1 macro est indéterminé si une des trois classes ne comporte aucun exemple accepté.', '', '| Confiance minimale | Organes acceptés | Fraction acceptée | F1 macro accepté | F1 partiel accepté |','|---:|---:|---:|---:|---:|']
    for r in selective(cases[best],thresholds):t.append(row([fmt(r['threshold']),r['accepted'],fmt(r['coverage']),fmt(r['macro']),fmt(r['partial'])]))
    t+=['','![Coût et abstention](compromis.png)','','| Candidat | Boîtes hors champ brutes | Après filtre | Boîtes visibles conservées |','|---|---:|---:|---:|']
    for name in names:
        b=results[name]['simulated_coverage_boxes'];t.append(row([name,f"{b['outside_boxes']}/{b['outside']}",b['outside_boxes_after_gate'],f"{b['visible_boxes_after_gate']}/{b['visible']}"]))
    if example:t+=['','Exemples illustratifs choisis après calcul des résultats, sans relancer l’inférence ni ajuster les modèles.', '', '![Exemples réels](exemples.png)']
    t+=['','## Bilan','','Le meilleur candidat standard observé est '+best+'. Le candidat de développement best_standard95 en exécution packed reste la recommandation si l’on exige des sorties de localisation et HU strictement identiques à la référence. Le moteur fused_fast est une alternative de coût, évaluée séparément car son calcul FP16 modifie certaines sorties numériques. La cible de 95 % sur la population entière '+('est franchie en observation' if target else 'reste non atteinte')+'. Il faut retenir les performances de la cohorte indépendante, les coûts et les limites de mesure plutôt que les meilleurs scores sélectionnés en développement. La localisation et HU restent préservées lorsque les sorties packed sont exactes. Le gain éventuel du sous-groupe intérieur ou le F1 sélectif ne doit pas être présenté comme un gain global.', '',
        'Une suite scientifique raisonnable consiste à superviser des repères anatomiques indépendants (niveaux vertébraux) et surtout à distinguer, avec une annotation clinique, les scans naturellement incomplets des crops artificiels. Les masques disponibles ne permettent pas cette distinction de manière certaine. Toute nouvelle optimisation à partir de ces observations nécessite une nouvelle cohorte réservée. Le test officiel n’a pas été utilisé.', '',
        '## Reproduction', '', '```bash', 'p=../prjiav-local','r=$p/coverage-v3','old=$p/coverage-v2','b=$p/fast-filter-v1/transfer-n/weights/best.pt','j=$p/coverage-research/head-train/distill.pt',
        'python -m pip install -r requirements-coverage-v2.txt',
        'exclude=()', 'for group in dense-cohort pilot-cohort hu-extra-holdout fast-filter-v1/joint-confirmation joint-research/confirmation coverage-research/confirmation coverage-v2/development coverage-v2/confirmation; do',
        '  exclude+=(--exclude-manifest "$p/$group/manifest.json")', 'done',
        'python -m prjiav.stage_zip ../Totalsegmentator_dataset_v300.zip "$r/confirmation" --train 100 --val 0 --seed 2045 "${exclude[@]}"',
        'exclude+=(--exclude-manifest "$r/confirmation/manifest.json")',
        'python -m prjiav.stage_zip ../Totalsegmentator_dataset_v300.zip "$r/tune" --train 75 --val 0 --seed 2046 "${exclude[@]}"',
        'exclude+=(--exclude-manifest "$r/tune/manifest.json")',
        'python -m prjiav.stage_zip ../Totalsegmentator_dataset_v300.zip "$r/train-extra" --train 90 --val 0 --seed 2047 "${exclude[@]}"',
        'python -m scripts.coverage_v3_partition "$p" "$r/partitions.json"',
        'python -m scripts.coverage_v3_seg_cache "$p" "$r/partitions.json" "$b" "$j" "$r/seg-cache"',
        'python -m scripts.train_coverage_v3_seg "$r/seg-cache" "$r/seg-train" --epochs 18 --batch 128',
        'mask=$r/seg-train/mask32.pt',
        'python -m scripts.coverage_v3_feature_cache "$p" "$r/partitions.json" "$old/cache" "$old/projection-cache" "$b" "$j" "$mask" "$r/features" --seg-cache "$r/seg-cache" --exact-prefix 114',
        'python -m scripts.train_coverage_v3 "$r/features" "$old/protocol.json" "$r/neural" --epochs 42 --batch 96 --device cuda',
        'python -m scripts.coverage_v3_sides "$p" "$r/partitions.json" "$old/cache" "$r/features" "$r/sides"',
        'python -m scripts.train_coverage_v3_sides "$r/features" "$r/sides" "$r/neural" "$r/side-train" --epochs 30 --device cuda',
        'python -m scripts.train_coverage_v3_tree "$r/features" "$r/neural" "$r/tree"',
        'python -m scripts.coverage_v3_dense_probe "$p" "$r/partitions.json" "$p/dense-tuned-2027/model.pt" "$r/dense-probe" --device cpu',
        'python -m scripts.coverage_v3_cube_cache "$p" "$r/partitions.json" "$old/cache" "$r/features" "$r/cube-cache"',
        'python -m scripts.train_coverage_v3_cube "$r/features" "$r/sides" "$r/cube-cache" "$r/neural" "$r/cube-train-final" --epochs 20 --batch 32 --device cuda',
        'python -m scripts.coverage_v3_exact_prepare "$p" "$r/partitions.json" "$old/cache" "$r/features" "$r/exact-input"',
        'python -m scripts.coverage_v3_exact_run "$r/exact-input" "$b" "$j" "$mask" "$r/exact-segment" --batch 48',
        'python -m scripts.train_coverage_v3_sides "$r/features" "$r/sides" "$r/neural" "$r/refined" --epochs 18 --device cuda --exact-root "$r/exact-segment" --refine-from "$r/side-train" --partitions "$r/partitions.json"',
        'python -m scripts.select_coverage_v3 "$r/features" "$r/neural" "$r/tree" "$old/protocol.json" "$r/selection-final.json" --side "$r/side-train" --refined "$r/refined" --dense-probe "$r/dense-probe" --dense-checkpoint "$p/dense-tuned-2027/model.pt" --cube-cache "$r/cube-cache" --cube-train "$r/cube-train-final" --device cuda',
        'python -m scripts.freeze_coverage_v3 "$r" "$b" "$j" "$mask" "$old/protocol.json" "$r/selection-final.json" "$r/protocol.json"',
        'python -m scripts.confirm_coverage_v3 "$r/confirmation" "$b" "$j" "$mask" "$old/protocol.json" "$r/protocol.json" "$r/confirmed"',
        'python -m scripts.infer_coverage_v3 "$SCAN" "$b" "$j" "$mask" "$old/protocol.json" "$r/protocol.json" --candidate best_standard95',
        'python -m scripts.report_coverage_v3 "$r" ../Rapport_PRJIAV/filtre_yolo/couverture_v3','python -m unittest discover -s tests -v','```','',
        'SHA256 protocole : `'+hashlib.sha256((root/'protocol.json').read_bytes()).hexdigest()+'`.', '', 'SHA256 manifeste : `'+protocol['manifest_sha256']+'`.', '', 'SHA256 décodeur masque : `'+protocol['mask_sha256']+'`.', '',
        'Python 3.12.10, PyTorch 2.9.1+cu128, Ultralytics 8.3.228, NumPy 2.5.4, nibabel 5.5.0, OpenCV 5.1.0.95 et scikit-learn 1.10.0. Scans, poids et prédictions par cas restent hors Git. Source [TotalSegmentator v3](https://zenodo.org/records/22688904).']
    report='\n'.join(t)+'\n';(out/'Recherche_couverture_v3.md').write_text(report,encoding='utf-8')
    import markdown
    html=markdown.markdown(report,extensions=['tables','fenced_code'])
    for file in images:html=html.replace('src="'+file+'"','src="data:image/png;base64,'+base64.b64encode((out/file).read_bytes()).decode()+'"')
    style='body{font:16px/1.6 system-ui,sans-serif;max-width:1180px;margin:40px auto;padding:0 24px;color:#172e3e} h1,h2{color:#21526f} h2{margin-top:42px;border-bottom:1px solid #d6e0e6} table{width:100%;border-collapse:collapse;font-size:14px} th,td{padding:8px;border-bottom:1px solid #d6e0e6;text-align:right} th:first-child,td:first-child{text-align:left} th{background:#e8f1f5} img{max-width:100%;height:auto} pre{overflow:auto;background:#edf3f7;padding:15px} code{overflow-wrap:anywhere} a{color:#206391}'
    (out/'Recherche_couverture_v3.html').write_text('<!doctype html><html lang="fr"><meta charset="utf-8"><title>Recherche couverture 95 %</title><style>'+style+'</style><body>'+html+'</body></html>',encoding='utf-8')


if __name__=='__main__':main()
