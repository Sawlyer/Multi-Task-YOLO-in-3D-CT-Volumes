"""Generate aggregate coverage research report and self-contained HTML."""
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


def load(root,path):
    return json.loads((root/path).read_text(encoding='utf-8-sig'))


def fmt(value):
    return '—' if value is None else f'{value:.3f}'.replace('.',',')


def row(values):
    return '| '+' | '.join(str(v) for v in values)+' |'


def classes(metrics):
    return [metrics['by_class'][str(i)] for i in range(3)]


def plot_examples(root,out,reference):
    """Illustrate precomputed successes and failures; no inference or tuning."""
    from matplotlib.patches import Rectangle
    import nibabel as nib
    from scripts.coverage_confirmation import confirmation_scenarios
    def read_cases(name):
        with gzip.open(root/'confirmed'/f'{name}.jsonl.gz','rt',encoding='utf-8') as file:
            return [json.loads(line) for line in file]
    head=read_cases('distill40');geometry=read_cases('geometry_linear')
    labels=('Couvert (proxy)','Partiel','Hors champ')
    organs=('Foie','Rein gauche','Rein droit','Rate')
    used=set();examples=[]
    checks=(('Partiel corrigé',lambda a,b,c,i:a['stress'] is None and a['quality']==0 and a['cover'][i]==1 and a['coverage_prediction'][i]!=1 and b['coverage_prediction'][i]==1),
            ('Erreur résiduelle',lambda a,b,c,i:a['stress'] is None and a['quality']==0 and a['cover'][i] in (0,1) and a['coverage_prediction'][i]==a['cover'][i] and b['coverage_prediction'][i]!=a['cover'][i]),
            ('Géométrie utile',lambda a,b,c,i:a['stress'] is not None and a['cover'][i]==1 and b['coverage_prediction'][i]!=1 and c['coverage_prediction'][i]==1))
    for title,condition in checks:
        found=None
        for index,(a,b,c) in enumerate(zip(reference,head,geometry)):
            if a['subject'] in used:
                continue
            for i in range(4):
                if condition(a,b,c,i):
                    found=(title,index,i);used.add(a['subject']);break
            if found is not None:break
        if found is not None:examples.append(found)
    if len(examples)!=3:
        return False
    fig,axs=plt.subplots(1,len(examples),figsize=(12,5.3),layout='constrained')
    for ax,(title,index,i) in zip(axs,examples):
        a,b,c=reference[index],head[index],geometry[index]
        occurrence=sum(r['subject']==a['subject'] for r in reference[:index])
        case,volume,_=next(v for j,v in enumerate(confirmation_scenarios(root/'confirmation',a['subject'])) if j==occurrence)
        if case['cover']!=a['cover'] or case['stress']!=a['stress']:
            raise ValueError('Example scenario differs from evaluated result')
        target=np.asarray(a['boxes'][i]);dims=np.asarray(volume.shape)
        y=int(np.clip((target[1]+target[4])*.5*dims[1],0,dims[1]-1))
        spacing=nib.as_closest_canonical(nib.load(root/'confirmation'/a['subject']/'ct.nii.gz')).header.get_zooms()
        ax.imshow(volume[:,y,:].T,cmap='gray',vmin=-160,vmax=240,origin='lower',
                  extent=(0,dims[0],0,dims[2]),aspect=float(spacing[2]/spacing[0]))
        for box,color,style in ((target,'#56e39f','-'),(a['proposals'][i]['box'] if a['proposals'][i] else None,'#ffb642','--')):
            if box is None:continue
            v=np.asarray(box)*np.tile(dims,2)
            ax.add_patch(Rectangle((v[0],v[2]),v[3]-v[0],v[5]-v[2],fill=False,edgecolor=color,linestyle=style,linewidth=2))
        ax.set_title(f"{title} — {organs[i]}\nCible {labels[a['cover'][i]]}\nRéf. {labels[a['coverage_prediction'][i]]} | Distill. {labels[b['coverage_prediction'][i]]}\nGéom. {labels[c['coverage_prediction'][i]]}",fontsize=10)
        ax.axis('off')
    fig.suptitle('Boîtes 3D projetées dans une coupe coronale native — vert cible, orange détection',fontsize=12)
    fig.savefig(out/'exemples_couverture.png',bbox_inches='tight');plt.close(fig)
    return True


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('research',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args();root,out=args.research,args.output;out.mkdir(parents=True,exist_ok=True)
    head=load(root,'head-train/results.json');geometry=load(root,'geometry/results.json')
    calibration=load(root,'calibration-expanded/results.json');precision=load(root,'precision/results.json')
    cache=load(root,'head-cache/metadata.json');protocol=load(root,'protocol.json');confirmation=load(root,'confirmed/results.json')
    latency=load(root,'latency.json')
    result=confirmation['results'];names=[c['name'] for c in protocol['candidates']]
    if confirmation['subjects']!=60 or set(result)!=set(names):
        raise ValueError('Confirmation incomplete')
    baseline=result['reference40'];best=max(names,key=lambda n:result[n]['coverage_detail']['macro'])
    best_stress=max(names,key=lambda n:result[n]['stress_coverage']['macro'])
    with gzip.open(root/'confirmed/reference40.jsonl.gz','rt',encoding='utf-8') as file:
        raw=[json.loads(line) for line in file]
    clean=[r for r in raw if r['original']]
    known=np.sum(np.asarray([r['present'] for r in clean])==1,axis=0).tolist()
    known_ct=sum(any(v==1 for v in r['present']) for r in clean)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130,'axes.grid':True,'grid.alpha':.2})
    fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained')
    initial=head['baseline']['coverage']['macro']
    for name,r in head['arms'].items():
        epochs=[0]+[v['epoch'] for v in r['history']]
        scores=[initial]+[v['coverage']['macro'] for v in r['history']]
        ax.plot(epochs,scores,'-o' if name=='distill' else '-',markersize=3,linewidth=2 if name=='distill' else 1,label=name)
    ax.axhline(initial,color='#48586a',linestyle='--',linewidth=1)
    ax.set(xlabel='Époque',ylabel='F1 macro couverture sur réglage',title='Six fonctions de perte, mêmes poids initiaux')
    ax.legend(ncols=3,fontsize=8)
    fig.savefig(out/'courbes_reglage.png',bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,4.7),layout='constrained')
    x=np.arange(len(names));width=.18
    for j,key in enumerate(('covered','partial','outside','macro')):
        scores=[(classes(result[n]['coverage_detail'])+[result[n]['coverage_detail']['macro']])[j] for n in names]
        ax.bar(x+(j-1.5)*width,scores,width,label=('Couvert (proxy)','Partiel','Hors champ','F1 macro')[j])
    ax.set(xticks=x,xticklabels=names,ylim=(0,1.05),ylabel='F1',title='Couverture sur 60 CT indépendants');ax.tick_params(axis='x',labelrotation=25)
    ax.legend(loc='lower center',ncols=4);fig.savefig(out/'couverture_confirmation.png',bbox_inches='tight');plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
    for ax,n in zip(axs,('reference40',best if best!='reference40' else 'distill40')):
        values=np.asarray(result[n]['coverage_detail']['confusion']);img=ax.imshow(values,cmap='Blues',vmin=0,vmax=max(np.asarray(result[n]['coverage_detail']['confusion']).max(),np.asarray(baseline['coverage_detail']['confusion']).max()))
        for i in range(3):
            for j in range(3): ax.text(j,i,str(values[i,j]),ha='center',va='center',color='white' if values[i,j]>.6*img.norm.vmax else '#182d42')
        ax.grid(False);ax.set(xticks=range(3),yticks=range(3),xticklabels=['Couvert','Partiel','Hors champ'],yticklabels=['Couvert','Partiel','Hors champ'],xlabel='Prédiction',ylabel='Cible simulée',title=n)
        ax.tick_params(axis='x',labelrotation=20)
    fig.savefig(out/'confusions_couverture.png',bbox_inches='tight');plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for j,n in enumerate(names):
        r=result[n];axs[0].scatter(latency['results'][n]['p50_ms'],r['coverage_detail']['macro'],s=42+r['peak_mib']/6,label=n)
    axs[0].set(xlabel='Traitement médian intercalé (ms)',ylabel='F1 couverture',title='Compromis couverture/coût');axs[0].legend(fontsize=8,loc='best')
    for j,label in enumerate(('remove_first_15pct','remove_last_15pct','remove_first_60pct')):
        axs[1].bar(x+(j-1)*.24,[result[n]['stress_by_variant'][label]['macro'] for n in names],.24,label=('15 % inférieur','15 % supérieur','60 % inférieur')[j])
    axs[1].set(xticks=x,xticklabels=names,ylim=(0,1.05),ylabel='F1 macro',title='Troncatures supplémentaires');axs[1].tick_params(axis='x',labelrotation=40);axs[1].legend(fontsize=8,loc='lower center')
    fig.savefig(out/'compromis_et_stress.png',bbox_inches='tight');plt.close(fig)
    examples_available=plot_examples(root,out,raw) if (root/'confirmation').is_dir() else False
    t=['# Amélioration ciblée de la couverture du YOLO multitâche', '',
       '## Enjeu', '',
       'Le modèle à 40 coupes est performant en localisation mais la classe « partiel » reste difficile. On cherche à améliorer la couverture sans réentraîner le détecteur ou la tête HU. On conserve les 40 coupes de 320 × 320, le seuil de confiance 0,1, la reconstruction 3D sans saut autorisé, la fenêtre et les caractéristiques HU natives. Le modèle de référence packed40 compte 2 617 268 paramètres. Les sorties de localisation et HU doivent rester identiques dans les variantes à précision inchangée.', '',
       '## Protocole', '',
       'Données TotalSegmentator v3.0.0, archive officielle MD5 `0728beea76475e92cdb3160e228265d1`. On utilise les partitions de développement déjà fixées, 128 CT train avec graine 2032 et 25 CT de réglage. Les 30 puis 40 CT des confirmations antérieures et le test officiel sont exclus. 60 CT de confirmation supplémentaires sont prélevés hors test officiel, graine 2036, avant sélection. Les identifiants de sujets et SHA256 NIfTI décompressés ne se recouvrent pas avec les cinq manifestes exclus (dense, pilote, HU, confirmation 30 et confirmation 40). Les 60 empreintes sont distinctes. Aucun identifiant patient disponible ; l’indépendance au niveau patient ne peut pas être démontrée.', '',
       f"Extraction des caractéristiques sur {cache['runtime']['train']['rows']} situations train et {cache['runtime']['tune']['rows']} situations tune, en {cache['runtime']['train']['seconds']:.1f} et {cache['runtime']['tune']['seconds']:.1f} secondes. Les exemples train comprennent les originaux, des troncatures axiales à 25/40 %, 55 %, bilatérales, et jusqu’à deux coupes guidées par la masse des masques pour augmenter la classe partielle. Les masques servent à créer les cibles et les variantes train. Ils ne sont jamais fournis au modèle. Supports d’entraînement connu : {head['train_support'][0]} couverts, {head['train_support'][1]} partiels et {head['train_support'][2]} hors champ simulés.", '',
       'Réglage et confirmation standard utilisent les originaux, deux troncatures et quatre corruptions HU. Les troncatures retirent réellement les coupes, puis les coupes restantes sont échantillonnées sur 40 positions. La couverture estime la part du masque source conservée. Le masque vide d’origine est indéterminé, exclu des métriques de couverture. Les AP3D utilisent uniquement les originaux, les F1 couverture les originaux et troncatures, les F1 HU les originaux et corruptions. Trois troncatures supplémentaires pour la confirmation de robustesse, retrait de 15 % inférieur/supérieur et 60 % inférieur, sont évaluées séparément. Aucune de leurs métriques n’est utilisée pour régler les candidats.', '',
       '## Piste A – réentraîner uniquement la tête existante', '',
       'La tête reçoit, par organe, 42 valeurs issues des caractéristiques visuelles partagées (32) et des indices anatomiques (10). Elle applique une couche dense 42→32, SiLU, puis dense 32→3. Ses 1 475 paramètres sont les seuls optimisés. Les 42 valeurs sont mises en cache après un vrai forward CUDA à 40 coupes. Le réentraînement CPU teste l’entropie croisée, sa version pondérée, focal (γ=1,5), Dice + CE, une perte ordinale séparant hors champ puis partiel, et une régularisation par distillation. La variante distillée combine CE pondérée et 0,35 × T² × KL avec T=2 entre les distributions du modèle initial et de la tête entraînée. C’est une adaptation de la distillation pour conserver les connaissances initiales, pas une compression enseignant-élève. Références primaires [Hinton et al.](https://arxiv.org/abs/1503.02531), [Lin et al.](https://openaccess.thecvf.com/content_ICCV_2017/papers/Lin_Focal_Loss_for_ICCV_2017_paper.pdf), [Cao et al.](https://arxiv.org/abs/1901.07884) pour les approches focal et ordinales.', '',
       f"Budget maximal {head['epochs']} époques, AdamW, taux {head['lr']}, lots de 128 exemples organe, graine {head['seed']}. Époque choisie sur macro F1 puis F1 partiel. Le replay CPU FP16 de la tête d’origine est identique aux logits CUDA mis en cache sur les 175 situations de réglage. Aucun autre tenseur du checkpoint n’a changé.", '',
       '| Fonction de perte | Époque retenue | F1 macro | Couvert | Partiel | Hors champ |','|---|---:|---:|---:|---:|---:|']
    for name,r in head['arms'].items():
        m=r['tune']['coverage'];t.append(row([name,r['selected_epoch'],fmt(m['macro']),*map(fmt,classes(m))]))
    t+=['','![Courbes de réglage](courbes_reglage.png)','','## Piste B – géométrie des détections sans nouveau CNN','','On construit des caractéristiques à partir des boîtes par coupe déjà disponibles : confiance, surface, profil axial, surface relative aux extrémités, marge par rapport aux faces, étendue de la boîte 3D, identité de l’organe et logits des autres organes. On teste des corrections directes ou résiduelles et des MLP à huit ou seize unités. Les poids sont ajustés sur les mêmes 128 CT, avec normalisation apprise sur train. Les variantes utilisent les 25 CT pour sélectionner l’époque. La correction est exécutée sur CPU, sans passage supplémentaire du détecteur.', '',
        '| Modèle | Paramètres ajoutés | F1 macro tune | Partiel | Coût CPU p50 (ms) |','|---|---:|---:|---:|---:|']
    for name,r in geometry['candidates'].items():
        m=r['metrics']['coverage'];t.append(row([name,r['parameters'],fmt(m['macro']),fmt(m['by_class']['1']),fmt(r['latency']['median_ms'])]))
    t+=['','## Piste C – calibration et logique à seuils','','On compare ajustements des logits, seuils ordinaux par classe et par organe, et règle légère combinant présence et incertitude. Validation croisée groupée par sujet, cinq plis sur les 25 CT. L’identité reste préférable ; la calibration réglée sur tous les CT semble parfois meilleure mais ne généralise pas aux plis tenus à l’écart. Cette piste est rejetée. Voir aussi la référence primaire [Guo et al., 2017](https://proceedings.mlr.press/v70/guo17a.html) pour la calibration des réseaux.', '',
        '| Méthode | F1 hors pli | F1 réglage complet | Temps CPU (µs) |','|---|---:|---:|---:|']
    for name,r in calibration['methods'].items():
        full=r.get('full_tune',r.get('full',r.get('fit',{})))
        t.append(row([name,fmt(r['oof']['macro']),fmt(full.get('macro')),fmt(calibration['median_single_scan_cpu_microseconds'].get(name))]))
    t+=['','## Piste D – combinaison et mémoire','','On teste la moyenne probabiliste des deux familles avec poids tête de 0,25/0,50/0,75 sur le réglage. Meilleur mélange figé : '+str(protocol['selected_mixture']['head_weight'])+' pour distillation et complément pour '+protocol['selected_mixture']['geometry']+'. Ce candidat augmente légèrement les paramètres car il conserve une seconde tête. On teste aussi la fusion Conv/BN, le stockage FP16 et channels-last sur la tête distillée. Les critères de non-infériorité de réglage sont fixés avant confirmation : perte AP50/AP75 ≤ 0,015, HU ≤ 0,005, couverture ≤ 0,01 et pic mémoire inférieur.', '',
        '| Précision, 25 CT | AP50 | AP75 | F1 couverture | F1 HU | p50 ms | Pic Mio |','|---|---:|---:|---:|---:|---:|---:|']
    for name,r in precision['results'].items():
        m=r['metrics'];t.append(row([name,fmt(m['ap3d']['0.5']['mean']),fmt(m['ap3d']['0.75']['mean']),fmt(m['coverage']['macro']),fmt(m['hu']['macro']),fmt(r['p50_ms']),fmt(r['peak_mib'])]))
    t+=['', '## Confirmation indépendante', '',
        f"{confirmation['subjects']} CT, GPU {confirmation['gpu']}, PyTorch {confirmation['torch']}. {known_ct} CT contiennent au moins un organe cible avec masque non vide, supports AP {known} pour foie, rein gauche, rein droit et rate. Les {60-known_ct} autres CT restent utiles pour HU et temps. On rapporte tous les candidats figés. Latence de traitement après lecture inclut préparation native, HU, GPU, NMS, reconstruction et éventuelle tête supplémentaire. Le temps total comprend le décodage NIfTI. Modèle chargé avant mesure, premier CT exclu, pic mémoire allouée par PyTorch avec chaque modèle isolé.", '',
        '| Candidat | AP50 | AP75 | F1 couverture | F1 HU | F1 stress | p50 traitement ms | p95 ms | p50 total ms | Pic Mio | Paramètres |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name in names:
        r=result[name];m=r['metrics'];t.append(row([name,fmt(m['ap3d']['0.5']['mean']),fmt(m['ap3d']['0.75']['mean']),fmt(m['coverage']['macro']),fmt(m['hu']['macro']),fmt(r['stress_coverage']['macro']),fmt(r['p50_ms'][1]),fmt(r['p95_ms'][1]),fmt(r['p50_ms'][2]),fmt(r['peak_mib']),r['parameters']]))
    t+=['','### Latence intercalée, deux répétitions par CT','','On charge chaque CT une seule fois puis on exécute tous les candidats dans un ordre aléatoire différent par répétition (graine 2038). Le premier CT est exclu. Les modèles sont résidents simultanément ; cette mesure compare le coût de traitement sans effet de lecture ou d’ordre fixe, tandis que le pic VRAM ci-dessus reste mesuré avec un seul modèle isolé.','',
        '| Candidat | p50 ms | p95 ms | Δ médian apparié vs référence (ms) |','|---|---:|---:|---:|']
    for name in names:
        l=latency['results'][name];t.append(row([name,fmt(l['p50_ms']),fmt(l['p95_ms']),fmt(l['paired_median_delta_ms'])]))
    t+=['','![F1 de couverture](couverture_confirmation.png)','','| Candidat | Couvert | Partiel | Hors champ | F1 macro |','|---|---:|---:|---:|---:|']
    for name in names:
        m=result[name]['coverage_detail'];t.append(row([name,*map(fmt,classes(m)),fmt(m['macro'])]))
    t+=['','![Matrices de confusion](confusions_couverture.png)','','### Robustesse à des troncatures supplémentaires','','| Candidat | Retrait inférieur 15 % | Retrait supérieur 15 % | Retrait inférieur 60 % | Macro combiné |','|---|---:|---:|---:|---:|']
    for name in names:
        r=result[name];t.append(row([name,*[fmt(r['stress_by_variant'][k]['macro']) for k in ('remove_first_15pct','remove_last_15pct','remove_first_60pct')],fmt(r['stress_coverage']['macro'])]))
    t+=['','![Compromis et stress](compromis_et_stress.png)','','### Contrôle de conservation des sorties','','Égalité exacte évaluée sur chaque situation standard et stress, avant filtrage des boîtes par couverture. Une variation FP16 fusionnée peut modifier légèrement les coordonnées ; seuls les bras packed permettent une garantie d’identité stricte. Les AP du tableau portent sur les boîtes brutes afin d’isoler la localisation.', '',
        '| Candidat | Détections exactes | Logits HU exacts | Classes HU exactes |','|---|---:|---:|---:|']
    for name in names:
        e=result[name]['equivalence'];t.append(row([name,*[f"{e[k]}/{e['cases']}" for k in ('detection_exact','hu_logits_exact','hu_argmax_exact')]]))
    t+=['','### Intervalles bootstrap appariés','','500 tirages par sujet, graines 2034 et 2037. Intervalles exploratoires à 95 %, sans correction de multiplicité. Un intervalle contenant zéro ne démontre pas de différence.', '',
        '| Candidat | Δ F1 couverture [IC95] | Δ F1 stress [IC95] | Δ AP50 [IC95] | Δ F1 HU [IC95] |','|---|---|---|---|---|']
    def interval(r): return f"{fmt(r['delta'])} [{fmt(r['ci95'][0])} ; {fmt(r['ci95'][1])}]"
    for name,r in confirmation['paired_bootstrap'].items():
        t.append(row([name,interval(r['coverage_f1']),interval(confirmation['paired_stress'][name]),interval(r['ap50']),interval(r['hu_f1'])]))
    t+=['','### Analyse des erreurs et des organes','','| Candidat | F1 foie | F1 rein gauche | F1 rein droit | F1 rate | Boîtes hors champ brutes | Après filtre | Boîtes visibles conservées |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for name in names:
        r=result[name];b=r['simulated_coverage_boxes'];t.append(row([name,*[fmt(r['coverage_detail']['by_organ'][o]['macro']) for o in ('liver','kidney_left','kidney_right','spleen')],f"{b['outside_boxes']}/{b['outside']}",b['outside_boxes_after_gate'],f"{b['visible_boxes_after_gate']}/{b['visible']}"]))
    if examples_available:
        t+=['','### Exemples visuels', '', 'Trois cas sélectionnés après évaluation pour illustrer une correction, une erreur résiduelle et un avantage de la géométrie. Les rectangles proviennent des boîtes déjà évaluées ; les images sont tirées directement des volumes tronqués. Les exemples sont illustratifs, pas une estimation de fréquence.', '', '![Exemples réels de couverture](exemples_couverture.png)']
    t+=['','## Bilan','','Le meilleur F1 standard observé correspond à '+best+' ('+fmt(result[best]['coverage_detail']['macro'])+'), le meilleur sur les troncatures supplémentaires à '+best_stress+' ('+fmt(result[best_stress]['stress_coverage']['macro'])+'). La tête distillée modifie quatre tenseurs seulement et conserve la taille du modèle. La version fusionnée réduit la mémoire allouée mais les différences numériques de localisation et de qualité doivent être considérées séparément. On compare donc les profils selon les critères de couverture, AP, HU et coût.', '',
        'Les 372 situations organe connues du protocole standard comprennent 258 couvertes, 55 partielles, 59 hors champ. Les 372 situations connues du stress comprennent 216 couvertes, 76 partielles et 80 hors champ. Ces supports expliquent pourquoi la macro F1 par variante dépend aussi de la fréquence des classes.', '',
        'La configuration distill40 est le choix principal pour conserver strictement la localisation et les sorties HU dans le protocole standard. Son gain macro est confirmé par l’intervalle bootstrap apparié ; le F1 partiel progresse aussi. La version distill40_fused constitue le profil de faible mémoire : mêmes AP et classes HU sur cette cohorte, mais une légère modification numérique des boîtes et logits. Les corrections géométriques résistent fortement aux retraits supplémentaires, notamment du côté inférieur, alors que leur F1 standard baisse. Le mélange est un compromis pour divers types de troncatures, mais son gain standard reste incertain. Aucun réentraînement du détecteur n’a été nécessaire.', '',
        'La couverture reste une estimation de la fraction de masque connue conservée en simulation. Un masque vide d’origine ne permet pas de trancher entre organe absent, hors champ et annotation manquante. Les corruptions HU sont simulées, pas des défauts cliniques annotés. Un modèle à boîte 3D unique par organe et des troncatures axiales uniquement limitent les conclusions. Les résultats des 60 CT sont destinés à la confirmation : tout nouveau réglage à partir de ces observations nécessiterait de nouveaux sujets. Les 109 CT de test officiel restent intacts.', '',
        '## Reproduction', '', '```bash', 'p=../prjiav-local','r=$p/coverage-research','o=$p/fast-filter-v1','d=$p/external/datasets/dense-matched','base=$o/transfer-n/weights/best.pt','joint=$o/joint-v3-final/joint.pt',
        'python -m scripts.coverage_head_cache "$p/dense-cohort" "$d/partitions.json" "$base" "$joint" "$r/head-cache" --subjects 128',
        'python -m scripts.train_coverage_head "$r/head-cache" "$joint" "$r/head-train" --epochs 80 --lr .001',
        'python -m scripts.coverage_geometry "$r/head-cache/train.jsonl.gz" "$r/head-cache/tune.jsonl.gz" "$d/partitions.json" "$r/geometry" --seed 2032',
        'python -m scripts.coverage_calibration "$p/joint-research/sampling" "$r/calibration-expanded"',
        'python -m scripts.coverage_precision "$p/dense-cohort" "$d/partitions.json" "$base" "$joint" "$r/head-train/distill.pt" "$r/precision"',
        'python -m prjiav.stage_zip ../Totalsegmentator_dataset_v300.zip "$r/confirmation" --train 0 --val 60 --seed 2036 --exclude-manifest "$p/dense-cohort/manifest.json" --exclude-manifest "$p/pilot-cohort/manifest.json" --exclude-manifest "$p/hu-extra-holdout/manifest.json" --exclude-manifest "$o/joint-confirmation/manifest.json" --exclude-manifest "$p/joint-research/confirmation/manifest.json"',
        'python -m scripts.coverage_freeze "$r" "$base" "$joint" "$r/protocol.json"',
        'python -m scripts.coverage_confirmation "$r/confirmation" "$base" "$joint" "$r/protocol.json" "$r/confirmed"',
        'python -m scripts.coverage_latency "$r/confirmation" "$base" "$joint" "$r/protocol.json" "$r/latency.json" --repeats 2',
        'python -m scripts.coverage_inference "$SCAN" "$base" "$joint" "$r/protocol.json" --candidate distill40',
        'python -m scripts.report_coverage "$r" ../Rapport_PRJIAV/filtre_yolo/couverture', 'python -m unittest discover -s tests -v', '```','',
        'SHA256 manifeste : `'+protocol['manifest_sha256']+'`.', '', 'SHA256 protocole : `'+hashlib.sha256((root/'protocol.json').read_bytes()).hexdigest()+'`.', '', 'SHA256 checkpoint initial : `'+protocol['checkpoint_sha256']+'`.', '',
        'Environnement : Python 3.12.10, PyTorch 2.9.1+cu128, Ultralytics 8.3.228, NumPy 2.5.4, nibabel 5.5.0, OpenCV 5.1.0.95. Scans, poids, logs et sorties par cas restent hors Git. Source [TotalSegmentator v3](https://zenodo.org/records/22688904).']
    report='\n'.join(t)+'\n';(out/'Recherche_couverture.md').write_text(report,encoding='utf-8')
    import markdown
    html=markdown.markdown(report,extensions=['tables','fenced_code'])
    images=['couverture_confirmation.png','confusions_couverture.png','compromis_et_stress.png','courbes_reglage.png']
    if examples_available: images.append('exemples_couverture.png')
    for image in images:
        html=html.replace('src="'+image+'"','src="data:image/png;base64,'+base64.b64encode((out/image).read_bytes()).decode()+'"')
    style='body{font:16px/1.6 system-ui,sans-serif;max-width:1120px;margin:40px auto;padding:0 24px;color:#172e3e} h1,h2{color:#21526f} h2{margin-top:42px;border-bottom:1px solid #d6e0e6} table{width:100%;border-collapse:collapse;font-size:14px} th,td{padding:8px;border-bottom:1px solid #d6e0e6;text-align:right} th:first-child,td:first-child{text-align:left} th{background:#e8f1f5} img{max-width:100%;height:auto} pre{overflow:auto;background:#edf3f7;padding:15px} code{overflow-wrap:anywhere} a{color:#206391}'
    (out/'Recherche_couverture.html').write_text('<!doctype html><html lang="fr"><meta charset="utf-8"><title>Recherche couverture YOLO</title><style>'+style+'</style><body>'+html+'</body></html>',encoding='utf-8')


if __name__=='__main__':
    main()
