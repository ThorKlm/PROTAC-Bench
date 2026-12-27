"""Manuscript figures from the same-run artefacts."""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.seeds import CANONICAL, STUDY

R = Path('results')
OUT = R / 'figures'
SEEDS = tuple(map(str, CANONICAL))
BLUE, LIGHT_BLUE, ORANGE, LIGHT_ORANGE, GREY = (
    '#2166AC', '#92C5DE', '#E08214', '#FDD49E', '#999999')
# the fourth rung is the primary cohort, whose only exclusion that moves a
# training row on a target-held-out fold is the SMILES rule (src.cohort
# CONSTITUENT_EFFECT), so the label names that rule and not a plural set
PROTOCOLS = ('Random CV', 'Scaffold CV', 'LOTO', 'LOTO + compound dedup')
COLORS = (BLUE, LIGHT_BLUE, ORANGE, LIGHT_ORANGE)
# every figure and the figure_statistics key holding the values it draws; main()
# asserts the mapping is onto, so a figure cannot be added without its statistics
FIGURE_STATISTICS = {
    'protocol_ladder.pdf': 'protocols', 'equivalence.pdf': 'equivalence',
    'contribution_budget.pdf': 'contributions', 'hpo_trials.pdf': 'hpo_trials',
    'hpo.pdf': 'hpo', 'calibration.pdf': 'calibration', 'lofo.pdf': 'lofo',
}
ARMS = {
    'cell_1000': 'RF / Morgan', 'xgb_morgan': 'XGBoost / Morgan',
    'knn_morgan': 'kNN / Morgan', 'chemberta': 'RF / ChemBERTa',
    'morgan_esm': 'RF / Morgan + ESM-2', 'gin': 'GIN',
    'bond_mpnn': 'Bond-MPNN'
}
plt.rcParams.update({
    'font.size': 11, 'font.family': 'sans-serif',
    'axes.linewidth': 1.2, 'xtick.major.width': 1, 'ytick.major.width': 1,
    'axes.spines.top': False, 'axes.spines.right': False,
    'figure.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.1,
    'pdf.fonttype': 42, 'ps.fonttype': 42
})


def load(name):
    with (R / name).open() as f:
        d = json.load(f)
    if not isinstance(d, dict) or not d or d.get('absent'):
        raise ValueError(f'Incomplete result: {name}')
    return d


def save(fig, name):
    fig.savefig(OUT / name, metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)
    print('wrote', OUT / name)


def panel(ax, letter, title):
    ax.set_title(f'{letter}  {title}', loc='left', fontweight='bold', fontsize=11, pad=8)


def matrix(rows, targets, field=None):
    if set(rows) != set(SEEDS):
        raise ValueError('Noncanonical figure seeds')
    if not targets or any(not set(targets) <= set(rows[s]) for s in SEEDS):
        raise ValueError('Incomplete figure targets')
    a = np.array([[rows[s][t][field] if field else rows[s][t]
                   for t in targets] for s in SEEDS], float)
    if not np.isfinite(a).all():
        raise ValueError('Nonfinite figure value')
    return a


def common_targets(ds):
    sets = [set(d['per_seed'][s]) for d in ds for s in SEEDS]
    targets = sorted(set.intersection(*sets))
    if len(targets) < 2:
        raise ValueError('Fewer than two common targets')
    return targets


def summary(a):
    """Both dispersions of a (seed x target) block, named apart.

    seed_sd is the spread of the per-seed macro values: a dispersion of the
    estimate across seeds, not the sampling uncertainty of the estimand.
    target_se is the target-clustered standard error of the seed-averaged
    per-target values, the same estimand and estimator as src.engine.run's
    target_se, and is what the error bars draw wherever a target axis exists."""
    values = a.mean(axis=1)
    per_target = a.mean(axis=0)
    n = a.shape[1]
    return dict(mean=float(values.mean()), seed_sd=float(values.std(ddof=1)),
                per_target_sd=float(per_target.std(ddof=1)),
                target_se=float(per_target.std(ddof=1) / n ** 0.5),
                n_targets=n, n_seeds=a.shape[0],
                per_seed_mean=values.tolist())


def protocol_ladder():
    ref = load('cell_1000.json')
    targets = sorted(ref['per_target'])
    data = {}
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.6, 4.1),
                                gridspec_kw={'width_ratios': [1.6, 1]})
    for i, (name, stem, ordinary) in enumerate((
        ('RF / Morgan', 'cell_1000', 'retained'),
        ('XGBoost / Morgan', 'xgb_morgan', 'xgb_morgan__retained')
    )):
        pr = load(('protocols' if i == 0 else 'protocols_xgb') + '.json')['per_seed']
        rows = [matrix({s: pr[k][s]['per_target'] for s in SEEDS}, targets)
                for k in ('random_retained', 'scaffold_retained')]
        rows += [matrix(load(n + '.json')['per_seed'], targets, 'auroc')
                 for n in (ordinary, stem)]
        data[name] = {}
        for j, (label, values, color) in enumerate(zip(PROTOCOLS, rows, COLORS)):
            stats = summary(values)
            data[name][label] = stats
            x = i + (j-1.5)*.19
            # the error bar is the target-clustered standard error, which is the
            # uncertainty of the estimand; seed_sd is recorded beside it
            m, sd = stats['mean'], stats['target_se']
            a.bar(x, m, .17, yerr=sd, color=color, edgecolor='black',
                  linewidth=.6, capsize=2, label=label if i == 0 else None)
            a.scatter(x + np.linspace(-.055, .055, len(targets)), values.mean(axis=0),
                      s=8, c=color, edgecolors='black', linewidths=.2, alpha=.55, zorder=5)
            a.text(x, m+sd+.02, f'{m:.3f}', ha='center', fontsize=8, fontweight='bold')
    panel(a, 'A', 'Performance across protocols')
    a.axhline(.5, color=GREY, ls='--', lw=.6)
    a.set_xticks([0,1], list(data))
    a.set_ylim(0, 1.12)
    a.set_ylabel('Macro AUROC')
    a.legend(fontsize=8, loc='lower center', ncol=2, framealpha=.9)
    a.set_xlabel(f'{len(targets)} targets, {len(SEEDS)} seeds; '
                 f'mean ± target-clustered SE')
    sim = load('similarity.json')['primary_cohort']
    if sim['targets'] != targets or sim['cv_seed'] != CANONICAL[0]:
        raise ValueError('Similarity cohort or seed mismatch')
    simstats = {}
    for key, label, color in zip(('random_cv_retained', 'scaffold_cv_retained',
                                 'loto_retained', 'loto_dedup'), PROTOCOLS, COLORS):
        row = sim['series'][key]
        v = np.asarray(row['values'], float)
        if len(v) != row['n'] or not np.isfinite(v).all() or np.any((v<0)|(v>1)):
            raise ValueError('Invalid similarity values')
        simstats[label] = dict(n=len(v), mean=float(v.mean()), median=float(np.median(v)),
                               max=float(v.max()), frac_eq_1=float((v==1).mean()),
                               frac_ge_090=float((v>=.9).mean()))
        b.hist(v, bins=np.linspace(0,1,40), density=True, histtype='step',
               linewidth=1.5, color=color, label=f'{label} ({v.mean():.3f})')
    sizes = {v['n'] for v in simstats.values()}
    if len(sizes) != 1:
        raise ValueError('Unequal similarity denominators')
    panel(b, 'B', 'Train-test molecular overlap')
    b.set(xlabel='Max Tanimoto to nearest training neighbour', ylabel='Density', xlim=(0,1))
    b.legend(fontsize=8, title='Mean Tanimoto', framealpha=.9)
    b.text(.5, -.24, f'{sizes.pop()} test records; CV seed {sim["cv_seed"]}',
           transform=b.transAxes, ha='center', fontsize=8)
    fig.tight_layout()
    save(fig, 'protocol_ladder.pdf')
    return dict(targets=targets, performance=data, similarity=simstats,
                error_bar='target_se, the target-clustered standard error of the '
                          'seed-averaged per-target AUROCs over the drawn '
                          'targets; seed_sd is recorded per bar beside it and is '
                          'not drawn')


def equivalence():
    eq = load('equivalence.json')
    ref, m = eq['reference'], eq['sesoi']
    rows = sorted(eq['comparisons'], key=lambda r: r['delta'])
    names = [r['comparison'].removesuffix('_vs_' + ref) for r in rows]
    if ref != 'cell_1000' or set(names) != set(ARMS)-{ref}:
        raise ValueError('Incomplete equivalence panel')
    n = {r['n_targets'] for r in rows}
    if len(n) != 1:
        raise ValueError('Unequal equivalence cohorts')
    n_targets = n.pop()
    fig, ax = plt.subplots(figsize=(7.5,3.8))
    y = np.arange(len(rows))
    ax.axvspan(-m, m, color=LIGHT_BLUE, alpha=.45, lw=0)
    ax.axvline(0, color=GREY, ls='--', lw=.8)
    for yi, r in zip(y, rows):
        lo, hi = r['ci90']
        verdict = 'equivalent' if lo > -m and hi < m else (
            'different' if lo > m or hi < -m else 'inconclusive')
        if r['verdict'] != verdict:
            raise ValueError('Equivalence verdict mismatch')
        ax.hlines(yi, lo, hi, color=BLUE, lw=1.2)
        ax.plot(r['delta'], yi, 'o', color=BLUE, mec='black', mew=.5, ms=5)
        ax.text(1.035, yi, verdict.capitalize(), transform=ax.get_yaxis_transform(),
                va='center', fontsize=9)
    limit = max(m*1.35, max(abs(v) for r in rows for v in r['ci90'])*1.12)
    ax.set_xlim(-limit,limit)
    ax.set_yticks(y, [ARMS[k] for k in names])
    ax.set_xlabel(f'Paired Δ AUROC vs RF / Morgan (90% interval; margin ±{m:g})')
    ax.set_title(f'{n_targets} targets, {len(SEEDS)} seeds; target-clustered intervals', fontsize=9)
    fig.subplots_adjust(left=.30,right=.78,bottom=.18)
    save(fig, 'equivalence.pdf')
    drawn = {names[i]: dict(delta=r['delta'], ci90=r['ci90'], verdict=r['verdict'])
             for i, r in enumerate(rows)}
    return dict(reference=ref, sesoi=m, n_targets=n_targets,
                error_bar='ci90, the target-clustered percentile interval '
                          'results/equivalence.json carries, drawn verbatim',
                order=names, comparisons=drawn,
                verdicts={v: sum(d['verdict'] == v for d in drawn.values())
                          for v in ('equivalent', 'inconclusive', 'different')},
                n_comparisons=len(drawn))


def contribution_budget():
    cells = {key: load(f'cell_{key}.json') for key in
             ('1000','1001','1010','1011','1100','1101','1110','1111')}
    targets = common_targets(list(cells.values()))
    scores = {k: matrix(d['per_seed'], targets, 'auroc') for k,d in cells.items()}
    gains = {k: scores[k] - matrix(d['per_seed'], targets, 'zero_shot_auroc')
             for k,d in cells.items() if k.endswith('1')}
    # Panel A carries the two zero-shot cell differences alone: both are
    # differences of full-query AUROCs between two cells on one query set, so one
    # axis describes them. The few-shot factor is a within-cell matched-query
    # gain, a different estimand on a smaller query set, and it is drawn on
    # panel B's own axis rather than beside them. Keyed on the factor names used
    # everywhere else; the axis labels, which contain newlines, are carried
    # separately so they never enter a dict key and thence a flattened field
    # path in the reproduction document.
    factors = {
        'admet_ai': np.mean([scores['1010']-scores['1000'], scores['1110']-scores['1100']], axis=0),
        'activity_transfer': np.mean([scores['1100']-scores['1000'], scores['1110']-scores['1010']], axis=0)
    }
    FACTOR_LABELS = {'admet_ai': 'ADMET-AI', 'activity_transfer': 'Activity\ntransfer'}
    fig, (a,b) = plt.subplots(1,2,figsize=(12.6,3.8))
    fstats = {}
    for i, (name, values) in enumerate(factors.items()):
        s = fstats[name] = summary(values)
        m, sd = s['mean'], s['target_se']
        a.bar(i,m,width=.65,yerr=sd,capsize=4,color=COLORS[i],edgecolor='black',linewidth=.6)
        a.scatter(i+np.linspace(-.18,.18,len(targets)),values.mean(axis=0),
                  s=12,c='black',alpha=.5,zorder=5)
        a.annotate(f'{m:+.4f}', (i,max(0,m+sd,values.mean(axis=0).max())), xytext=(0,5), textcoords='offset points',
                   ha='center',fontweight='bold',fontsize=8)
    a.set_xticks(range(len(factors)),[FACTOR_LABELS[k] for k in factors])
    a.set_ylabel('Paired Δ AUROC (full query set)')
    a.axhline(0,color=GREY,lw=.7)
    a.set_xlabel(f'{len(targets)} common targets; {len(SEEDS)} seeds; '
                 f'mean ± target-clustered SE')
    a.margins(y=.16)
    panel(a,'A','Zero-shot cell differences')
    # the few-shot factor the panel no longer shares an axis with, reported as a
    # value rather than dropped: the same mean over the four k=5 cell gains
    fewshot_k5 = summary(np.mean(list(gains.values()), axis=0))

    ks = (1,3,5,10)
    band = [load(n+'.json') for n in ('fewshot_k1','fewshot_k3','cell_1111','fewshot_k10')]
    random = [load(f'fewshot_k{k}_random.json') for k in ks]
    shared = common_targets(band+random)
    kstats = {}
    for label, ds, color, marker in (('Probability-banded',band,BLUE,'o'),
                                     ('Random',random,ORANGE,'s')):
        stats = [summary(matrix(d['per_seed'],shared,'auroc') -
                         matrix(d['per_seed'],shared,'zero_shot_auroc')) for d in ds]
        kstats[label] = dict(zip(map(str,ks),stats))
        b.errorbar(ks,[s['mean'] for s in stats],yerr=[s['target_se'] for s in stats],
                   marker=marker,color=color,capsize=3,mec='black',mew=.5,lw=1.5,label=label)
    b.axhline(0,color=GREY,ls='--',lw=.8)
    b.set_xticks(ks)
    b.set(xlabel=f'Labelled shots per target ({len(shared)} common targets, '
                 f'{len(SEEDS)} seeds; mean ± target-clustered SE)',
          ylabel='Matched-query AUROC gain')
    b.legend(fontsize=8,framealpha=.9)
    panel(b,'B','Few-shot learning (matched query)')
    fig.tight_layout()
    save(fig,'contribution_budget.pdf')
    return dict(factor_targets=targets, factor_estimates=fstats,
                factor_definition='panel A: differences between two cells\' '
                                  'full-query zero-shot AUROCs on one query set. '
                                  'Panel B: within-cell gains against each '
                                  'cell\'s own matched zero-shot query set, a '
                                  'different estimand on a smaller query set, '
                                  'which is why the two no longer share an axis',
                fewshot_k5_matched_gain=dict(
                    fewshot_k5,
                    axis='panel B, at k=5 of the probability-banded series; not '
                         'a bar of panel A',
                    definition='the mean over the four k=5 cells of each cell\'s '
                               'AUROC less its own matched zero-shot AUROC, over '
                               'the panel A target set'),
                error_bar='target_se, the target-clustered standard error of the '
                          'seed-averaged per-target differences; seed_sd is '
                          'recorded beside every estimate and is not drawn',
                fewshot_targets=shared, fewshot=kstats)


def hpo_trials():
    d=load('hpo_trials.json')
    rows=d['completed_trials']
    if len(rows)!=d['n_completed'] or set(r['seed'] for r in rows)!=set(STUDY):
        raise ValueError('Incomplete HPO trials')
    params=('head_type','mol_encoder','prot_encoder','fragment_mode','normalize','activity_transfer')
    fig, axes=plt.subplots(2,3,figsize=(11.5,6.0),sharey=True)
    colors=('#FFD932','#FFA411','#0FB7FF','#4470FF')
    for ax,p in zip(axes.flat,params):
        cats=sorted({str(r['params'][p]) for r in rows})
        for i,(seed,phase) in enumerate((s,ph) for s in STUDY for ph in ('random','exploit')):
            rr=[r for r in rows if r['seed']==seed and r['phase']==phase]
            x=np.array([cats.index(str(r['params'][p])) for r in rr],float)
            offsets=np.random.RandomState(CANONICAL[0]).uniform(-.22,.22,len(rr))
            ax.scatter(x+offsets,[r['auroc'] for r in rr],s=4,alpha=.75,c=colors[i],
                       edgecolors='none',rasterized=True,label=f'Seed {seed} {phase}')
        ax.set_xticks(range(len(cats)),cats,rotation=35,ha='right',fontsize=8)
        ax.set_title(p,fontsize=10)
        ax.grid(axis='y',linestyle=':',linewidth=.4,alpha=.5)
    for ax in axes[:,0]:
        ax.set_ylabel('Screening AUROC')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=4,loc='lower center',fontsize=9,frameon=False)
    fig.tight_layout(rect=(0,.08,1,1))
    save(fig,'hpo_trials.pdf')
    # the panels draw one point per completed trial; the statistics record, per
    # parameter and per drawn category, the trials in it and their screening AUROC
    stats={}
    for p in params:
        cats=sorted({str(r['params'][p]) for r in rows})
        stats[p]={}
        for cat in cats:
            v=np.array([r['auroc'] for r in rows if str(r['params'][p])==cat],float)
            stats[p][cat]=dict(n=int(len(v)),mean=float(v.mean()),
                               median=float(np.median(v)),min=float(v.min()),
                               max=float(v.max()))
    return dict(parameters=list(params),n_completed_trials=len(rows),
                seeds=sorted(STUDY),
                phases=sorted({r['phase'] for r in rows}),
                by_parameter=stats,
                error_bar='none: the panels draw one point per completed trial '
                          'and no aggregate, so no dispersion is drawn',
                series='one series per (seed, phase), jittered on the categorical '
                       'axis with a fixed random state; the jitter is cosmetic and '
                       'carries no value')


def hpo():
    d=load('hpo_fanova.json')
    keys=d['consensus']['ranking']
    v=np.array([[d['per_study'][f'seed{s}']['fanova_importance'][k]*100
                 for k in keys] for s in STUDY])
    means,sd=v.mean(axis=0),v.std(axis=0,ddof=1)
    fig,(a,b)=plt.subplots(1,2,figsize=(12.6,4.0),gridspec_kw={'width_ratios':[1.2,1]})
    a.barh(range(len(keys)),means,xerr=sd,capsize=2,color=BLUE,edgecolor='black',linewidth=.6)
    a.set_yticks(range(len(keys)),keys,fontsize=8)
    a.invert_yaxis()
    for i,(m,e) in enumerate(zip(means,sd)):
        a.text(m+e+.35,i,f'{m:.1f}%',va='center',fontsize=8,fontweight='bold')
    a.set_xlim(0,max(means+sd)*1.17+1)
    a.set_xlabel(f'fANOVA importance (%); mean ± SD across {len(STUDY)} studies')
    panel(a,'A',f'All completed trials ({len(STUDY)} studies)')
    ref=load('cell_1000.json')['macro_auroc']
    rows=load('hpo_reevaluation.json')['configs']
    if len(rows)!=10 or any(r['n_seeds']!=len(SEEDS) for r in rows):
        raise ValueError('Incomplete HPO replay')
    x=np.array([r['search_objective'] for r in rows])
    y=np.array([r['reevaluated_auroc'] for r in rows])
    # the target-clustered SE of the re-evaluated value, as the artefact records
    # it; the screening objective is one seed over the screening cohort and
    # carries no interval, so none is drawn on that axis
    err=np.array([r['target_se'] for r in rows])
    # No identity line and no identity framing: the two axes are different
    # stages, hpo_reevaluation.json withholds their difference for that reason
    # (screening_difference), and shared limits on a square axis would draw the
    # diagonal the artefact declares absent (identity_line false). Each axis is
    # therefore scaled to its own data.
    xlo,xhi=x.min()-.025,x.max()+.025
    ylo=min((y-err).min(),ref)-.025
    yhi=max((y+err).max(),ref)+.025
    nsc=load('hpo_reevaluation.json')['screening_difference']['withheld']['targets']['search_objective']
    b.axhline(ref,ls=':',color='black',lw=.8,label=f'RF / Morgan ({ref:.3f})')
    for i,r in enumerate(rows):
        color=ORANGE if r['rank']==1 else BLUE
        b.errorbar(x[i],y[i],yerr=err[i],fmt='o',color=color,mec='black',
                   mew=.5,capsize=3,lw=.9)
        if r['rank']==1:
            b.annotate('1',(x[i],y[i]),xytext=(5,5),textcoords='offset points',fontsize=9)
    b.set(xlim=(xlo,xhi),ylim=(ylo,yhi),
          xlabel=f'Search objective AUROC ({nsc} screening targets, 1 seed)',
          ylabel=f'Expanded-cohort AUROC ({rows[0]["n_targets_evaluated"]} targets, '
                 f'{len(SEEDS)} seeds; ± target-clustered SE)')
    b.legend(fontsize=8,framealpha=.9)
    panel(b,'B','Expanded-cohort re-evaluation')
    fig.tight_layout()
    save(fig,'hpo.pdf')
    return dict(fanova_importance={k:dict(mean=float(m),study_sd=float(s))
                                  for k,m,s in zip(keys,means,sd)},
                fanova_error_bar=f'study_sd, the spread across the {len(STUDY)} '
                                 f'studies; no target-clustered interval exists '
                                 f'for an fANOVA importance',
                # panel B: the ten replayed configurations as drawn, each on its
                # two stage axes, and the reference line
                replay=dict(
                    reference_arm='cell_1000', reference_macro_auroc=ref,
                    n_screening_targets=nsc, n_screening_seeds=1,
                    n_reevaluation_targets=rows[0]['n_targets_evaluated'],
                    n_reevaluation_seeds=len(SEEDS),
                    identity_line=False,
                    shared_axis_limits=False, equal_aspect=False,
                    error_bar='target_se on the re-evaluation axis; the search '
                              'objective is a single-seed screening value and '
                              'carries no interval, so none is drawn on that axis',
                    configurations=[dict(rank=r['rank'],
                                         search_objective=r['search_objective'],
                                         reevaluated_auroc=r['reevaluated_auroc'],
                                         target_se=r['target_se'],
                                         seed_sd=r['seed_sd'])
                                    for r in rows],
                    axes_note='the two axes are different stages (screening '
                              'objective against expanded-cohort re-evaluation), '
                              'so their difference is withheld in '
                              'results/hpo_reevaluation.json. No identity line is '
                              'drawn and none is implied: the axes do not share '
                              'their limits and the panel is not square, so no '
                              'diagonal reads as equality'))


def calibration():
    cal=load('calibration.json')
    ps=cal['per_seed']
    if set(ps)!=set(SEEDS):
        raise ValueError('Noncanonical calibration seeds')
    fig,(a,b)=plt.subplots(1,2,figsize=(10,3.8))
    a.plot([0,1],[0,1],color=GREY,ls='--',lw=.8)
    stats={}
    for mode,color in (('raw',BLUE),('platt',ORANGE)):
        rr=[ps[s]['reliability_'+mode] for s in SEEDS]
        curve=[]
        for i in range(len(rr[0])):
            bins=[r[i] for r in rr if r[i]['n']]
            if not bins:
                continue
            x=np.mean([r['mean_p'] for r in bins])
            y=np.array([r['obs'] for r in bins])
            curve.append(dict(mean_p=float(x),obs=float(y.mean()),
                              seed_sd=float(y.std(ddof=1)) if len(y)>1 else None,
                              n_seeds=len(y)))
        a.plot([v['mean_p'] for v in curve],[v['obs'] for v in curve],
               'o-',color=color,ms=4,lw=1.5,label=mode.capitalize())
        for v in curve:
            if v['seed_sd'] is not None:
                a.errorbar(v['mean_p'],v['obs'],yerr=v['seed_sd'],fmt='none',
                           color=color,capsize=2,lw=.7)
        stats[mode]=curve
    a.set(xlim=(0,1),ylim=(0,1),
          xlabel=f'Mean predicted probability ({len(SEEDS)} seeds; '
                 f'± across-seed SD)',
          ylabel='Observed positive rate')
    a.legend(fontsize=9,framealpha=.9)
    panel(a,'A','Reliability')
    cov=sorted(ps[SEEDS[0]]['coverage_raw'],key=float)
    values=np.array([[ps[s]['coverage_raw'][k]['error_rate'] for k in cov] for s in SEEDS])
    means,sd=values.mean(axis=0),values.std(axis=0,ddof=1)
    b.errorbar(list(map(float,cov)),means,yerr=sd,fmt='o-',color=BLUE,capsize=3)
    b.set(xlabel=f'Coverage ({len(SEEDS)} seeds; ± across-seed SD)',
          ylabel='Error rate',xlim=(0,1.02),ylim=(0,1))
    panel(b,'B','Raw risk–coverage')
    fig.tight_layout()
    save(fig,'calibration.pdf')
    # both curves of panel A are the same fitted model's, as the artefact declares
    return dict(reliability=stats,coverage={k:dict(mean=float(m),seed_sd=float(e))
                                          for k,m,e in zip(cov,means,sd)},
                error_bar='seed_sd, the spread of the per-seed values at that '
                          'reliability bin or coverage level. A calibration bin '
                          'and a coverage level are pooled over targets, so no '
                          'target-clustered interval exists for either and the '
                          'bars are labelled as the seed dispersion they are',
                fitted_model=cal['fitted_model'])


def lofo():
    d=load('lofo.json')
    with open('data/lofo_folds.json') as f:
        folds=json.load(f)
    families=sorted(d['per_target'],key=lambda t:-d['per_target'][t])
    v=matrix(d['per_seed'],families,'auroc')
    means,sd=v.mean(axis=0),v.std(axis=0,ddof=1)
    y=np.arange(len(families))[::-1]
    fig,ax=plt.subplots(figsize=(6.3,max(3.8,.29*len(families)+1)))
    cmap=LinearSegmentedColormap.from_list('lofo_grad',[ORANGE,LIGHT_ORANGE,'#4DAC4A'])
    span=float(np.ptp(means))
    colors=cmap((means-means.min())/span if span else np.full(len(means),.5))
    ax.barh(y,means,xerr=sd,capsize=2,color=colors,edgecolor='black',linewidth=.6,height=.72)
    for yi,m,e in zip(y,means,sd):
        ax.text(m+e+.012,yi,f'{m:.3f}',va='center',fontsize=8,fontweight='bold')
    ax.set_yticks(y,[f'{f.replace("_"," ")} (n={len(folds[f]["targets"])})' for f in families],
                  fontsize=8)
    ax.set_xlim(0,max(1.12,float((means+sd).max())+.09))
    ax.set_xticks(np.arange(0,1.01,.2))
    ax.set_xlabel(f'Within-family pooled AUROC ({len(SEEDS)} seeds, '
                  f'mean ± across-seed SD)')
    ax.grid(axis='x',ls=':',lw=.5,color=GREY,alpha=.5)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig,'lofo.pdf')
    return dict(families={f:dict(mean=float(m),seed_sd=float(s),targets=folds[f]['targets'])
                          for f,m,s in zip(families,means,sd)},
                error_bar='seed_sd, the spread of the per-seed values of that '
                          'family. A bar is one pooled fold, so there is no '
                          'target axis within it to cluster over and the bars '
                          'are labelled as the seed dispersion they are',
                excluded_families=sorted(set(folds)-{'_meta'}-set(families)))


def main():
    OUT.mkdir(exist_ok=True)
    stats=dict(protocols=protocol_ladder())
    stats['equivalence']=equivalence()
    stats['contributions']=contribution_budget()
    stats['hpo_trials']=hpo_trials()
    stats['hpo']=hpo()
    stats['calibration']=calibration()
    stats['lofo']=lofo()
    # every figure drawn above carries the values it draws, by the declared map
    if sorted(stats)!=sorted(set(FIGURE_STATISTICS.values())):
        raise ValueError(f'figure statistics {sorted(stats)} are not the declared '
                         f'{sorted(set(FIGURE_STATISTICS.values()))}')
    missing=[f for f,k in FIGURE_STATISTICS.items() if not stats.get(k)]
    if missing:
        raise ValueError(f'figures with no recorded statistics: {missing}')
    stats['figures']=dict(FIGURE_STATISTICS)
    with (R/'figure_statistics.json').open('x') as f:
        json.dump(stats,f,indent=2,allow_nan=False)


if __name__ == '__main__':
    main()
