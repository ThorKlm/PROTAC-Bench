"""Figures for the reproduced suite: one per core experiment, read from results/.

The default run writes five figures, one per core experiment; the search half of
experiment 3 (hyperparameter search) renders only under --hpo, so its figure is
written there."""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R, OUT = 'results', 'results/figures'
plt.rcParams.update({'figure.dpi': 150, 'font.size': 8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': 0.25,
                     'grid.linewidth': 0.5, 'legend.frameon': False,
                     'savefig.bbox': 'tight'})
C = ['#1f4e79', '#c0504d', '#4f81bd', '#9bbb59', '#8064a2']

def load(name):
    p = os.path.join(R, name)
    return json.load(open(p)) if os.path.exists(p) else None

def save(fig, name):
    p = os.path.join(OUT, name)
    # drop the embedded PDF creation timestamp so the output is byte-reproducible
    fig.savefig(p, metadata={'CreationDate': None}); plt.close(fig); print('wrote', p)

def resource():
    c = load('corpus.json')
    comp = (c or {}).get('target_family', {}).get('composition')
    if not comp: return
    items = sorted(comp.items(), key=lambda z: z[1])
    fig, ax = plt.subplots(figsize=(4.0, 3.2))
    y = np.arange(len(items))
    ax.barh(y, [n for _, n in items], color=C[0])
    ax.set_yticks(y); ax.set_yticklabels([k for k, _ in items], fontsize=6)
    ax.set_xlabel('targets evaluable under LOTO')
    save(fig, 'resource.pdf')

def protocol_ladder():
    pr, dd, rt = load('protocols.json'), load('cell_1000.json'), load('retained_65.json')
    if not (pr and dd and rt): return
    rows = [(k, pr['aggregate'][k]['pooled_mean'], pr['aggregate'][k]['across_seed_sd'])
            for k in sorted(pr['aggregate'])]
    rows += [('loto_retained', rt['macro_auroc'], rt['target_se']),
             ('loto_dedup', dd['macro_auroc'], dd['target_se'])]
    sw = load('similarity_sweep.json')  # second panel: the similarity-resolution sweep
    fig, axes = plt.subplots(1, 2 if sw else 1, figsize=(7.4 if sw else 4.4, 2.6))
    ax = axes[0] if sw else axes
    x = np.arange(len(rows))
    ax.bar(x, [r[1] for r in rows], yerr=[r[2] for r in rows], capsize=2,
           color=[C[0]] * (len(rows) - 2) + [C[1], C[1]])
    ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], rotation=35, ha='right')
    ax.axhline(0.5, color='k', lw=0.6, ls=':'); ax.set_ylabel('AUROC')
    if sw:
        thr = [float(t) for t in sw['_meta']['thresholds']]
        for i, (key, lab) in enumerate((('random_cv_retained', 'random CV'),
                                        ('scaffold_cv_retained', 'scaffold CV'),
                                        ('loto_retained', 'LOTO'))):
            fg = sw[key]['frac_ge']
            axes[1].plot(thr, [fg[str(t)] for t in thr], marker='o', ms=3, lw=1,
                         color=C[i], label=lab)
        axes[1].set_xlabel('max Tanimoto ceiling'); axes[1].set_ylabel('fraction at or above')
        axes[1].legend(fontsize=6)
    save(fig, 'protocol_ladder.pdf')

def architecture_panel():
    names = ('cell_1000', 'xgb_morgan', 'knn_morgan', 'chemberta', 'morgan_esm',
             'gin', 'bond_mpnn')
    ds = [(n, load(f'{n}.json')) for n in names]
    ds = [(n, d) for n, d in ds if d and not d.get('absent')]
    if not ds: return
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    x = np.arange(len(ds))
    ax.bar(x, [d['macro_auroc'] for _, d in ds], yerr=[d['target_se'] for _, d in ds],
           capsize=2, color=C[0])
    ax.set_xticks(x)
    # bond-MPNN is a simplified undirected bond-message net; a display label, not a stored key
    lbl = lambda n, d: ((d.get('_meta') or {}).get('model')
                        or (d.get('spec') or {}).get('architecture') or n)
    ax.set_xticklabels(['bond-MPNN\n(undirected)' if lbl(n, d) == 'bond-MPNN' else lbl(n, d)
                        for n, d in ds], rotation=20, ha='right')
    ax.axhline(0.5, color='k', lw=0.6, ls=':'); ax.set_ylabel('macro AUROC')
    save(fig, 'architecture_panel.pdf')

def hpo():
    d = load('hpo_trials.json')
    ph = (d or {}).get('per_head')
    if not ph: return
    heads = sorted(ph)
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    x, wd = np.arange(len(heads)), 0.4
    ax.bar(x - wd / 2, [ph[h]['mean_auroc'] for h in heads], wd, color=C[0], label='mean')
    ax.bar(x + wd / 2, [ph[h]['max_auroc'] for h in heads], wd, color=C[1], label='max')
    ax.set_xticks(x); ax.set_xticklabels(heads, rotation=20, ha='right')
    ax.set_ylabel('trial AUROC'); ax.legend()
    save(fig, 'hpo.pdf')

def contribution_budget():
    fs = sorted(glob.glob(f'{R}/cell_[01][01][01][01].json'))
    pts = [(0, 'cell_1110'), (1, 'fewshot_k1'), (3, 'fewshot_k3'),
           (5, 'cell_1111'), (10, 'fewshot_k10')]
    fd = [(k, load(f'{f}.json')) for k, f in pts]; fd = [(k, d) for k, d in fd if d]
    if not (fs and fd): return
    cells = [(os.path.basename(p)[5:9], json.load(open(p))) for p in fs]
    cells.sort(key=lambda z: z[1]['macro_auroc'])
    lab = ['morgan', 'warhead', 'admet', 'shots']
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.8))
    x = np.arange(len(cells))
    a1.bar(x, [d['macro_auroc'] for _, d in cells], yerr=[d['target_se'] for _, d in cells],
           capsize=2, color=C[2])
    a1.set_xticks(x)
    a1.set_xticklabels(['+'.join(l for l, b in zip(lab, c) if b == '1') or 'none'
                        for c, _ in cells], rotation=40, ha='right', fontsize=6)
    a1.set_ylabel('macro AUROC')
    a2.errorbar([k for k, _ in fd], [d['macro_auroc'] for _, d in fd],
                yerr=[d['target_se'] for _, d in fd], marker='o', ms=3, lw=1,
                capsize=2, color=C[0])
    a2.set_xlabel('labelled shots per target'); a2.set_ylabel('macro AUROC')
    save(fig, 'contribution_budget.pdf')

def calibration():
    c = load('calibration.json')
    if not c: return
    ps = c['per_seed']; s0 = list(ps)[0]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.6, 2.5))
    nb = len(ps[s0]['reliability_raw'])
    xs, ys = [], []
    for i in range(nb):
        mp = [ps[s]['reliability_raw'][i]['mean_p'] for s in ps
              if ps[s]['reliability_raw'][i]['n']]
        ob = [ps[s]['reliability_raw'][i]['obs'] for s in ps
              if ps[s]['reliability_raw'][i]['n']]
        if mp: xs.append(np.mean(mp)); ys.append(np.mean(ob))
    a1.plot([0, 1], [0, 1], color='k', lw=0.6, ls=':')
    a1.plot(xs, ys, marker='o', ms=3, lw=1, color=C[0])
    a1.set_xlabel('predicted probability'); a1.set_ylabel('observed rate')
    cov = sorted(ps[s0]['coverage_raw'], key=float)
    a2.plot([float(k) for k in cov],
            [np.mean([ps[s]['coverage_raw'][k]['error_rate'] for s in ps]) for k in cov],
            marker='o', ms=3, lw=1, color=C[1])
    a2.set_xlabel('coverage'); a2.set_ylabel('error rate')
    save(fig, 'calibration.pdf')

FIGURES = (resource, protocol_ladder, architecture_panel, contribution_budget,
           calibration, hpo)

def main():
    os.makedirs(OUT, exist_ok=True)
    for f in FIGURES: f()

if __name__ == '__main__':
    main()
