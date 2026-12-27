#!/usr/bin/env python
"""Graph prediction heads: GIN and a bond-message-passing network for PROTAC
degradation prediction.

Atom and bond featurisation, a 3-layer GIN and a bond-message-passing network,
leave-one-target-out training with early stopping, and one artefact per
architecture in the engine's schema. Requires torch, torch-geometric and a CUDA
device.
"""

import sys, os, json, argparse
from datetime import datetime
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.seeds import CANONICAL, seed_torch

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.data import Data, DataLoader
    from torch_geometric.nn import GINConv, global_mean_pool
except ImportError as e:
    raise ImportError('torch and torch-geometric are required for the graph '
                      'baselines; install from requirements.txt') from e

from rdkit import Chem
from sklearn.metrics import roc_auc_score, average_precision_score

from src.cohort import DEFINITION, load as load_cohort, masks, meta as cohort_meta
from src.engine import git_commit


def require_cuda():
    """A CUDA device is a stated requirement for the graph heads."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            'the graph heads (GIN, bond-MPNN) require a CUDA device; none is '
            'available.')


# The training regime of both graph architectures, declared once here and
# consumed by the model constructors, by train_gnn, by graph_split and by the
# loaders below, so no value is written twice. GRAPH_TRAIN is recorded in the
# _meta of both graph arms (merge) and of the graph protocol heads (script_05),
# which otherwise carried the input dimensions alone.
# the shard _meta fields that may legitimately differ between shards of one arm:
# when the shard was written and which seeds it covers. merge() requires every
# other field to agree across shards and keeps these per shard.
PER_SHARD_META = ('seeds', 'timestamp')

HIDDEN = 64
DEPTH = 3
LR = 1e-3
EPOCHS = 100
PATIENCE = 10
BATCH_SIZE = 64
INNER_SPLITS = 10

GRAPH_TRAIN = dict(
    hidden=HIDDEN, depth=DEPTH, lr=LR, epochs=EPOCHS, patience=PATIENCE,
    batch_size=BATCH_SIZE, inner_splits=INNER_SPLITS,
    optimizer='torch.optim.Adam at lr, its own default betas and eps, no weight '
              'decay and no schedule',
    loss='binary_cross_entropy_with_logits on the batch labels, unweighted',
    early_stopping='validation AUROC, maximised: the parameters of the best epoch '
                   'are kept and restored at the end, and training stops after '
                   'patience epochs without an improvement or at epochs, whichever '
                   'comes first. An epoch whose validation split carries one class '
                   'is skipped rather than scored, and a fold whose split never '
                   'carries two raises instead of scoring an unselected model',
    inner_validation=f'StratifiedGroupKFold(n_splits={INNER_SPLITS}, shuffle=True, '
                     f'random_state=seed), first split: one part of {INNER_SPLITS} '
                     f'of the fold\'s training rows is the validation set, grouped '
                     f'by canonical SMILES (so no compound is in both parts) and '
                     f'stratified on the label, with both classes required in each '
                     f'part',
)


# atom/bond featurization

ATOM_FEATURES = {
    'atomic_num': list(range(1, 119)),
    'degree': [0, 1, 2, 3, 4, 5],
    'formal_charge': [-2, -1, 0, 1, 2],
    'num_hs': [0, 1, 2, 3, 4],
    'hybridization': [
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2,
    ],
}

def one_hot(val, choices):
    enc = [0] * (len(choices) + 1)  # +1 for unknown
    if val in choices:
        enc[choices.index(val)] = 1
    else:
        enc[-1] = 1
    return enc


def atom_features(atom):
    return (one_hot(atom.GetAtomicNum(), ATOM_FEATURES['atomic_num']) +
            one_hot(atom.GetDegree(), ATOM_FEATURES['degree']) +
            one_hot(atom.GetFormalCharge(), ATOM_FEATURES['formal_charge']) +
            one_hot(atom.GetTotalNumHs(), ATOM_FEATURES['num_hs']) +
            one_hot(atom.GetHybridization(), ATOM_FEATURES['hybridization']) +
            [1 if atom.GetIsAromatic() else 0])


def bond_features(bond):
    bt = bond.GetBondType()
    return [
        bt == Chem.rdchem.BondType.SINGLE,
        bt == Chem.rdchem.BondType.DOUBLE,
        bt == Chem.rdchem.BondType.TRIPLE,
        bt == Chem.rdchem.BondType.AROMATIC,
        bond.GetIsConjugated(),
        bond.IsInRing(),
    ]


def mol_to_graph(smiles, y=None):
    """Convert SMILES to PyG Data object."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)

    edges_src, edges_dst, edge_attr = [], [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bf = bond_features(bond)
        edges_src += [i, j]
        edges_dst += [j, i]
        edge_attr += [bf, bf]

    if len(edges_src) == 0:
        # single atom molecule
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr_t = torch.zeros((0, 6), dtype=torch.float)
    else:
        edge_index = torch.tensor([edges_src, edges_dst], dtype=torch.long)
        edge_attr_t = torch.tensor(edge_attr, dtype=torch.float)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr_t, smiles=Chem.MolToSmiles(mol))
    if y is not None:
        data.y = torch.tensor([y], dtype=torch.float)
    return data


# GIN model

class GIN(nn.Module):
    """Graph Isomorphism Network of depth layers (3 by declaration)."""
    def __init__(self, in_dim, hidden=HIDDEN, depth=DEPTH):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        dims = [in_dim] + [hidden] * depth
        for i in range(depth):
            mlp = nn.Sequential(
                nn.Linear(dims[i], hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
            )
            self.convs.append(GINConv(mlp))
            self.bns.append(nn.BatchNorm1d(hidden))
        self.fc = nn.Linear(hidden, 1)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        for conv, bn in zip(self.convs, self.bns):
            x = F.relu(bn(conv(x, edge_index)))
        x = global_mean_pool(x, batch)
        return self.fc(x).squeeze(-1)


# bond-message-passing model
# each bond message is updated from the sum of all messages arriving at the bond's
# source atom (the reverse bond included), with no initial-message residual

class BondMPNN(nn.Module):
    """Bond-message-passing network: undirected aggregation at the source atom,
    no initial-message residual (so not a directed MPNN)."""
    def __init__(self, atom_dim, bond_dim, hidden=HIDDEN, depth=DEPTH):
        super().__init__()
        self.depth = depth
        self.W_i = nn.Linear(atom_dim + bond_dim, hidden)
        self.W_h = nn.Linear(hidden, hidden)
        self.W_o = nn.Linear(atom_dim + hidden, hidden)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, data):
        x, edge_index, edge_attr, batch = (
            data.x, data.edge_index, data.edge_attr, data.batch)

        src, dst = edge_index
        # initial bond messages
        h = F.relu(self.W_i(torch.cat([x[src], edge_attr], dim=-1)))

        for _ in range(self.depth - 1):
            # for each bond (u->v), aggregate messages from bonds (w->u) where w != v
            # simplified: aggregate all incoming messages to source node
            msg = torch.zeros(x.size(0), h.size(1), device=x.device)
            msg.index_add_(0, dst, h)
            h_new = msg[src]  # messages arriving at src of each edge
            h = F.relu(self.W_h(h_new))

        # aggregate to atoms
        atom_msg = torch.zeros(x.size(0), h.size(1), device=x.device)
        atom_msg.index_add_(0, dst, h)
        atom_h = F.relu(self.W_o(torch.cat([x, atom_msg], dim=-1)))

        # global pool
        out = global_mean_pool(atom_h, batch)
        return self.fc(out).squeeze(-1)


# training

def train_gnn(model, train_loader, val_loader, device, lr=LR, epochs=EPOCHS,
              patience=PATIENCE):
    """Train with early stopping on validation AUROC."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_val_auc = -np.inf
    best_state = None
    wait = 0
    val_two_class = False  # whether the validation split ever carried both classes

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out = model(batch)
            loss = F.binary_cross_entropy_with_logits(out, batch.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # validation
        model.eval()
        preds, labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                out = torch.sigmoid(model(batch))
                preds.extend(out.cpu().numpy().tolist())
                labels.extend(batch.y.cpu().numpy().tolist())

        if len(set(labels)) < 2:
            continue
        val_two_class = True
        val_auc = roc_auc_score(labels, preds)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if not val_two_class:
        # never substitute an unselected model: a single-class validation split names itself
        raise ValueError('graph-head early-stopping validation split never carried '
                         'two classes across all epochs, so no model could be selected; '
                         'the fold is not scored from a randomly initialised model')
    if best_state is None:
        raise ValueError("No selected graph checkpoint")
    model.load_state_dict(best_state)
    return model


def graph_split(graphs, seed):
    from sklearn.model_selection import StratifiedGroupKFold
    y = np.array([g.y.item() for g in graphs])
    groups = [g.smiles for g in graphs]
    tr, va = next(StratifiedGroupKFold(
        n_splits=INNER_SPLITS, shuffle=True, random_state=seed
    ).split(np.zeros(len(y)), y, groups))
    if any(len(np.unique(y[i])) != 2 for i in (tr, va)):
        raise ValueError("Graph inner split requires both classes")
    return [graphs[i] for i in tr], [graphs[i] for i in va]


def gnn_loto(model_cls, graphs, folds, device, seeds, model_kwargs=None):
    """LOTO evaluation for GNN models.

    folds comes from src.cohort as one (target, train_mask, test_mask) per
    fold, so the cohort and its deduplication and constituent exclusions are
    the ones every other arm uses rather than rebuilt here.
    """
    model_kwargs = model_kwargs or {}

    all_seed_results = {}
    all_seed_ap = {}
    all_seed_dropped = {}
    all_seed_rows = {}
    for seed in seeds:
        seed_torch(seed)
        np.random.seed(seed)
        per_target, per_target_ap, rows = {}, {}, {}
        dropped = []

        for tgt, train_mask, test_mask in folds:
            train_graphs = [g for g, m in zip(graphs, train_mask) if m and g is not None]
            test_graphs = [g for g, m in zip(graphs, test_mask) if m and g is not None]

            if len(test_graphs) < 2:
                dropped.append(tgt)
                continue

            y_test_actual = np.array([g.y.item() for g in test_graphs])
            if len(np.unique(y_test_actual)) < 2:
                dropped.append(tgt)
                continue

            seed_torch(seed)
            n_train_rows = len(train_graphs)
            train_graphs, val_graphs = graph_split(train_graphs, seed)
            # the training rows this head fits on and the rows it holds back for
            # early stopping, measured on the split it actually used
            rows[tgt] = dict(train_rows=n_train_rows, fit_rows=len(train_graphs),
                             inner_validation_rows=len(val_graphs))

            train_loader = DataLoader(train_graphs, batch_size=BATCH_SIZE, shuffle=True)
            val_loader = DataLoader(val_graphs, batch_size=BATCH_SIZE)
            test_loader = DataLoader(test_graphs, batch_size=BATCH_SIZE)

            model = model_cls(**model_kwargs).to(device)
            model = train_gnn(model, train_loader, val_loader, device)

            model.eval()
            preds = []
            with torch.no_grad():
                for batch in test_loader:
                    batch = batch.to(device)
                    out = torch.sigmoid(model(batch))
                    preds.extend(out.cpu().numpy().tolist())

            per_target[tgt] = roc_auc_score(y_test_actual, preds)
            per_target_ap[tgt] = float(average_precision_score(y_test_actual, preds))

        all_seed_results[seed] = per_target
        all_seed_ap[seed] = per_target_ap
        all_seed_rows[seed] = rows
        all_seed_dropped[seed] = dropped
        print(f'  seed {seed}: {len(per_target)} targets, '
              f'mean={np.mean(list(per_target.values())):.3f}')

    empty = [s for s, r in all_seed_results.items() if not r]
    if empty:
        raise ValueError(f'{model_cls.__name__}: no fold produced a score at '
                         f'seed(s) {empty}; every target fold was dropped')
    aurocs = []
    for res in all_seed_results.values():
        aurocs.extend(res.values())

    return {
        'mean_auroc': float(np.mean(aurocs)),
        'std_auroc': float(np.std([np.mean(list(r.values()))
                                    for r in all_seed_results.values()], ddof=1))
                     if len(all_seed_results) > 1 else None,
        'per_seed': {str(s): r for s, r in all_seed_results.items()},
        'per_seed_ap': {str(s): r for s, r in all_seed_ap.items()},
        'inner_split_rows': {str(s): r for s, r in all_seed_rows.items()},
        'dropped': {str(s): d for s, d in all_seed_dropped.items()},
    }


class GraphHead:
    """Fit and predict over row indices for the graph architectures, so the
    protocol runner keeps one fold loop and one aggregation for every head.
    A graph cannot travel in a feature matrix, hence indices rather than rows.

    The training protocol is the one gnn_loto uses: GRAPH_TRAIN throughout, so
    one part in INNER_SPLITS of the training rows is held back for early
    stopping. Bit-identity with the leave-one-target-out arms is not possible,
    since the folds differ, so the architecture and the protocol are what match.
    """
    ARCH = {'gin': GIN, 'bond_mpnn': BondMPNN}

    def __init__(self, arch, smiles, y, device=None):
        if arch not in self.ARCH:
            raise ValueError(f'unknown graph architecture {arch!r}')
        self.arch = arch
        self.graphs = [mol_to_graph(t, y=float(v)) for t, v in zip(smiles, y)]
        bad = [i for i, g in enumerate(self.graphs) if g is None]
        if bad:
            raise ValueError(f'{len(bad)} rows have no graph, first {bad[:5]}')
        g0 = self.graphs[0]
        if g0.edge_attr.size(0) == 0:
            raise ValueError('first graph carries no edges; bond width unknown')
        self.kwargs = (dict(in_dim=int(g0.x.size(1))) if arch == 'gin' else
                       dict(atom_dim=int(g0.x.size(1)),
                            bond_dim=int(g0.edge_attr.size(1))))
        if device is None:
            require_cuda()
        self.device = device or torch.device('cuda')

    def fit_predict(self, train_idx, test_idx, seed):
        seed_torch(seed)
        np.random.seed(seed)
        tr = [self.graphs[i] for i in train_idx]
        te = [self.graphs[i] for i in test_idx]
        tr, val = graph_split(tr, seed)
        model = self.ARCH[self.arch](**self.kwargs).to(self.device)
        model = train_gnn(model, DataLoader(tr, batch_size=BATCH_SIZE, shuffle=True),
                          DataLoader(val, batch_size=BATCH_SIZE), self.device)
        model.eval()
        out = []
        with torch.no_grad():
            for b in DataLoader(te, batch_size=BATCH_SIZE):
                b = b.to(self.device)
                out.extend(torch.sigmoid(model(b)).cpu().numpy().tolist())
        if len(out) != len(test_idx):
            raise ValueError(f'{len(out)} predictions for {len(test_idx)} rows')
        return np.asarray(out, dtype=float)


def merge(shard_dir, outdir='results'):
    """One artefact per architecture from the per-seed shards.

    Written in the engine's schema so the printer reads these like any other
    arm, average precision included.
    """
    import glob
    shards = sorted(glob.glob(os.path.join(shard_dir, '*.json')))
    if not shards:
        raise SystemExit(f'no shards in {shard_dir}')
    per_arch, per_arch_drops, metas = defaultdict(dict), defaultdict(dict), []
    per_arch_ap, per_arch_rows = defaultdict(dict), defaultdict(dict)
    expected_seeds = [str(s) for s in CANONICAL]
    architectures = {"GIN": "gin", "bond-MPNN": "bond_mpnn"}

    for sp in shards:
        d = json.load(open(sp))
        if set(d) != set(architectures) | {"meta"}:
            raise ValueError(f"Incomplete graph shard: {sp}")

        m = d["meta"]
        metas.append(m)
        shard_seeds = {str(s) for s in m["seeds"]}

        if not shard_seeds or not shard_seeds <= set(expected_seeds):
            raise ValueError(f"Invalid shard seeds: {sp}")

        for arch in architectures:
            v = d[arch]
            scores, dropped = v["per_seed"], v["dropped"]
            aps, rows = v["per_seed_ap"], v["inner_split_rows"]
            if (set(scores) != shard_seeds or set(dropped) != shard_seeds
                    or set(aps) != shard_seeds or set(rows) != shard_seeds):
                raise ValueError(f"Seed coverage mismatch: {sp}/{arch}")
            if set(scores) & set(per_arch[arch]):
                raise ValueError(f"Duplicate shard seeds: {sp}/{arch}")
            if any(not x for x in scores.values()):
                raise ValueError(f"Empty graph scores: {sp}/{arch}")
            if any(set(aps[s]) != set(scores[s]) or set(rows[s]) != set(scores[s])
                   for s in shard_seeds):
                raise ValueError(f"Target coverage mismatch: {sp}/{arch}")
            per_arch[arch].update(scores)
            per_arch_ap[arch].update(aps)
            per_arch_rows[arch].update(rows)
            per_arch_drops[arch].update(dropped)

    # the first shard's metadata stood for all ten; it is now checked. Every
    # field but the per-shard ones must agree across shards, since the merged
    # _meta carries one copy of them for the whole arm.
    fixed = [{k: v for k, v in m.items() if k not in PER_SHARD_META}
             for m in metas]
    for sp, m in zip(shards[1:], fixed[1:]):
        differing = sorted(k for k in set(m) | set(fixed[0])
                           if m.get(k, 'absent') != fixed[0].get(k, 'absent'))
        if differing:
            raise ValueError(
                f'{sp} records {differing} differently from {shards[0]}: the '
                f'shards were produced under different cohorts, devices or '
                f'training regimes, so one merged _meta cannot describe them')

    for arch, per_seed in per_arch.items():
        ss = expected_seeds
        drops = per_arch_drops[arch]
        if set(per_seed) != set(ss) or set(drops) != set(ss):
            raise ValueError(f"Incomplete canonical seed coverage: {arch}")
        tg = sorted(set.intersection(*[set(per_seed[x]) for x in ss]))
        if len(tg) < 2:
            raise ValueError(f"{arch}: fewer than two paired targets")
        mac = [float(np.mean([per_seed[x][t] for t in tg])) for x in ss]
        pt = np.array([np.mean([per_seed[x][t] for x in ss]) for t in tg])
        per_seed_ap = per_arch_ap[arch]
        aps = [float(np.mean([per_seed_ap[x][t] for t in tg])) for x in ss]
        name = architectures[arch]
        res = dict(arm=name, spec=dict(architecture=arch),
                   macro_auroc=round(float(np.mean(mac)), 4),
                   seed_sd=round(float(np.std(mac, ddof=1)), 4) if len(mac) > 1 else None,
                   mean_ap=round(float(np.mean(aps)), 4),
                   ap_seed_sd=round(float(np.std(aps, ddof=1)), 4) if len(aps) > 1 else None,
                   per_target_sd=round(float(pt.std(ddof=1)), 4),
                   target_se=round(float(pt.std(ddof=1) / len(pt) ** 0.5), 4),
                   n_targets_paired=len(tg),
                   n_folds_dropped={x: len(drops[x]) for x in ss},
                   folds_dropped={x: drops[x] for x in ss if drops[x]},
                   per_seed_macro={x: round(m, 4) for x, m in zip(ss, mac)},
                   per_target={t: float(v) for t, v in zip(tg, pt)},  # the paired tests read these
                   # the raw per-seed per-target AUROCs the aggregates above are
                   # computed from. Carried here because the shards they come
                   # from are written to a temporary directory by reproduce.py
                   # and deleted with it, so the artefact is their only record.
                   per_seed={x: {t: float(v) for t, v in sorted(per_seed[x].items())}
                             for x in ss},
                   per_seed_ap={x: {t: float(v)
                                    for t, v in sorted(per_seed_ap[x].items())}
                                for x in ss},
                   # the training rows each fold fitted on and the rows it held
                   # back for early stopping, as GRAPH_TRAIN.inner_validation
                   # split them: the measured side of this arm's training regime
                   inner_split_rows={x: per_arch_rows[arch][x] for x in ss},
                   _meta={**fixed[0],
                          'seeds': [int(x) for x in ss], 'n_shards': len(shards),
                          # the fields that legitimately differ per shard, kept
                          # per shard rather than represented by the first
                          'per_shard': {os.path.basename(sp):
                                        {k: m[k] for k in PER_SHARD_META if k in m}
                                        for sp, m in zip(shards, metas)}})
        out = os.path.join(outdir, f'{name}.json')
        json.dump(res, open(out, 'w'), indent=1)
        print(f'{out}: macro {res["macro_auroc"]} sd {res["seed_sd"]} '
              f'folds {len(tg)} seeds {len(ss)}')

def main():
    parser = argparse.ArgumentParser(description='GNN baselines (GIN + bond-MPNN)')
    parser.add_argument('--seeds', default=','.join(str(s) for s in CANONICAL))
    parser.add_argument('--output', required=True)
    parser.add_argument('--data', default='data/protac_bench.csv')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--merge', default=None, metavar='DIR',
                        help='combine per-seed shards into one artefact per architecture')
    args = parser.parse_args()
    if args.merge:
        merge(args.merge); return

    seeds = [int(s) for s in args.seeds.split(',')]
    if args.device == 'auto':
        require_cuda()
        device = torch.device('cuda')
    else:
        device = torch.device(args.device)
    print(f'Using device: {device}')

    print('Loading dataset...')
    c = load_cohort(args.data)
    df = c['df']
    y = df['label'].values
    folds = [(t,) + masks(t, c) for t in c['cohort']]
    print(f'Cohort: {len(folds)} folds, {DEFINITION}')

    print('Converting SMILES to graphs...')
    graphs = []
    for i, (smi, label) in enumerate(zip(df['smiles'], y)):
        g = mol_to_graph(smi, y=label)
        graphs.append(g)
        if (i + 1) % 1000 == 0:
            print(f'  {i+1}/{len(df)} molecules processed')

    valid_count = sum(1 for g in graphs if g is not None)
    if valid_count != len(graphs):
        raise ValueError(f"{len(graphs)-valid_count} invalid molecular graphs")

    # determine feature dims from first valid graph; bond width from a bonded graph
    sample_g = next(g for g in graphs if g is not None)
    atom_dim = sample_g.x.size(1)
    bonded = next((g for g in graphs if g is not None and g.edge_attr.size(0) > 0), None)
    if bonded is None:
        raise ValueError('no graph carries edges; bond width cannot be determined from the data')
    bond_dim = bonded.edge_attr.size(1)

    results = {}

    # GIN
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    def save():
        """Write after each architecture, so a failure costs one arm not the run."""
        results['meta'] = {
            **cohort_meta(c, seeds), 'n_rows': int(len(df)),
            'n_valid_graphs': int(valid_count), 'device': str(device),
            'torch': torch.__version__, 'graph_train': GRAPH_TRAIN,
            'git_commit': git_commit(),
            'timestamp': datetime.now().isoformat(timespec='seconds'),
        }
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f'saved {sorted(k for k in results if k != "meta")} '
              f'to {args.output}', flush=True)

    print(f'\n=== GIN ({DEPTH}-layer, hidden={HIDDEN}) ===')
    gin_res = gnn_loto(
        GIN, graphs, folds, device,
        model_kwargs={'in_dim': atom_dim, 'hidden': HIDDEN, 'depth': DEPTH},
        seeds=seeds,
    )
    print(f'GIN LOTO: {gin_res["mean_auroc"]:.3f} +/- {gin_res["std_auroc"]}')
    results['GIN'] = gin_res
    save()

    # bond-MPNN
    print(f'\n=== bond-MPNN (depth={DEPTH}, hidden={HIDDEN}) ===')
    bond_mpnn_res = gnn_loto(
        BondMPNN, graphs, folds, device,
        model_kwargs={'atom_dim': atom_dim, 'bond_dim': bond_dim,
                      'hidden': HIDDEN, 'depth': DEPTH},
        seeds=seeds,
    )
    print(f'bond-MPNN LOTO: {bond_mpnn_res["mean_auroc"]:.3f} +/- {bond_mpnn_res["std_auroc"]}')
    results['bond-MPNN'] = bond_mpnn_res
    save()

    # summary
    print('\n' + '='*40)
    print(f'GIN:       {gin_res["mean_auroc"]:.3f}')
    print(f'bond-MPNN: {bond_mpnn_res["mean_auroc"]:.3f}')
    print('='*40)




if __name__ == '__main__':
    main()
