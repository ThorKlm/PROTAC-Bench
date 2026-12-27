"""Two-process bitwise determinism assertion for the CUDA-only heads.

What is unguarded here is cuBLAS GEMM. `torch.use_deterministic_algorithms(True,
warn_only=False)` covers every op the suite reaches that its lists name --
`scatter_add_` behind PyG's pooling and `GINConv`, `index_add`, `index_select`
and `Embedding`'s backward are all on the act-deterministically list -- and
`index_put_(accumulate=True)` behind BondMPNN's `h_new = msg[src]`
(script_07_graph_heads.py, `IndexBackward0`) is named by neither list, but on
CUDA it routes through `index_put_with_sort_stub` into
`indexing_backward_kernel*`, which walks each duplicate run sequentially rather
than by atomics; both symbols are present in this build's libtorch_cuda.so. The
`addmm` and `mm` calls of every neural head are the residue: the RuntimeError
that once demanded `CUBLAS_WORKSPACE_CONFIG` is absent from this binary (the
variable survives only as a workspace-size knob), so nothing raises and nothing
is promised. Nothing else in the suite runs anything twice and compares, so this
is the only determinism measurement that exists.

It is therefore written to be the first check run on a rented GPU host, before
the HPO search is paid for:

    python tests/test_determinism.py

The orchestrator runs this same file twice as two independent subprocesses, each
with the canonical seed and the run-wide environment, saves every forward, every
gradient and every head's test probabilities to an .npz, and compares them with
`np.array_equal` -- bitwise, not at a tolerance, because the claim under test is
bit-identity and not agreement. It exits 1 naming every array that differed, with
the magnitude, so a failure is quotable as a measurement.

Expect every entry bit-identical. The `mlp:*` and `scalar_e3_gate`
probabilities are the ones at risk, since those heads are dense GEMM; if one
differs, the honest claim becomes "the neural heads are seed-fixed but not
bitwise reproducible on this GPU", with the measured magnitude quoted.

There is no CPU fallback by design: without a CUDA device there is nothing to
measure, and a vacuous pass would be worse than no check at all, so the gate
raises NoCudaDevice instead.
"""
import os
import subprocess
import sys
import tempfile
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # the suite addresses its inputs by paths relative to the repo root

import numpy as np
import torch

from src.seeds import CANONICAL


class NoCudaDevice(RuntimeError):
    """No CUDA device is present, so bitwise determinism cannot be measured."""


def require_cuda():
    if not torch.cuda.is_available():
        raise NoCudaDevice(
            f"the determinism assertion requires a CUDA device; torch "
            f"{torch.__version__} (CUDA {torch.version.cuda}) reports none. "
            "It is not run on CPU: the surface under test is cuBLAS GEMM and "
            "the CUDA gather-scatter kernels, neither of which a CPU run "
            "exercises, so it would pass without measuring anything.")


# the molecules are repeated so one batch is large enough that atomic
# accumulation into the same atom actually collides
SMILES = ["CCO", "CCN", "c1ccccc1O", "CC(=O)Nc1ccc(O)cc1",
          "CN1C=NC2=C1C(=O)N(C)C(=O)N2C", "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
          "OC(=O)c1ccccc1OC(C)=O", "C1CCNCC1"] * 8

FUSIONS = ("early_concat", "two_tower_late", "gated_fusion", "scalar_dot_gate")


def emit(path):
    """One process's measurement: every graph head's forward and gradients, and
    every neural head's test probabilities, at the canonical seed."""
    warnings.filterwarnings("ignore")
    require_cuda()
    from src.seeds import seed_torch
    from experiments.script_07_graph_heads import (
        mol_to_graph, GIN, BondMPNN, DataLoader)
    from experiments.script_15_hpo_search import train_and_predict
    from experiments.script_18_hpo_reevaluate import FixedTrial

    dev = torch.device("cuda")
    seed_torch(CANONICAL[0])
    out = {}

    graphs = [mol_to_graph(s, y=i % 2) for i, s in enumerate(SMILES)]
    if any(g is None for g in graphs):
        raise ValueError("determinism fixture: a SMILES failed to parse")
    batch = next(iter(DataLoader(graphs, batch_size=len(graphs)))).to(dev)
    for cls, kw in ((GIN, dict(in_dim=graphs[0].x.shape[1])),
                    (BondMPNN, dict(atom_dim=graphs[0].x.shape[1],
                                    bond_dim=graphs[0].edge_attr.shape[1]))):
        seed_torch(CANONICAL[0])
        model = cls(**kw).to(dev)
        logits = model(batch)
        torch.nn.functional.binary_cross_entropy_with_logits(
            logits, batch.y).backward()
        out[cls.__name__ + ":fwd"] = logits.detach().cpu().numpy()
        out[cls.__name__ + ":grad"] = np.concatenate(
            [p.grad.detach().cpu().numpy().ravel()
             for p in model.parameters() if p.grad is not None])

    rng = np.random.RandomState(CANONICAL[0])
    X = rng.normal(size=(400, 140)).astype(np.float32)
    y = np.array([0, 1] * 200)
    groups = np.array([f"train_{i}" for i in range(len(X))])
    te = X[:16].copy()
    test_groups = np.array([f"test_{i}" for i in range(len(te))])
    dims = dict(mol=80, prot=40, e3=10, aux=10, normalize=True,
                use_activity_transfer=False)
    for fusion in FUSIONS:
        params = dict(head_type="mlp", fusion=fusion, mlp_hidden=64,
                      mlp_dropout=0.1, mlp_lr=1e-3, mlp_weight_decay=0.0,
                      mlp_epochs=50, mlp_patience=5, mlp_batch_size=32)
        if fusion == "early_concat":
            params["mlp_layers"] = 1
        out["mlp:" + fusion] = train_and_predict(
            FixedTrial(params), X, y, te, dims, CANONICAL[0], dev,
            groups, test_groups)
    out["scalar_e3_gate"] = train_and_predict(
        FixedTrial(dict(head_type="scalar_e3_gate", gate_lr=1e-3,
                        gate_dropout=0.1)),
        X, y, te, dims, CANONICAL[0], dev, groups, test_groups)

    np.savez(path, **out)
    print(f"wrote {len(out)} arrays to {path}", flush=True)


def test_bitwise_determinism_on_cuda():
    """Two independent processes, the same seed, a bitwise compare."""
    require_cuda()
    env = dict(os.environ, PYTHONPATH=ROOT,
               PYTHONHASHSEED=str(CANONICAL[0]),
               CUBLAS_WORKSPACE_CONFIG=":4096:8")
    with tempfile.TemporaryDirectory() as td:
        runs = [os.path.join(td, name) for name in ("a.npz", "b.npz")]
        for path in runs:
            subprocess.run([sys.executable, os.path.abspath(__file__),
                            "--emit", path], env=env, check=True)
        a, b = (np.load(p) for p in runs)
        differing = []
        for key in a.files:
            x, z = a[key], b[key]
            if np.array_equal(x, z):
                print(f"bit-identical    {key}")
            else:
                differing.append(key)
                print(f"NONDETERMINISTIC {key}: max|d|="
                      f"{np.abs(x - z).max():.3e} "
                      f"ndiff={(x != z).sum()}/{x.size}")
        assert not differing, (
            "not bitwise reproducible across two processes at the canonical "
            f"seed: {differing}")


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--emit':
        emit(sys.argv[2])
    elif len(sys.argv) == 1:
        test_bitwise_determinism_on_cuda()
        print('determinism assertion passed: bitwise identical across two processes')
    else:
        raise SystemExit(f'usage: {sys.argv[0]} [--emit PATH]')
