"""Standalone embedding reconstruction at recorded revisions."""
import argparse, json, pathlib
import numpy as np, pandas as pd, torch
from transformers import AutoModel, AutoTokenizer
REVISIONS = {'DeepChem/ChemBERTa-100M-MLM': 'f5c45f44d3061f0346888f5c09db17ec1146d29d', 'facebook/esm2_t33_650M_UR50D': '08e4846e537177426273712802403f7ba8261b6c', 'facebook/esm2_t6_8M_UR50D': 'c731040fcd8d73dceaa04b0a8e6329b345b0f5df', 'facebook/esm2_t12_35M_UR50D': '6fbf070e65b0b7291e7bbcd451118c216cff79d8', 'facebook/esm2_t30_150M_UR50D': 'a695f6045e2e32885fa60af20c13cb35398ce30c', 'ibm-research/MoLFormer-XL-both-10pct': '361063d0ad524ef77cf39b08469f6be770dc550f', 'facebook/esm2_t36_3B_UR50D': '476b639933c8baad5ad09a60ac1a87f987b656fc', 'Rostlab/ProstT5': 'd7d097d5bf9a993ab8f68488b4681d6ca70db9e5'}

OUT = pathlib.Path('data/embeddings')

# key -> (hf_name, kind, filename, maxlen, batch, trust_remote_code)
MODELS = {
    'esm2_8m':   ('facebook/esm2_t6_8M_UR50D',    'protein', 'esm2_8m_targets.npy',   1022, 4, False),
    'esm2_35m':  ('facebook/esm2_t12_35M_UR50D',  'protein', 'esm2_35m_targets.npy',  1022, 4, False),
    'esm2_150m': ('facebook/esm2_t30_150M_UR50D', 'protein', 'esm2_150m_targets.npy', 1022, 4, False),
    'esm2_650m': ('facebook/esm2_t33_650M_UR50D', 'protein', 'esm2_650m_targets.npy', 1022, 4, False),
    'esm2_3b':   ('facebook/esm2_t36_3B_UR50D',   'protein', 'esm2_3b_targets.npy',   1022, 1, False),
    'chemberta': ('DeepChem/ChemBERTa-100M-MLM', 'molecule', 'chemberta_rows.npy', 512, 64, False),
    'molformer': ('ibm-research/MoLFormer-XL-both-10pct', 'molecule', 'molformer_rows.npy', 512, 64, True),
    'prostt5':    ('Rostlab/ProstT5', 'protein', 'prostt5_targets.npy', 1022, 1, False),
}

# protein encoders whose checkpoint is a T5 encoder with residue-level tokens,
# so they use the T5EncoderModel path rather than the AutoModel encode() above
T5_PROTEIN = frozenset({'prostt5'})

# built when no --model is given
DEFAULT = ('chemberta', 'esm2_650m')
# the matrix whose model/revision is mirrored to the top-level provenance pair
REPRESENTATION = {'molecule': 'chemberta', 'protein': 'esm2_650m'}


def encode(texts, name, maxlen, batch, trust_remote_code=False):
    rev = REVISIONS[name]
    tok = AutoTokenizer.from_pretrained(
        name, revision=rev, trust_remote_code=trust_remote_code)
    mdl = AutoModel.from_pretrained(name, revision=rev, dtype=torch.float32,
                                    trust_remote_code=trust_remote_code).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            b = tok(texts[i:i + batch], return_tensors='pt', padding=True,
                    truncation=True, max_length=maxlen)
            h = mdl(**b).last_hidden_state
            m = b['attention_mask'].unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1)).numpy())
            print(f'  {min(i + batch, len(texts))}/{len(texts)}', flush=True)
    return np.vstack(out).astype(np.float32), rev


def encode_t5_protein(seqs, name, maxlen, batch, trust_remote_code=False):
    """T5 protein encoder: residue-level tokens, attention-masked mean
    of the encoder's final hidden states. Requires CUDA.

    This is the path the deposited prostt5_targets.npy was built on, and it
    prepends no <AA2fold> prefix and maps no rare residue to X, which the
    Rostlab/ProstT5 model card does both of; the omission is recorded against
    the matrix under prostt5_input in data/embeddings/provenance.json. Changing
    it here would build a different matrix from the deposited one, so it is
    stated rather than silently corrected."""
    from transformers import T5EncoderModel
    if not torch.cuda.is_available():
        raise RuntimeError("T5 embedding reconstruction requires CUDA")
    dev = "cuda"
    rev = REVISIONS[name]
    tok = AutoTokenizer.from_pretrained(
        name, revision=rev, trust_remote_code=trust_remote_code)
    mdl = T5EncoderModel.from_pretrained(name, revision=rev, dtype=torch.float32,
                                         trust_remote_code=trust_remote_code).eval().to(dev)
    out = []
    with torch.no_grad():
        for i in range(0, len(seqs), batch):
            chunk = [list(s[:maxlen]) for s in seqs[i:i + batch]]
            b = tok(chunk, add_special_tokens=True, padding=True,
                    is_split_into_words=True, return_tensors='pt').to(dev)
            h = mdl(input_ids=b['input_ids'], attention_mask=b['attention_mask']).last_hidden_state
            m = b['attention_mask'].unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1)).cpu().numpy())
            print(f'  {min(i + batch, len(seqs))}/{len(seqs)}', flush=True)
    return np.vstack(out).astype(np.float32), rev


def build_protein(key):
    name, _, _, maxlen, batch, trc = MODELS[key]
    seqs = json.load(open('data/target_sequences.json'))
    ids = sorted(seqs)
    print(f'{key} over {len(ids)} sequences')
    enc = encode_t5_protein if key in T5_PROTEIN else encode
    P, rev = enc([seqs[i] for i in ids], name, maxlen, batch, trc)
    return P, rev, ids


def build_molecule(key):
    name, _, _, maxlen, batch, trc = MODELS[key]
    smi = pd.read_csv('data/protac_bench.csv')["source_smiles"].astype(str).tolist()
    uniq = sorted(set(smi))
    print(f'{key} over {len(uniq)} unique smiles')
    M, rev = encode(uniq, name, maxlen, batch, trc)
    pos = {s: i for i, s in enumerate(uniq)}
    return M[[pos[s] for s in smi]], rev, int(M.shape[1])


def _load_provenance():
    path = OUT / 'provenance.json'
    return json.load(open(path)) if path.exists() else {}


def _backfill(prov):
    """Record the already-built representation matrices from the top-level pair so
    `matrices` stays complete without rebuilding them."""
    m = prov.setdefault('matrices', {})
    if 'molecule_model' in prov and (OUT / 'chemberta_rows.npy').exists():
        m.setdefault('chemberta_rows.npy', dict(
            model=prov['molecule_model'], revision=prov['molecule_revision'],
            dim=int(prov['molecule_dim']), rows=int(prov['molecule_rows']),
            maxlen=prov['molecule_maxlen'], kind='molecule'))
    if 'protein_model' in prov and (OUT / 'esm2_650m_targets.npy').exists():
        m.setdefault('esm2_650m_targets.npy', dict(
            model=prov['protein_model'], revision=prov['protein_revision'],
            dim=int(prov['protein_dim']), rows=int(prov['protein_rows']),
            maxlen=prov['protein_maxlen'], kind='protein'))


def _record(key, model_name, rev, dim, rows, maxlen, kind):
    prov = _load_provenance()
    _backfill(prov)
    fname = MODELS[key][2]
    prov['matrices'][fname] = dict(model=model_name, revision=rev, dim=int(dim),
                                   rows=int(rows), maxlen=maxlen, kind=kind)
    if REPRESENTATION.get(kind) == key:
        prov[f'{kind}_model'] = model_name
        prov[f'{kind}_revision'] = rev
        prov[f'{kind}_dim'] = int(dim)
        prov[f'{kind}_rows'] = int(rows)
        prov[f'{kind}_maxlen'] = maxlen
    prov.setdefault('pooling', 'attention-masked mean of final hidden states')
    prov.setdefault('dtype', 'float32')
    json.dump(prov, open(OUT / 'provenance.json', 'w'), indent=1)


def build_one(key, overwrite):
    name, kind, fname, maxlen, _, _ = MODELS[key]
    dest = OUT / fname
    if dest.exists() and not overwrite:
        raise FileExistsError(dest)
    if kind == 'protein':
        P, rev, ids = build_protein(key)
        np.save(dest, P)
        np.save(OUT / 'target_ids.npy', np.array(ids, dtype=object), allow_pickle=True)
        _record(key, name, rev, P.shape[1], P.shape[0], maxlen, kind)
    else:
        rows, rev, dim = build_molecule(key)
        np.save(dest, rows)
        _record(key, name, rev, dim, rows.shape[0], maxlen, kind)
    print('wrote', dest)


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', choices=sorted(MODELS),
                    help='build one matrix; default builds the representation pair')
    ap.add_argument('--overwrite', action='store_true',
                    help='rebuild a matrix even when its file already exists')
    ap.add_argument("--out", default="data/embeddings_rebuilt")
    a = ap.parse_args()
    OUT = pathlib.Path(a.out)
    if OUT.resolve() == pathlib.Path("data/embeddings").resolve():
        raise ValueError("Frozen experiment inputs cannot be overwritten")
    OUT.mkdir(parents=True, exist_ok=True)
    for key in ([a.model] if a.model else list(DEFAULT)):
        build_one(key, a.overwrite)
    prov = _load_provenance()
    _backfill(prov)
    if prov:
        json.dump(prov, open(OUT / 'provenance.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
