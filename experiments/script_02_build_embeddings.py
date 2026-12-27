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

# the Rostlab/ProstT5 model card's protocol for amino-acid input, as constants so
# the builder and the provenance record below cannot diverge
PROSTT5_PREFIX = '<AA2fold>'
PROSTT5_RARE = 'UZOB'
PROSTT5_CARD = 'https://huggingface.co/Rostlab/ProstT5'

# written against the matrix by _record, so the record is the builder's own
PROSTT5_INPUT = {
    'protocol': 'the model card\'s, as read from the card on 2026-12-27',
    'prefix': PROSTT5_PREFIX,
    'prefix_role': 'prepended as a separate whitespace-delimited token, which is '
                   'the token that tells the bilingual encoder which of its two '
                   'alphabets it is reading ("if you want to embed AAs, you need '
                   'to prepend \'<AA2fold>\'")',
    'residue_separation': 'one residue per whitespace-delimited token, the '
                          'card\'s " ".join(list(sequence))',
    'rare_residue_mapping': f'[{PROSTT5_RARE}] -> X, the card\'s '
                            f're.sub(r"[{PROSTT5_RARE}]", "X", sequence)',
    'special_tokens': 'add_special_tokens=True, padding="longest"; the pooling '
                      'covers the residue positions alone, with the prefix '
                      'token, the </s> terminator and the padding masked out, '
                      'which is the card\'s last_hidden_state[i, 1:n+1] slice',
    'pooling': 'mean of the encoder\'s final hidden states over the residue '
               'positions, the card\'s emb.mean(dim=0)',
    'precision': 'float32 (the card\'s full precision, required on CPU)',
    'citation': PROSTT5_CARD,
    'builder': 'experiments/script_02_build_embeddings.py encode_t5_protein',
}

# built when no --model is given
DEFAULT = ('chemberta', 'esm2_650m')
# the matrix whose model/revision is mirrored to the top-level provenance pair
REPRESENTATION = {'molecule': 'chemberta', 'protein': 'esm2_650m'}


# the dtype every matrix is encoded and stored in, recorded per matrix
DTYPE = 'float32'


def _device():
    """The device the T5 encoder resolves to. Recorded per matrix by _record,
    because the same checkpoint on CPU and on CUDA need not agree bitwise and a
    matrix that does not name its device cannot be compared with one that does."""
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def encode(texts, name, maxlen, batch, trust_remote_code=False):
    """The generic AutoModel path. It runs on CPU unconditionally, which is the
    device it returns: no fallback is taken and none is implied."""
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
    return np.vstack(out).astype(np.float32), rev, 'cpu'


def encode_t5_protein(seqs, name, maxlen, batch, trust_remote_code=False):
    """T5 protein encoder, to the Rostlab/ProstT5 model card's protocol.

    Each sequence has its rare and ambiguous residues ([UZOB]) mapped to X, is
    written one residue per whitespace-delimited token, and is prefixed with the
    <AA2fold> token that tells the bilingual encoder which of its two alphabets
    it is reading. The per-protein vector is the mean of the encoder's final
    hidden states over the residue positions alone: the prefix token, the
    end-of-sequence token the tokenizer appends and the padding are all excluded
    from the pooling, which is what the card's last_hidden_state[i, 1:n+1] slice
    does. It runs on CUDA when a device is present and on CPU otherwise, in
    float32 either way, which is the full precision the card requires on CPU."""
    import re
    from transformers import T5EncoderModel
    dev = _device()
    rev = REVISIONS[name]
    tok = AutoTokenizer.from_pretrained(
        name, revision=rev, do_lower_case=False,
        trust_remote_code=trust_remote_code)
    mdl = T5EncoderModel.from_pretrained(name, revision=rev, dtype=torch.float32,
                                         trust_remote_code=trust_remote_code).eval().to(dev)
    out = []
    with torch.no_grad():
        for i in range(0, len(seqs), batch):
            chunk = [PROSTT5_PREFIX + ' ' + ' '.join(
                re.sub(f'[{PROSTT5_RARE}]', 'X', s[:maxlen]))
                for s in seqs[i:i + batch]]
            # the card's batch_encode_plus arguments through the tokenizer's
            # __call__, which is what transformers 5 exposes
            b = tok(chunk, add_special_tokens=True, padding='longest',
                    return_tensors='pt').to(dev)
            h = mdl(input_ids=b['input_ids'],
                    attention_mask=b['attention_mask']).last_hidden_state
            m = b['attention_mask'].clone()
            m[:, 0] = 0                                   # the <AA2fold> prefix
            m[b['input_ids'] == tok.eos_token_id] = 0      # the </s> terminator
            m = m.unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1)).cpu().numpy())
            print(f'  {min(i + batch, len(seqs))}/{len(seqs)}', flush=True)
    return np.vstack(out).astype(np.float32), rev, dev


def build_protein(key):
    name, _, _, maxlen, batch, trc = MODELS[key]
    seqs = json.load(open('data/target_sequences.json'))
    ids = sorted(seqs)
    print(f'{key} over {len(ids)} sequences')
    enc = encode_t5_protein if key in T5_PROTEIN else encode
    P, rev, dev = enc([seqs[i] for i in ids], name, maxlen, batch, trc)
    return P, rev, ids, dev


def build_molecule(key):
    name, _, _, maxlen, batch, trc = MODELS[key]
    smi = pd.read_csv('data/protac_bench.csv')["source_smiles"].astype(str).tolist()
    uniq = sorted(set(smi))
    print(f'{key} over {len(uniq)} unique smiles')
    M, rev, dev = encode(uniq, name, maxlen, batch, trc)
    pos = {s: i for i, s in enumerate(uniq)}
    return M[[pos[s] for s in smi]], rev, int(M.shape[1]), dev


def _load_provenance():
    path = OUT / 'provenance.json'
    return json.load(open(path)) if path.exists() else {}


def _backfill(prov):
    """Record the already-built representation matrices from the top-level pair so
    `matrices` stays complete without rebuilding them. A backfilled entry carries
    no device: the top-level pair records none, so the field states that absence
    rather than naming a device this run did not use."""
    m = prov.setdefault('matrices', {})
    unrecorded = ('not recorded: reconstructed from the top-level '
                  'molecule/protein pair, which predates the device record')
    if 'molecule_model' in prov and (OUT / 'chemberta_rows.npy').exists():
        m.setdefault('chemberta_rows.npy', dict(
            model=prov['molecule_model'], revision=prov['molecule_revision'],
            dim=int(prov['molecule_dim']), rows=int(prov['molecule_rows']),
            maxlen=prov['molecule_maxlen'], kind='molecule',
            device=unrecorded, dtype=DTYPE, batch_size=MODELS['chemberta'][4]))
    if 'protein_model' in prov and (OUT / 'esm2_650m_targets.npy').exists():
        m.setdefault('esm2_650m_targets.npy', dict(
            model=prov['protein_model'], revision=prov['protein_revision'],
            dim=int(prov['protein_dim']), rows=int(prov['protein_rows']),
            maxlen=prov['protein_maxlen'], kind='protein',
            device=unrecorded, dtype=DTYPE, batch_size=MODELS['esm2_650m'][4]))


def _record(key, model_name, rev, dim, rows, maxlen, kind, device):
    prov = _load_provenance()
    _backfill(prov)
    fname = MODELS[key][2]
    # device, dtype and batch size beside the model: the device is the one the
    # encoder resolved to on this host, not a declared intent
    prov['matrices'][fname] = dict(model=model_name, revision=rev, dim=int(dim),
                                   rows=int(rows), maxlen=maxlen, kind=kind,
                                   device=device, dtype=DTYPE,
                                   batch_size=MODELS[key][4])
    if key in T5_PROTEIN:
        prov['prostt5_input'] = dict(PROSTT5_INPUT)
    if REPRESENTATION.get(kind) == key:
        prov[f'{kind}_model'] = model_name
        prov[f'{kind}_revision'] = rev
        prov[f'{kind}_dim'] = int(dim)
        prov[f'{kind}_rows'] = int(rows)
        prov[f'{kind}_maxlen'] = maxlen
    prov.setdefault('pooling', 'attention-masked mean of final hidden states')
    prov.setdefault('dtype', DTYPE)
    json.dump(prov, open(OUT / 'provenance.json', 'w'), indent=2)


def build_one(key, overwrite):
    name, kind, fname, maxlen, _, _ = MODELS[key]
    dest = OUT / fname
    if dest.exists() and not overwrite:
        raise FileExistsError(dest)
    if kind == 'protein':
        P, rev, ids, dev = build_protein(key)
        np.save(dest, P)
        # fixed-width unicode, not an object array: the file loads with
        # allow_pickle=False, as every reader of it does
        np.save(OUT / 'target_ids.npy', np.array(ids, dtype=np.str_))
        _record(key, name, rev, P.shape[1], P.shape[0], maxlen, kind, dev)
    else:
        rows, rev, dim, dev = build_molecule(key)
        np.save(dest, rows)
        _record(key, name, rev, dim, rows.shape[0], maxlen, kind, dev)
    print('wrote', dest)


# The ProstT5 rebuild against the matrix it superseded, as numbers rather than
# as prose. This is a one-off measurement and not a run output: the superseded
# matrix is not a deposited input, so no step of reproduce.py can reach it. It
# was taken on 2026-12-27 from the git object below, and `--compare <path>`
# recomputes it against any matrix and raises on a disagreement, so the figures
# the manuscript quotes are checkable rather than asserted.
PROSTT5_SUPERSEDED = dict(
    source='git show f2fb069:data/embeddings/prostt5_targets.npy',
    sha256='f811811331a20377450d280a0d7b8c88933e4e705e9a6f6113c1fd48f7d2b22b',
    n=173, median=0.9993, minimum=0.9742, maximum=0.9998, n_below_0p99=1,
    method='per-target cosine similarity between the row of the rebuilt matrix '
           'and the row of the superseded one, over the 173 rows of '
           'data/embeddings/prostt5_targets.npy in target_ids.npy order, '
           'rounded to four decimals',
    measured='2026-12-27, outside any run: a one-off comparison against a matrix '
             'that is not a deposited input, recomputable with '
             '`python experiments/script_02_build_embeddings.py --compare <path>`')


def compare_prostt5(path):
    """Recompute PROSTT5_SUPERSEDED against a matrix and raise on a mismatch."""
    a = np.load(path, allow_pickle=False)
    b = np.load('data/embeddings/prostt5_targets.npy', allow_pickle=False)
    if a.shape != b.shape:
        raise ValueError(f'{path} is {a.shape}, the deposited ProstT5 matrix '
                         f'{b.shape}: the two are not row-aligned')
    cos = ((a * b).sum(1)
           / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)))
    got = dict(n=len(cos), median=round(float(np.median(cos)), 4),
               minimum=round(float(cos.min()), 4),
               maximum=round(float(cos.max()), 4),
               n_below_0p99=int((cos < 0.99).sum()))
    want = {k: PROSTT5_SUPERSEDED[k] for k in got}
    if got != want:
        raise ValueError(
            f'{path} against the deposited ProstT5 matrix gives {got}, not the '
            f'declared {want}: PROSTT5_SUPERSEDED describes another pair of '
            f'matrices. Re-state it or supply the matrix it names.')
    print('prostt5 against the superseded matrix:', got)
    return got


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--compare', metavar='NPY',
                    help='recompute the per-target cosine of the deposited '
                         'ProstT5 matrix against a superseded one and check it '
                         'against PROSTT5_SUPERSEDED; builds nothing')
    ap.add_argument('--model', choices=sorted(MODELS),
                    help='build one matrix; default builds the representation pair')
    ap.add_argument('--overwrite', action='store_true',
                    help='rebuild a matrix even when its file already exists')
    ap.add_argument("--out", default="data/embeddings_rebuilt")
    a = ap.parse_args()
    if a.compare:
        compare_prostt5(a.compare)
        return
    OUT = pathlib.Path(a.out)
    if OUT.resolve() == pathlib.Path("data/embeddings").resolve():
        raise ValueError("Frozen experiment inputs cannot be overwritten")
    OUT.mkdir(parents=True, exist_ok=True)
    for key in ([a.model] if a.model else list(DEFAULT)):
        build_one(key, a.overwrite)
    prov = _load_provenance()
    _backfill(prov)
    if prov:
        json.dump(prov, open(OUT / 'provenance.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
