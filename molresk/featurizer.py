"""
Leak-free anchor standardization, multiview nonnegative structural feature scaling,
scaffold/temporal fold partitioning, and frozen encoder feature extraction.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

# Five nonnegative structural feature blocks totaling 4290 dimensions
FP_BLOCKS: Tuple[Tuple[int, int], ...] = (
    (0, 1024),      # Morgan circular binary fingerprint (radius=2, 1024)
    (1024, 2048),   # Hashed Morgan circular log(1+count) (radius=2, 1024)
    (2048, 4096),   # AtomPair 2D topological log(1+count) (2048)
    (4096, 4263),   # MACCS 167 binary structural keys
    (4263, 4290),   # RDKit BaseFeatures.fdef pharmacophore presence indicators (27)
)
BIN_SINGLE_COLS = np.r_[np.arange(0, 1024), np.arange(4096, 4263)]

_SCAFFOLD_MEMO: Dict[str, str] = {}


def standardize_descriptors_on_anchor(
    phys_all: np.ndarray,
    anchor_idx: np.ndarray,
    clip_bound: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Standardize physicochemical descriptors strictly using anchor set A statistics:
      1. Numerical pre-clip to [-1e6, 1e6];
      2. Z-score standardization via (mean_A, std_A) with zero-variance guard;
      3. Symmetric outlier clipping to [-clip_bound, clip_bound];
      4. Re-centering on A so 1^T P_A = 0^T identically.
    """
    clipped = np.clip(np.asarray(phys_all, dtype=np.float64), -1e6, 1e6)
    sub = clipped[anchor_idx]
    mu = sub.mean(axis=0, keepdims=True)
    sd = sub.std(axis=0, keepdims=True)
    sd = np.where(sd > 1e-8, sd, 1.0)
    z = np.clip((clipped - mu) / sd, -float(clip_bound), float(clip_bound))
    center = z[anchor_idx].mean(axis=0, keepdims=True)
    p_all = (z - center).astype(np.float64)
    return p_all, p_all[anchor_idx]


def scale_multiview_counts_on_anchor(
    fp_all: np.ndarray,
    anchor_idx: np.ndarray,
    mode: str = "rawcount_mv",
) -> np.ndarray:
    """
    Scale the five nonnegative structural feature blocks strictly on anchor set A.
    Supported modes:
      - 'rawcount_mv' (MolResK primary): each block divided by max(median_{i in A, ||c_{i,m}||_1 > 0} ||c_{i,m}||_1, 1.0)
      - 'bin_rich': binary presence indicator across all 4290 channels
      - 'bin_single': binary Morgan (1024) + MACCS (167) baseline
    """
    if mode == "bin_single":
        return (fp_all[:, BIN_SINGLE_COLS] > 0).astype(np.float32)
    if mode == "bin_rich":
        return (fp_all[:, :4290] > 0).astype(np.float32)
    if mode != "rawcount_mv":
        raise ValueError(f"Unsupported multiview count scaling mode: {mode!r}")

    parts = []
    for a, b in FP_BLOCKS:
        blk = np.clip(fp_all[:, a:b].astype(np.float32), 0.0, None)
        l1_anc = blk[anchor_idx].sum(axis=1)
        pos = l1_anc > 0
        s_b = float(np.median(l1_anc[pos])) if pos.any() else 1.0
        s_b = max(s_b, 1.0)
        parts.append(blk / s_b)
    return np.concatenate(parts, axis=1)


def canonicalize_smiles(smi: str) -> str:
    """Return canonical isomeric SMILES or stripped input string if unparsable."""
    mol = Chem.MolFromSmiles(str(smi))
    if mol is None:
        return str(smi).strip()
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def bemis_murcko_scaffolds(smiles_list: np.ndarray | List[str]) -> np.ndarray:
    """Extract canonical achiral Bemis-Murcko scaffold strings with memoization."""
    out = []
    for idx, s in enumerate(smiles_list):
        s_str = str(s)
        cached_sc = _SCAFFOLD_MEMO.get(s_str)
        if cached_sc is not None:
            out.append(cached_sc)
            continue
        mol = Chem.MolFromSmiles(s_str)
        if mol is None:
            sc_val = f"__invalid_{idx}"
        else:
            sc = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
            sc_val = sc if sc else "__acyclic__"
        _SCAFFOLD_MEMO[s_str] = sc_val
        out.append(sc_val)
    return np.asarray(out, dtype=object)


def build_scaffold_oof_folds(
    smiles_tr: np.ndarray | List[str],
    n_folds: int = 5,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Deterministic greedy largest-scaffold-first balanced K-fold partition of D_train:
      I_fit^{(k)} = D_train \\ I_k,   I_hold^{(k)} = I_k.
    Returns local indices (tr_f, val_f) in {0, ..., n_train - 1}.
    """
    scaffs = bemis_murcko_scaffolds(smiles_tr)
    buckets: Dict[str, List[int]] = {}
    for i, sc in enumerate(scaffs):
        buckets.setdefault(str(sc), []).append(i)
    sorted_keys = sorted(buckets.keys(), key=lambda k: (-len(buckets[k]), k))
    fold_bins: List[List[int]] = [[] for _ in range(n_folds)]
    fold_sizes = np.zeros(n_folds, dtype=np.int64)
    for k in sorted_keys:
        members = buckets[k]
        target_f = int(np.argmin(fold_sizes))
        fold_bins[target_f].extend(members)
        fold_sizes[target_f] += len(members)
    all_idx = np.arange(len(smiles_tr), dtype=np.int64)
    folds = []
    for f in range(n_folds):
        val_f = np.sort(np.asarray(fold_bins[f], dtype=np.int64))
        tr_f = np.setdiff1d(all_idx, val_f, assume_unique=True)
        folds.append((tr_f, val_f))
    return folds


def build_forward_time_folds(
    n_train: int,
    n_blocks: int = 4,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Chronological expanding-prefix forward-chaining folds over ordered blocks B_0, ..., B_{n_blocks-1}:
      I_fit^{(k)} = union_{j < k} B_j,   I_hold^{(k)} = B_k,   for k = 1, ..., n_blocks - 1.
    Block B_0 has no historical prefix and never receives out-of-fold predictions,
    strictly preventing future-block training leakage.
    """
    edges = np.linspace(0, n_train, n_blocks + 1, dtype=np.int64)
    folds = []
    for k in range(1, n_blocks):
        tr_f = np.arange(0, edges[k], dtype=np.int64)
        val_f = np.arange(edges[k], edges[k + 1], dtype=np.int64)
        folds.append((tr_f, val_f))
    return folds


@torch.no_grad()
def extract_foundation_embeddings(
    smiles_arr: np.ndarray | List[str],
    model_dir: str | Path,
    max_length: int = 128,
    device: str | torch.device = "cuda:0",
    batch_size: int = 512,
    is_distilbert: bool = False,
) -> Dict[str, object]:
    """Extract attention-masked mean-pooled L2-normalized embeddings from a pretrained 1D chemical language model."""
    from transformers import AutoConfig, AutoModel, BertTokenizer, PreTrainedTokenizerFast

    import json
    import tempfile
    from transformers import AutoTokenizer

    model_ref = str(model_dir)
    local_dir = Path(model_ref)
    dev = torch.device(device)
    cfg = AutoConfig.from_pretrained(model_ref)
    if is_distilbert:
        tokenizer = BertTokenizer.from_pretrained(model_ref)
    elif local_dir.is_dir() and (local_dir / "tokenizer_fixed.json").exists():
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=str(local_dir / "tokenizer_fixed.json"),
            cls_token="[CLS]", sep_token="[SEP]", pad_token="[PAD]", mask_token="[MASK]", unk_token="[UNK]",
        )
    else:
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_ref)
        except Exception:
            if local_dir.is_dir() and (local_dir / "tokenizer.json").exists():
                raw_tok_path = local_dir / "tokenizer.json"
            else:
                from huggingface_hub import hf_hub_download
                raw_tok_path = Path(hf_hub_download(repo_id=model_ref, filename="tokenizer.json"))
            tok_obj = json.loads(raw_tok_path.read_text(encoding="utf-8"))
            tok_obj["added_tokens"] = []
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
                json.dump(tok_obj, tf)
                tmp_tok = tf.name
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_file=tmp_tok,
                cls_token="[CLS]", sep_token="[SEP]", pad_token="[PAD]", mask_token="[MASK]", unk_token="[UNK]",
            )
    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    model = AutoModel.from_pretrained(model_ref, config=cfg).to(device=dev, dtype=dtype).eval()

    smiles_list = [str(s) for s in smiles_arr]
    n = len(smiles_list)
    d_emb = int(cfg.hidden_size)
    out_mean = np.empty((n, d_emb), dtype=np.float32)
    n_truncated = 0

    for start in range(0, n, batch_size):
        batch_smi = smiles_list[start : start + batch_size]
        enc = tokenizer(batch_smi, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        lengths = enc["attention_mask"].sum(dim=1)
        n_truncated += int((lengths >= max_length).sum().item())
        if is_distilbert:
            enc.pop("token_type_ids", None)
        enc = {k: v.to(dev) for k, v in enc.items()}
        hidden = model(**enc).last_hidden_state.float()
        mask = enc["attention_mask"].float().unsqueeze(-1)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        norms = pooled.norm(dim=1, keepdim=True).clamp_min(1e-12)
        out_mean[start : start + batch_size] = (pooled / norms).cpu().numpy().astype(np.float32)

    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "u": out_mean,
        "n_molecules": n,
        "dim": d_emb,
        "max_length": max_length,
        "pct_truncated": round(100.0 * n_truncated / max(n, 1), 3),
    }


_CHEMELEON_ATOMIC_NUMS = list(range(1, 37)) + [53]
_CHEMELEON_DEGREES = [0, 1, 2, 3, 4, 5]
_CHEMELEON_CHARGES = [-1, -2, 1, 2, 0]
_CHEMELEON_CHIRAL = [0, 1, 2, 3]
_CHEMELEON_NUM_HS = [0, 1, 2, 3, 4]
_CHEMELEON_HYB = [
    Chem.rdchem.HybridizationType.S,
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP2D,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
_CHEMELEON_BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]
_CHEMELEON_STEREO = [0, 1, 2, 3, 4, 5]


def _one_hot_unk(val, choices: list) -> List[float]:
    vec = [0.0] * (len(choices) + 1)
    if val in choices:
        vec[choices.index(val)] = 1.0
    else:
        vec[-1] = 1.0
    return vec


def _chemeleon_atom_feat_v2(atom) -> List[float]:
    if atom is None:
        return [0.0] * 72
    f: List[float] = []
    f.extend(_one_hot_unk(atom.GetAtomicNum(), _CHEMELEON_ATOMIC_NUMS))
    f.extend(_one_hot_unk(atom.GetTotalDegree(), _CHEMELEON_DEGREES))
    f.extend(_one_hot_unk(atom.GetFormalCharge(), _CHEMELEON_CHARGES))
    f.extend(_one_hot_unk(int(atom.GetChiralTag()), _CHEMELEON_CHIRAL))
    f.extend(_one_hot_unk(int(atom.GetTotalNumHs()), _CHEMELEON_NUM_HS))
    f.extend(_one_hot_unk(atom.GetHybridization(), _CHEMELEON_HYB))
    f.append(1.0 if atom.GetIsAromatic() else 0.0)
    f.append(float(atom.GetMass()) * 0.01)
    return f


def _chemeleon_bond_feat_v2(bond) -> List[float]:
    if bond is None:
        return [1.0] + [0.0] * 13
    f: List[float] = [0.0]
    bt = bond.GetBondType()
    f.extend([1.0 if bt == c else 0.0 for c in _CHEMELEON_BOND_TYPES])
    f.append(1.0 if bt not in _CHEMELEON_BOND_TYPES else 0.0)
    f.append(1.0 if bond.GetIsConjugated() else 0.0)
    f.append(1.0 if bond.IsInRing() else 0.0)
    st = int(bond.GetStereo())
    f.extend([1.0 if st == s else 0.0 for s in _CHEMELEON_STEREO])
    return f


@torch.no_grad()
def extract_chemeleon_graph_embeddings(
    smiles_arr: np.ndarray | List[str],
    ckpt_path: str | Path | None = None,
) -> Dict[str, object]:
    """Extract L2-normalized 2048-D 2D directed message-passing graph embeddings from pretrained CheMeleon."""
    if ckpt_path is None:
        ckpt_path = os.environ.get("CHEMELEON_CKPT", "models/chemeleon_mp.pt")
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"]
    W_i = sd["W_i.weight"].float()
    W_h = sd["W_h.weight"].float()
    W_o = sd["W_o.weight"].float()
    b_o = sd["W_o.bias"].float()
    depth = int(ckpt.get("hyper_parameters", {}).get("depth", 6))

    smiles_list = [str(s) for s in smiles_arr]
    n = len(smiles_list)
    out_mean = np.zeros((n, 2048), dtype=np.float32)

    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumAtoms() == 0:
            continue
        n_atoms = mol.GetNumAtoms()
        V = torch.tensor([_chemeleon_atom_feat_v2(a) for a in mol.GetAtoms()], dtype=torch.float32)
        if mol.GetNumBonds() == 0:
            H_v = torch.relu(torch.cat([V, torch.zeros((n_atoms, 2048))], dim=1) @ W_o.T + b_o)
            vec = H_v.mean(dim=0)
            norm = vec.norm().clamp_min(1e-12)
            out_mean[idx] = (vec / norm).numpy()
            continue

        src, dst, e_feats, rev_idx = [], [], [], []
        for b in mol.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            bf = _chemeleon_bond_feat_v2(b)
            idx_uv = len(src)
            src.append(u); dst.append(v); e_feats.append(bf)
            idx_vu = len(src)
            src.append(v); dst.append(u); e_feats.append(bf)
            rev_idx.extend([idx_vu, idx_uv])

        src_t = torch.tensor(src, dtype=torch.long)
        dst_t = torch.tensor(dst, dtype=torch.long)
        rev_t = torch.tensor(rev_idx, dtype=torch.long)
        E = torch.tensor(e_feats, dtype=torch.float32)
        H_0 = torch.cat([V[src_t], E], dim=1) @ W_i.T
        H = torch.relu(H_0)
        for _ in range(depth - 1):
            M_v = torch.zeros((n_atoms, 2048), dtype=torch.float32)
            M_v.index_add_(0, dst_t, H)
            M_e = M_v[src_t] - H[rev_t]
            H = torch.relu(H_0 + M_e @ W_h.T)
        M_v = torch.zeros((n_atoms, 2048), dtype=torch.float32)
        M_v.index_add_(0, dst_t, H)
        H_v = torch.relu(torch.cat([V, M_v], dim=1) @ W_o.T + b_o)
        vec = H_v.mean(dim=0)
        norm = vec.norm().clamp_min(1e-12)
        out_mean[idx] = (vec / norm).numpy()

    return {
        "u": out_mean,
        "n_molecules": n,
        "dim": 2048,
        "backbone": "CheMeleon-DMPNN-2048D",
    }


def extract_rdkit_descriptors_and_fingerprints(
    smiles_arr: np.ndarray | List[str],
    descriptor_names: List[str] | None = None,
) -> Dict[str, object]:
    """
    Extract 210 RDKit 2D physicochemical descriptors and 4290-D 5-view substructure
    count fingerprints directly from SMILES strings:
      - Block 0 [0:1024]:    Morgan circular bits (radius=2, 1024)
      - Block 1 [1024:2048]: Morgan circular log(1+count) (radius=2, 1024)
      - Block 2 [2048:4096]: AtomPair 2D topological log(1+count) (2048)
      - Block 3 [4096:4263]: MACCS structural keys (167)
      - Block 4 [4263:4290]: Gobbi/BaseFeatures 2D pharmacophore indicators (27)
    """
    import os
    from rdkit import RDConfig
    from rdkit.Chem import AllChem, ChemicalFeatures, Descriptors, MACCSkeys, rdMolDescriptors

    fdef_name = os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
    pharm_factory = ChemicalFeatures.BuildFeatureFactory(fdef_name)
    pharm_types = [k.split(".")[1] for k in pharm_factory.GetFeatureDefs().keys()]

    fn_map = dict(Descriptors._descList)
    if descriptor_names is not None:
        desc_names = [str(n) for n in descriptor_names]
        desc_fns = [fn_map.get(n) for n in desc_names]
    else:
        desc_names = [n for n, _ in Descriptors._descList]
        desc_fns = [f for _, f in Descriptors._descList]

    smiles_list = [str(s) for s in smiles_arr]
    n = len(smiles_list)
    phys_raw = np.zeros((n, len(desc_fns)), dtype=np.float32)
    fp_4290 = np.zeros((n, 4290), dtype=np.float32)
    canonical_list: List[str] = []

    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumAtoms() == 0:
            canonical_list.append(smi.strip())
            continue
        canonical_list.append(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))

        for j, fn in enumerate(desc_fns):
            if fn is None:
                continue
            try:
                v = float(fn(mol))
                if np.isfinite(v):
                    phys_raw[i, j] = v
            except Exception:
                pass

        try:
            fp_4290[i, 0:1024] = np.asarray(
                list(rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=1024)),
                dtype=np.float32,
            )
        except Exception:
            pass

        try:
            mc = list(AllChem.GetHashedMorganFingerprint(mol, radius=2, nBits=1024))
            fp_4290[i, 1024:2048] = np.log1p(np.asarray(mc, dtype=np.float32))
        except Exception:
            pass

        try:
            ap = list(rdMolDescriptors.GetHashedAtomPairFingerprint(mol, nBits=2048, use2D=True))
            fp_4290[i, 2048:4096] = np.log1p(np.asarray(ap, dtype=np.float32))
        except Exception:
            pass

        try:
            fp_4290[i, 4096:4263] = np.asarray(list(MACCSkeys.GenMACCSKeys(mol)), dtype=np.float32)
        except Exception:
            pass

        try:
            feat_set = {f.GetType() for f in pharm_factory.GetFeaturesForMol(mol)}
            fp_4290[i, 4263:4290] = np.asarray(
                [1.0 if t in feat_set else 0.0 for t in pharm_types], dtype=np.float32
            )
        except Exception:
            pass

    return {
        "phys_raw": phys_raw,
        "fp": fp_4290,
        "descriptor_names": np.asarray(desc_names, dtype=object),
        "canonical": np.asarray(canonical_list, dtype=object),
    }

