# MolResK: Coupling Residualized Pretrained Representations with Multiview Kernels for Molecular Property Prediction

Official open-source implementation, benchmark splits, and result tables accompanying the manuscript:

> **MolResK: Coupling Residualized Pretrained Representations with Multiview Kernels for Molecular Property Prediction**
> Yilong Kang, Lijuan Peng, Chunjiang Liu\*, and Linjiang Chen

---

## 1. Overview

**MolResK** (*Molecular Kernel Learning with Residualized Representations*) integrates explicit chemical features with frozen pretrained molecular representations within a positive-semidefinite kernel learning framework:

$$K(x, x') = K_{\mathrm{base}}(x, x'; \mu)\cdot E_{\mathrm{FM}}(x, x'; \eta, r) = B(x, x')\cdot T_{\mathrm{MV}}(x, x'; \mu)\cdot E_{\mathrm{FM}}(x, x'; \eta, r)$$

- **Classical Multiview Chemical Kernel ($K_{\mathrm{base}} = B \cdot T_{\mathrm{MV}}$)**:
  - $B(x, x')$: Anisotropic Gaussian RBF kernel over 210 standardized RDKit 2D physicochemical descriptors.
  - $T_{\mathrm{MV}}(x, x'; \mu) = \exp[-\mu(1 - S_{\mathrm{MM}}(x, x'))]$: Exponential MinMax similarity kernel over five training-median-$L_1$-balanced non-negative structural views (4,290 dimensions total):
    1. Radius-2 binary Morgan circular fingerprints (1,024-D)
    2. Radius-2 $\log(1+c)$-transformed hashed Morgan count fingerprints (1,024-D)
    3. 2D topological $\log(1+c)$-transformed AtomPair count fingerprints (2,048-D)
    4. MACCS structural keys (167-D)
    5. RDKit `BaseFeatures` 2D pharmacophore presence indicators (27-D)
- **Residualized Pretrained Representation Kernel ($E_{\mathrm{FM}}$)**:
  - Regulates shared linear information between explicit descriptors and frozen pretrained embeddings (`MolDeBERTa-base-123M-mtr` by default; `DistilBERT-MLM` and 2D `CheMeleon` for cross-encoder studies) via training-set descriptor-conditioned ridge residualization ($\lambda \in \{0.01, 0.1, 1, 10, 50\}$).
  - Extracts task-relevant directions via mask-aware orthonormal SIMPLS ($r \in \{8, 16\}$) or retains full-dimensional soft residuals ($r = \infty$), reverting cleanly to $K_{\mathrm{base}}$ when $\eta = 0$ or validation gain falls below $\Delta_{\mathrm{OOF}} = 10^{-3}$.
- **Unified Spectral Readout & Multitask Coupling (`MolResK-MTL`)**:
  - Maps the composite kernel via exact eigendecomposition ($n < 30\text{k}$) or stratified-scaffold Nyström approximation ($m = 2048$ on `HIV` and `MUV`).
  - Solves complete single-task regression in closed form via block Schur-complement kernel ridge regression (satisfying the conditional Sherman–Morrison leave-one-out identity) and masked binary classification / Higham-projected out-of-fold multitask coupling via float64 L-BFGS + Newton-CG polish.

---

## 2. Repository Structure

```text
MolResK/
├── molresk/                        # Core Python package (`pip install -e .`)
│   ├── featurizer.py               # RDKit 210-D descriptors, 5-view fingerprints, splits & frozen encoders
│   ├── subspace.py                 # Descriptor-conditioned ridge residualization & orthonormal SIMPLS
│   ├── kernels.py                  # PSD kernel factors (B, S_MM, T_MV, E_FM, dual-encoder fusion)
│   ├── spectral.py                 # Exact spectral whitening & stratified-scaffold Nyström landmarks
│   ├── solvers.py                  # Schur-complement KRR, conditional LOO, and Kronecker L-BFGS
│   ├── multitask.py                # Out-of-fold prediction correlation & Higham PSD projection
│   ├── selection.py                # Leak-free OOF + validation scoring and parsimony fallback gate
│   ├── metrics.py                  # Observed Macro ROC-AUC, Macro AP, PR-AUC, Pearson r, bootstrap CI
│   └── model.py                    # End-to-end `MolResK` estimator (`fit` / `predict`)
├── data/
│   ├── raw/                        # Raw CSVs for all 13 benchmarks (7 MoleculeNet + 6 Biogen ADME)
│   └── splits/                     # Locked canonical scaffold & chronological split index JSONs
├── benchmarks/                     # Reproducible benchmark, ablation & data-preparation scripts
│   ├── prepare_data.py             # Reconstructs RDKit features & frozen embeddings from `data/raw/`
│   ├── dataset_io.py               # Benchmark dataset loader
│   ├── run_unified_13task_val_upgrade.py
│   ├── run_v2_core_ablation_and_13tasks.py
│   ├── run_v2_metrics_uncertainties_and_regimes.py
│   ├── run_v2_nystrom_landmark_sensitivity.py
│   ├── run_v2_runtime_memory_and_nystrom_audit.py
│   └── run_v2_strengthen_m4_and_overhead.py
├── results/                        # Machine-readable JSON & CSV results for all paper & SI tables
│   ├── supplement_v2_20261123/     # Unified 13-task, ablation, shrinkage, 30-split & SI Tables S5-S13
│   ├── baseline_survey_20261117/   # Same-split Mol-ME & UMSGFNet 3-seed evaluations
│   ├── table2_ka_gat_gem_20261120/ # Same-split KA-GCN, KA-GAT & GEM classification evaluations
│   ├── table2_remaining7_20261120/ # Same-split D-MPNN, AttentiveFP, PretrainGNN, MolCLR, Uni-Mol, SMPT
│   └── table3_adme_20261122/       # Same-split ADME regression baseline evaluations
├── tests/                          # Mathematical invariant, solver convergence & leak-free OOF unit tests
├── train_eval.py                   # Unified CLI for summary tables, feature preparation & model fitting
├── pyproject.toml
├── requirements.txt
└── LICENSE                         # MIT License
```

---

## 3. Installation

```bash
pip install -r requirements.txt
pip install -e .
```

Tested with Python $\ge 3.10$, PyTorch $\ge 2.0$, RDKit $\ge 2023.09$, scikit-learn $\ge 1.3$, SciPy $\ge 1.10$, and Transformers $\ge 4.36$.

---

## 4. Quick Start & Reproducibility

### 4.1 Run Mathematical Invariant & Leak-Free OOF Unit Tests
```bash
python tests/test_molresk_invariants.py
python tests/test_nested_oof.py
python tests/test_solver_and_separate_gates.py
```

### 4.2 Inspect Precomputed Manuscript Benchmark Tables
All machine-readable JSON and CSV tables underlying Main Text Tables 2–5, Figures 2–6, and Supporting Information Tables S5–S13 are archived in `results/`:
```bash
python train_eval.py --stage summary
```

### 4.3 Prepare Features & Run End-to-End Training from Raw SMILES
`data/raw/` and `data/splits/` contain all 13 benchmark CSVs and exact train/validation/test split indices compiled under the Li et al. (*J. Chem. Theory Comput.* 2026) benchmark protocol.

1. **Extract 210-D RDKit descriptors, 4,290-D five-view structural features, and frozen `MolDeBERTa-base-123M-mtr` embeddings** (`max_length=128`, automatically downloaded from Hugging Face [`SaeedLab/MolDeBERTa-base-123M-mtr`](https://huggingface.co/SaeedLab/MolDeBERTa-base-123M-mtr)):
   ```bash
   # Single dataset example (e.g., BACE scaffold split and ADME-rPPB chronological split)
   python train_eval.py --stage prepare --datasets bace adme_rppb --workers 4

   # Or prepare all 13 benchmarks (optionally caching DistilBERT-MLM at max_length=512 as well)
   python train_eval.py --stage prepare --suite all --distilbert-model distilbert-base-uncased --workers 8
   ```
   *(Optional)* For 2D cross-encoder experiments (`CheMeleon`), download `chemeleon_mp.pt` from Zenodo ([DOI: 10.5281/zenodo.15460715](https://doi.org/10.5281/zenodo.15460715)) to `models/chemeleon_mp.pt` (or set `CHEMELEON_CKPT=/path/to/chemeleon_mp.pt`).

2. **Fit & evaluate `MolResK` (or `MolResK-MTL`) under strict leak-free validation selection**:
   ```bash
   # Single-task MolResK
   python train_eval.py --stage fit_eval --datasets bace adme_rppb

   # Multitask OOF-coupled MolResK-MTL (e.g., ClinTox or Tox21)
   python train_eval.py --stage fit_eval --datasets clintox --multitask
   ```

---

## 5. Data Provenance & Licenses

- **MoleculeNet Classification Datasets (`bbbp`, `tox21`, `clintox`, `sider`, `bace`, `hiv`, `muv`)**: Publicly originated from MoleculeNet (Wu et al., *Chem. Sci.* 2018).
- **Biogen ADME Chronological Regression Datasets (`adme_hlm`, `adme_rlm`, `adme_mdr1_er`, `adme_sol`, `adme_hppb`, `adme_rppb`)**: Publicly released by Fang et al. (*J. Chem. Inf. Model.* 2023).
- **Registered Cohorts & Fixed Split Indices**: Compiled and standardized following Li et al. (*J. Chem. Theory Comput.* 2026, `10.1021/acs.jctc.5c02081`).
- **Pretrained Encoders**:
  - `MolDeBERTa-base-123M-mtr`: Hugging Face [`SaeedLab/MolDeBERTa-base-123M-mtr`](https://huggingface.co/SaeedLab/MolDeBERTa-base-123M-mtr) (`DebertaV2Model`, 768-D, `max_length=128`, CC-BY-NC-ND-4.0).
  - `DistilBERT-MLM`: Hugging Face [`distilbert/distilbert-base-uncased`](https://huggingface.co/distilbert/distilbert-base-uncased) (`DistilBertForMaskedLM`, 6 layers, 768-D, `BertTokenizer` with `do_lower_case=True` and `max_length=512`, Apache-2.0; verified `pytorch_model.bin` SHA-256: `e60d71610916da4787c5513c81bc026d415708528295502fb3e1a6fe1485ea7c`).
  - `CheMeleon`: Zenodo [`10.5281/zenodo.15460715`](https://doi.org/10.5281/zenodo.15460715) (`chemeleon_mp.pt`, 2,048-D directed message-passing encoder, Burns et al., *J. Chem. Inf. Model.* 2026, MIT).
- **MolResK Source Code**: Released under the [MIT License](LICENSE).
