#!/usr/bin/env python3
"""Build leak-free v2 figure_data_v2.json from supplement_v2_20261123 outputs."""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(r"e:\paper\UMSGFNet")
SUP = ROOT / "MolResK" / "results" / "supplement_v2_20261123"
FIG_V1 = ROOT / "MolResK" / "results" / "table3_adme_20261122" / "figure_data.json"
OUT_JSON = SUP / "figure_data_v2.json"

CLS_5 = ["bace", "bbbp", "clintox", "sider", "tox21"]
ADME_6 = ["adme_hlm", "adme_rlm", "adme_mdr1_er", "adme_sol", "adme_hppb", "adme_rppb"]
ALL_11 = CLS_5 + ADME_6


def reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    yt = np.asarray(y_true, dtype=float).reshape(-1)
    yp = np.asarray(y_pred, dtype=float).reshape(-1)
    r_p = float(pearsonr(yt, yp)[0])
    rho_s = float(spearmanr(yt, yp).statistic)
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    mae = float(np.mean(np.abs(yt - yp)))
    return {
        "pearson_r": round(r_p, 4),
        "spearman_r": round(rho_s, 4),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
    }


def logit_stats(probs_1d: np.ndarray, y_1d: np.ndarray):
    p_clip = np.clip(np.asarray(probs_1d, dtype=float).reshape(-1), 1e-6, 1.0 - 1e-6)
    logits = np.log(p_clip / (1.0 - p_clip))
    logits_std = (logits - logits.mean()) / max(float(logits.std()), 1e-8)
    pos = logits_std[y_1d == 1]
    neg = logits_std[y_1d == 0]
    pooled_sd = math.sqrt(0.5 * (float(pos.var()) + float(neg.var())))
    cohen_d = float((pos.mean() - neg.mean()) / max(pooled_sd, 1e-8))
    overlap_pct = float(100.0 * np.mean(np.abs(logits_std) < 0.25))
    return logits_std.round(4).tolist(), round(cohen_d, 3), round(overlap_pct, 2)


def main() -> None:
    v1 = json.loads(FIG_V1.read_text(encoding="utf-8"))
    u2 = json.loads((SUP / "unified_13task_v2.json").read_text(encoding="utf-8"))
    t2 = json.loads((SUP / "tabular_and_shrinkage_v2.json").read_text(encoding="utf-8"))
    c2 = json.loads((SUP / "core_ablation_11tasks_v2.json").read_text(encoding="utf-8"))
    bundle_path = SUP / "review_fixes_v2_bundle.json"
    if bundle_path.exists():
        g0 = json.loads(bundle_path.read_text(encoding="utf-8"))["gpu0_fig3a_fig5_bbbp_muv"]
    else:
        g0 = json.loads((SUP / "review_fix_gpu0.json").read_text(encoding="utf-8"))

    # 1. Part 1: 100% leak-free v2 core ablation across 11 tasks
    per_ds_p1 = {}
    for ds in ALL_11:
        per_ds_p1[ds] = dict(c2["per_dataset"][ds]["scores"])
    arm_keys = list(per_ds_p1["bace"].keys())
    p1_out = {
        "protocol": "100% leak-free inner-OOF + official D_val selection on frozen v2",
        "per_dataset": per_ds_p1,
        "cls_5task_mean_auc": {k: round(float(np.mean([per_ds_p1[ds][k] for ds in CLS_5])), 4) for k in arm_keys},
        "adme_6task_mean_pearson": {k: round(float(np.mean([per_ds_p1[ds][k] for ds in ADME_6])), 4) for k in arm_keys},
    }

    # 2. Part 2: Cross-encoder scores from unified_13task_v2 + modality_attribution_pct & collinearity_r2
    p2_out = {}
    for ds in ALL_11:
        sc_u = u2["single_and_cross_encoder"][ds]["scores"]
        col_u = u2["single_and_cross_encoder"][ds]["collinearity_r2"]
        p2_out[ds] = {
            "scores": {
                "Classical_No_FM": sc_u["Exact_B_TMV"],
                "1D_DistilBERT_MLM": sc_u["MolResK_1D_DistilBERT"],
                "1D_MolDeBERTa_mtr": sc_u["MolResK_1D_MolDeBERTa"],
                "2D_CheMeleon_DMPNN": sc_u["MolResK_2D_CheMeleon"],
                "Dual_1D_2D_FM": sc_u["MolResK_Dual_1D_2D"],
            },
            "collinearity_r2": col_u,
            "offdiag_log_dissimilarity_dispersion": g0["fig3a_dispersion"][ds],
        }

    # 3. Part 3: Lambda shrinkage from tabular_and_shrinkage_v2.json
    p3_out = t2["lambda_shrinkage_11tasks"]

    # 4. Part 4: Parity, Boundary & Similarity Regimes using v2 predictions
    par_v1 = v1["part4_parity_boundary_extrapolation"]["regression_parity"]
    bnd_v1 = v1["part4_parity_boundary_extrapolation"]["classification_boundary"]

    parity_out = {}
    sim_out = {}
    for ds in ADME_6:
        z = np.load(SUP / "preds" / f"{ds}_all_arms.npz")
        yt = np.asarray(par_v1[ds]["y_true"], dtype=float)
        pm_mrk = np.asarray(z["MolResK_1D_MolDeBERTa_test"], dtype=float).reshape(-1)
        pm_base = np.asarray(z["Exact_B_TMV_test"], dtype=float).reshape(-1)
        pm_efm = np.asarray(z["Standalone_E_FM_test"], dtype=float).reshape(-1)
        pm_trd = np.asarray(z["MolResK_Trend_Active_test"], dtype=float).reshape(-1)
        pm_mme = np.asarray(par_v1[ds]["pred_molme"], dtype=float)
        pm_ums = np.asarray(par_v1[ds]["pred_umsg"], dtype=float)
        s_max = np.asarray(par_v1[ds]["s_max"], dtype=float)

        parity_out[ds] = {
            "y_true": yt.round(4).tolist(),
            "pred_molresk": pm_mrk.round(4).tolist(),
            "pred_molme": pm_mme.round(4).tolist(),
            "pred_umsg": pm_ums.round(4).tolist(),
            "s_max": s_max.round(4).tolist(),
            "metrics": {
                "MolResK": reg_metrics(yt, pm_mrk),
                "MolME": reg_metrics(yt, pm_mme),
                "UMSGFNet": reg_metrics(yt, pm_ums),
            },
        }

        bins = {
            "near_ge_0.45": s_max >= 0.45,
            "mid_0.30_0.45": (s_max >= 0.30) & (s_max < 0.45),
            "far_lt_0.30": s_max < 0.30,
        }
        b_dict = {}
        for blab, mb in bins.items():
            nb = int(mb.sum())
            if nb == 0:
                b_dict[blab] = {"n": 0}
                continue
            b_dict[blab] = {
                "n": nb,
                "K_base_rmse": round(float(np.sqrt(np.mean((yt[mb] - pm_base[mb]) ** 2))), 4),
                "MolResK_rmse": round(float(np.sqrt(np.mean((yt[mb] - pm_mrk[mb]) ** 2))), 4),
                "MolResK_Trend_rmse": round(float(np.sqrt(np.mean((yt[mb] - pm_trd[mb]) ** 2))), 4),
                "Standalone_EFM_rmse": round(float(np.sqrt(np.mean((yt[mb] - pm_efm[mb]) ** 2))), 4),
                "MolME_rmse": round(float(np.sqrt(np.mean((yt[mb] - pm_mme[mb]) ** 2))), 4),
                "UMSGFNet_rmse": round(float(np.sqrt(np.mean((yt[mb] - pm_ums[mb]) ** 2))), 4),
            }
        sim_out[ds] = b_dict

    boundary_out = {}
    for ds in ["bace", "bbbp", "clintox"]:
        z = np.load(SUP / "preds" / f"{ds}_all_arms.npz")
        p_mrk_raw = np.asarray(z["MolResK_1D_MolDeBERTa_test"], dtype=float)
        yt_1d = np.asarray(bnd_v1[ds]["y_true"], dtype=int)
        if ds == "clintox":
            # CT_TOX is column 1 (all 145 test samples observed in ClinTox)
            p_mrk_1d = p_mrk_raw[:, 1]
        else:
            p_mrk_1d = p_mrk_raw.reshape(-1)
            if len(p_mrk_1d) != len(yt_1d):
                raise ValueError(f"Length mismatch on {ds}: {len(p_mrk_1d)} vs {len(yt_1d)}")
        l_mrk, cd_mrk, ov_mrk = logit_stats(p_mrk_1d, yt_1d)
        boundary_out[ds] = {
            "y_true": yt_1d.tolist(),
            "mw": bnd_v1[ds]["mw"],
            "MolResK": {"logits_std": l_mrk, "cohen_d": cd_mrk, "boundary_overlap_pct": ov_mrk},
            "MolME": bnd_v1[ds]["MolME"],
            "UMSGFNet": bnd_v1[ds]["UMSGFNet"],
        }

    # 5. Part 5: Update rescue cases pred_molresk & abs_err_molresk to exact v2
    cases_out = []
    for c in v1["part5_retrieval_tsne_rescue"]["chemical_rescue_cases"]:
        c_new = dict(c)
        ds = c["dataset"]
        pos = int(c["test_pos"])
        z = np.load(SUP / "preds" / f"{ds}_all_arms.npz")
        pm = float(np.asarray(z["MolResK_1D_MolDeBERTa_test"], dtype=float).reshape(-1)[pos])
        yt_c = float(c["y_true"])
        c_new["pred_molresk"] = round(pm, 3)
        c_new["abs_err_molresk"] = round(abs(yt_c - pm), 3)
        cases_out.append(c_new)

    p5_out = {
        "retrieval": g0["retrieval_v2"],
        "tsne": g0["tsne_v2"],
        "chemical_rescue_cases": cases_out,
    }

    full_out = {
        "version": "molresk_v2_float64_certified_separate_gate",
        "part1_ablation": p1_out,
        "part2_cross_encoder": p2_out,
        "part3_lambda_shrinkage": p3_out,
        "part4_parity_boundary_extrapolation": {
            "regression_parity": parity_out,
            "classification_boundary": boundary_out,
            "similarity_regimes": sim_out,
        },
        "part5_retrieval_tsne_rescue": p5_out,
    }
    OUT_JSON.write_text(json.dumps(full_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {OUT_JSON}")

    print("\n--- Summary of v2 Figure Numbers ---")
    for ds in ["adme_mdr1_er", "adme_hppb", "adme_rppb"]:
        m = parity_out[ds]["metrics"]
        print(f"Parity {ds}: MolResK RMSE={m['MolResK']['rmse']:.4f}, Mol-ME(ens) RMSE={m['MolME']['rmse']:.4f}, UMSG(ens) RMSE={m['UMSGFNet']['rmse']:.4f}")
    for ds in ["clintox", "bace", "bbbp"]:
        b = boundary_out[ds]
        print(f"Boundary {ds}: MolResK d={b['MolResK']['cohen_d']:.2f} (amb={b['MolResK']['boundary_overlap_pct']:.1f}%), "
              f"Mol-ME d={b['MolME']['cohen_d']:.2f} (amb={b['MolME']['boundary_overlap_pct']:.1f}%), "
              f"UMSG d={b['UMSGFNet']['cohen_d']:.2f} (amb={b['UMSGFNet']['boundary_overlap_pct']:.1f}%)")
    for ds in ADME_6:
        s = sim_out[ds]
        print(f"SimRegime {ds}: near(n={s['near_ge_0.45']['n']}) MRK={s['near_ge_0.45']['MolResK_rmse']:.4f}, MME={s['near_ge_0.45']['MolME_rmse']:.4f}, UMS={s['near_ge_0.45']['UMSGFNet_rmse']:.4f} | "
              f"mid(n={s['mid_0.30_0.45']['n']}) PureEFM={s['mid_0.30_0.45']['Standalone_EFM_rmse']:.4f} -> MRK={s['mid_0.30_0.45']['MolResK_rmse']:.4f}")
    print("\nLambda shrinkage v2:")
    for ds in ["clintox", "adme_rppb", "adme_mdr1_er", "sider", "tox21"]:
        row = p3_out[ds]
        print(f"  {ds}: 0.001={row['0.001']['test_score']:.4f}, 0.1={row['0.1']['test_score']:.4f}, 1.0={row['1.0']['test_score']:.4f}, 10.0={row['10.0']['test_score']:.4f}, inf={row['inf']['test_score']:.4f}")
    print("\nSelected 4 Rescue Cases v2:")
    for ds_t, pos_t in [("adme_rppb", 28), ("adme_hlm", 142), ("adme_mdr1_er", 17), ("adme_sol", 412)]:
        for c in cases_out:
            if c["dataset"] == ds_t and int(c["test_pos"]) == pos_t:
                print(f"  {ds_t} #{pos_t} (s_max={c['s_max']:.2f}): y={c['y_true']:.2f} | MolResK={c['pred_molresk']:.2f} (|e|={c['abs_err_molresk']:.2f}) | MolME={c['pred_molme']:.2f} (|e|={c['abs_err_molme']:.2f}) | UMSG={c['pred_umsg']:.2f} (|e|={c['abs_err_umsg']:.2f})")
                break


if __name__ == "__main__":
    main()
