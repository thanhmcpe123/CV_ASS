import csv
import json

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedKFold

import eval_utils
from config import M0_DIR, ROOT, SEED, set_seed

M2_OUT = ROOT / "outputs" / "m2"
M3_OUT = ROOT / "outputs" / "m3"

BASE = [0, 1, 2, 3]
NEAR = [4, 5]
FAR = [6]
N_FOLDS = 5


def load_data():
    cache = np.load(M2_OUT / "clip_cache.npz")
    manifest = json.loads((M0_DIR / "crops_manifest.json").read_text(encoding="utf-8"))
    id_to_cls = {int(r["crop_id"]): int(r["category_id"]) for r in manifest}

    train_emb = cache["train_embeddings"].astype(np.float64)
    eval_emb = cache["eval_embeddings"].astype(np.float64)
    train_y = np.array([id_to_cls[int(cid)] for cid in cache["train_crop_ids"]], dtype=int)
    eval_y = np.array([id_to_cls[int(cid)] for cid in cache["eval_crop_ids"]], dtype=int)

    # Unit L2 normalization per crop embedding
    train_emb = train_emb / np.linalg.norm(train_emb, axis=1, keepdims=True)
    eval_emb = eval_emb / np.linalg.norm(eval_emb, axis=1, keepdims=True)
    return train_emb, train_y, eval_emb, eval_y


def compute_prototypes(embeddings, labels):
    # L2-normalized mean vector per base class: mu_c = sum(x_i) / ||sum(x_i)||_2
    prototypes = []
    for c in BASE:
        cls_vecs = embeddings[labels == c]
        proto_sum = np.sum(cls_vecs, axis=0)
        proto = proto_sum / np.linalg.norm(proto_sum)
        prototypes.append(proto)
    return np.array(prototypes, dtype=np.float64)


def score_geometry(embeddings, prototypes):
    raw_scores = np.zeros(len(embeddings), dtype=np.float64)
    ratio_scores = np.zeros(len(embeddings), dtype=np.float64)

    for i, x in enumerate(embeddings):
        # Cosine distance d_c(x) = 1 - cos(x, mu_c)
        dists = []
        for mu in prototypes:
            cos_sim = float(np.dot(x, mu))
            dists.append(1.0 - cos_sim)

        # Nearest (d1) and second-nearest (d2) prototype distances
        dists.sort()
        d1 = dists[0]
        d2 = dists[1]

        # Negate so higher score = more known
        raw_scores[i] = -d1
        ratio_scores[i] = -d1 / (d2 + 1e-8)

    return raw_scores, ratio_scores


def oof_train_scores(train_emb, train_y):
    # 5-fold OOF scoring (prevent train memorization when calibrating tau)
    oof_raw = np.zeros(len(train_emb), dtype=np.float64)
    oof_ratio = np.zeros(len(train_emb), dtype=np.float64)

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for fit_idx, val_idx in skf.split(train_emb, train_y):
        fold_protos = compute_prototypes(train_emb[fit_idx], train_y[fit_idx])
        val_raw, val_ratio = score_geometry(train_emb[val_idx], fold_protos)
        oof_raw[val_idx] = val_raw
        oof_ratio[val_idx] = val_ratio

    return oof_raw, oof_ratio


def eval_near_far(scores, labels, tau=None):
    base_s = scores[np.isin(labels, BASE)]
    near_s = scores[np.isin(labels, NEAR)]
    far_s = scores[np.isin(labels, FAR)]

    near_m = eval_utils.compute_ood_metrics(base_s, near_s)
    far_m = eval_utils.compute_ood_metrics(base_s, far_s)
    base_keep = float(np.mean(base_s >= tau)) if tau is not None else None
    return near_m, far_m, base_keep


def save_table(rows):
    M3_OUT.mkdir(parents=True, exist_ok=True)
    path = M3_OUT / "m3_rejector_table.csv"
    headers = [
        "Rejector",
        "Near_AUROC",
        "Near_FPR95",
        "Far_AUROC",
        "Far_FPR95",
        "Tau_95_OOF",
        "Eval_Base_Keep",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)
    print(f"Saved table: {path}")


def plot_roc(rejectors):
    M3_OUT.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    panels = [
        (axes[0], NEAR, "Near-OOV ROC (Base vs. Stingray & Puffin)"),
        (axes[1], FAR, "Far-OOV ROC (Base vs. Starfish)"),
    ]

    for ax, novel_ids, title in panels:
        for name, scores, labels, ls in rejectors:
            base_mask = np.isin(labels, BASE)
            novel_mask = np.isin(labels, novel_ids)
            base_s = scores[base_mask]
            novel_s = scores[novel_mask]

            y_true = np.concatenate([np.ones(len(base_s)), np.zeros(len(novel_s))])
            fpr, tpr, _ = roc_curve(y_true, np.concatenate([base_s, novel_s]))
            m = eval_utils.compute_ood_metrics(base_s, novel_s)
            ax.plot(fpr, tpr, linestyle=ls, lw=2, label=f"{name} (AUROC={m['AUROC']:.3f}, FPR@95={m['FPR@95']:.3f})")

        # Random baseline and 95% TPR reference line
        ax.plot([0, 1], [0, 1], ":", color="gray", lw=1, label="Random (0.500)")
        ax.axhline(0.95, ls="--", color="crimson", lw=1, alpha=0.6, label="TPR = 0.95")

        ax.set_title(title)
        ax.set_xlabel("False Positive Rate (Novel accepted as Known)")
        ax.set_ylabel("True Positive Rate (Base kept)")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.grid(True, ls="--", alpha=0.4)
        ax.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    out_path = M3_OUT / "m3_near_far_roc.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved plot: {out_path}")


def main():
    set_seed(SEED)

    # 1. Load cached CLIP embeddings and labels
    train_emb, train_y, eval_emb, eval_y = load_data()

    # 2. 5-fold OOF scoring on train_base + 95% keep-rate calibration (no peeking)
    oof_raw, oof_ratio = oof_train_scores(train_emb, train_y)
    tau_d1 = float(np.quantile(oof_raw, 0.05))
    tau_ratio = float(np.quantile(oof_ratio, 0.05))
    print(f"OOF calibrated thresholds (95% keep): tau_d1={tau_d1:.4f} | tau_ratio={tau_ratio:.4f}")

    # 3. Full train_base prototypes -> score eval crops
    prototypes = compute_prototypes(train_emb, train_y)
    eval_raw, eval_ratio = score_geometry(eval_emb, prototypes)

    # 4. Save B's scores
    M3_OUT.mkdir(parents=True, exist_ok=True)
    np.savez(
        M3_OUT / "m3_b_scores.npz",
        oof_raw=oof_raw,
        oof_ratio=oof_ratio,
        eval_raw=eval_raw,
        eval_ratio=eval_ratio,
        tau_d1=tau_d1,
        tau_ratio=tau_ratio,
        prototypes=prototypes,
    )

    # 5. Collect B's scores + Partner A's scores (if available)
    a_path = M3_OUT / "m3_a_scores.npz"
    cal_path = M3_OUT / "m3_calibration.json"
    a_data = np.load(a_path) if a_path.exists() else None
    cal_data = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else {}

    entries = []
    if a_data is not None and "msp_eval" in a_data:
        a_labels = a_data["eval_labels"]
        entries.append(("Linear Probe + MSP (A)", a_data["msp_eval"], a_labels, cal_data.get("tau_msp"), ":"))
    else:
        entries.append(("Linear Probe + MSP (A)", None, None, None, ":"))

    if a_data is not None and "mcm_eval" in a_data:
        a_labels = a_data["eval_labels"]
        entries.append(("Zero-Shot MCM T=1 (A)", a_data["mcm_eval"], a_labels, cal_data.get("tau_mcm"), "-."))
    else:
        entries.append(("Zero-Shot MCM T=1 (A)", None, None, None, "-."))

    entries.append(("Chap08 Raw -d1 (B)", eval_raw, eval_y, tau_d1, "--"))
    entries.append(("Chap08 Ratio -d1/d2 (B)", eval_ratio, eval_y, tau_ratio, "-"))

    # 6. Unified Near/Far evaluation table + ROC plot
    rows = []
    plot_list = []
    for name, scores, labels, tau, ls in entries:
        if scores is None:
            print(f"{name:26s} | N/A (waiting for {a_path.name})")
            rows.append([name, "N/A", "N/A", "N/A", "N/A", "N/A", "N/A"])
            continue

        near_m, far_m, base_keep = eval_near_far(scores, labels, tau)
        tau_str = f"{tau:.4f}" if tau is not None else "N/A"
        keep_str = f"{base_keep:.4f}" if base_keep is not None else "N/A"
        print(
            f"{name:26s} | Near AUROC={near_m['AUROC']:.4f} FPR@95={near_m['FPR@95']:.4f} | "
            f"Far AUROC={far_m['AUROC']:.4f} FPR@95={far_m['FPR@95']:.4f} | EvalKeep={keep_str}"
        )
        rows.append([
            name,
            f"{near_m['AUROC']:.4f}",
            f"{near_m['FPR@95']:.4f}",
            f"{far_m['AUROC']:.4f}",
            f"{far_m['FPR@95']:.4f}",
            tau_str,
            keep_str,
        ])
        plot_list.append((name, scores, labels, ls))

    save_table(rows)
    plot_roc(plot_list)


if __name__ == "__main__":
    main()
