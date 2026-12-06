"""M3A: fill in probe_scores and mcm_scores, then run this script."""

import json

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from config import CLASS_NAMES, M0_DIR, ROOT, SEED
from eval_utils import compute_ood_metrics

CACHE = ROOT / "outputs" / "m2" / "clip_cache.npz"
OUTPUT = ROOT / "outputs" / "m3"
PROMPT = "{class}"
TEMPERATURES = (0.01, 0.1, 1.0, 10.0)


def probe_scores(train_x, train_y, eval_x):
    """Return (train_oof_msp, eval_msp), one score per crop."""
    probe = LogisticRegression(max_iter=1000)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # Ask for probabilities for all four classes. Result: [N_train, 4].
    train_probs = cross_val_predict(probe, train_x, train_y, cv=folds, method="predict_proba")
    train_oof_msp = train_probs.max(axis=1)  # One max per crop.

    probe.fit(train_x, train_y)
    eval_probs = probe.predict_proba(eval_x)  # Pass the eval embeddings.
    eval_msp = eval_probs.max(axis= 1)  # One max per crop again.
    return train_oof_msp, eval_msp


def mcm_scores(cosine, temperature):
    """Return max softmax(cosine / temperature) per crop."""
    logits = cosine / temperature
    # Keep row max and row sum at shape [N, 1] for broadcasting.
    exp_logits = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    return probs.max(axis=1)  # One knownness score per crop.


def plot_temperature_sweep(scores_by_t, labels):
    base = labels < 4
    near = np.isin(labels, (4, 5))
    far = labels == 6

    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for name, mask in (("Near-OOV", near), ("Far-OOV", far)):
        metrics = [compute_ood_metrics(scores[base], scores[mask]) for scores in scores_by_t]
        for ax, metric in zip(axes, ("AUROC", "FPR@95")):
            ax.semilogx(TEMPERATURES, [row[metric] for row in metrics], "o-", label=name)
            ax.set(xlabel="Temperature T", ylabel=metric)
            ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / "m3_temperature_sweep.png")
    plt.close(fig)


def main():
    manifest = json.loads((M0_DIR / "crops_manifest.json").read_text(encoding="utf-8"))
    labels = {row["crop_id"]: row["category_id"] for row in manifest}
    with np.load(CACHE) as cache:
        train_x = cache["train_embeddings"]
        eval_x = cache["eval_embeddings"]
        train_y = np.array([labels[crop_id] for crop_id in cache["train_crop_ids"]])
        eval_ids = cache["eval_crop_ids"]
        eval_y = np.array([labels[crop_id] for crop_id in eval_ids])
        prompt_index = cache["prompt_templates"].tolist().index(PROMPT)
        base_text = cache["text_embeddings"][prompt_index, :4]

    msp_oof, msp_eval = probe_scores(train_x, train_y, eval_x)
    tau_msp = float(np.quantile(msp_oof, 0.05))

    # Cached vectors are unit-normalized, so dot product gives cosine.
    train_mcm = mcm_scores(train_x @ base_text.T, 1.0)
    tau_mcm = float(np.quantile(train_mcm, 0.05))
    eval_cosine = eval_x @ base_text.T
    mcm_sweep = np.stack([mcm_scores(eval_cosine, t) for t in TEMPERATURES])

    OUTPUT.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUTPUT / "m3_a_scores.npz", eval_crop_ids=eval_ids, eval_labels=eval_y,
        msp_eval=msp_eval, mcm_eval=mcm_sweep[TEMPERATURES.index(1.0)],
    )
    calibration = {
        "tau_msp": tau_msp, "tau_mcm": tau_mcm, "temperature": 1.0,
        "prompt_template": PROMPT, "base_class_names": CLASS_NAMES[:4],
    }
    (OUTPUT / "m3_calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    plot_temperature_sweep(mcm_sweep, eval_y)


if __name__ == "__main__":
    main()
