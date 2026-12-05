import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

BASE = [0, 1, 2, 3]
NEAR = [4, 5]
FAR = [6]
ALL_CLS = BASE + NEAR + FAR


def iou_one(a, b):
    # Compute IoU for one pair of [x, y, w, h] boxes
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[0] + a[2], b[0] + b[2])
    y2 = min(a[1] + a[3], b[1] + b[3])

    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = a[2] * a[3] + b[2] * b[3] - inter
    if union <= 0:
        return 0.0
    return inter / union


def box_iou(b1, b2):
    out = np.zeros((len(b1), len(b2)))
    for i, a in enumerate(b1):
        for j, b in enumerate(b2):
            out[i, j] = iou_one(a, b)
    return out


def greedy_match(p_boxes, p_scores, g_boxes, iou_thr=0.5):
    n = len(p_boxes)
    is_tp = np.zeros(n, dtype=bool)
    gt_idx = np.full(n, -1)
    ious_out = np.zeros(n)
    if n == 0 or len(g_boxes) == 0:
        return is_tp, gt_idx, ious_out

    ious = box_iou(p_boxes, g_boxes)
    used = np.zeros(len(g_boxes), dtype=bool)
    order = np.argsort(-np.array(p_scores, dtype=float))

    for i in order:
        best_j = -1
        best_iou = -1.0
        for j in range(len(g_boxes)):
            if not used[j] and ious[i, j] > best_iou:
                best_iou = ious[i, j]
                best_j = j
        if best_iou >= iou_thr:
            is_tp[i] = True
            gt_idx[i] = best_j
            ious_out[i] = best_iou
            used[best_j] = True
    return is_tp, gt_idx, ious_out


def _ap(n_gt, scores, tp):
    if n_gt == 0 or len(scores) == 0:
        return 0.0
    order = np.argsort(-scores)
    tp = tp[order].astype(float)

    cum_tp = np.cumsum(tp)
    rec = cum_tp / n_gt
    prec = cum_tp / np.arange(1, len(tp) + 1)

    # Smooth the precision curve monotonically from right to left
    prec_env = np.maximum.accumulate(prec[::-1])[::-1]
    rec_prev = np.concatenate(([0.0], rec[:-1]))
    return float(np.sum((rec - rec_prev) * prec_env))


def compute_ap50(gt, preds, bootstrap=200, seed=42):
    img_ids = sorted({g["image_id"] for g in gt} | {p["image_id"] for p in preds})

    # Pre-match once per (class, image) so bootstrap runs fast
    table = {c: [] for c in ALL_CLS}
    for c in ALL_CLS:
        for img in img_ids:
            gb = [g["bbox"] for g in gt if g["image_id"] == img and g["category_id"] == c]
            pl = [p for p in preds if p["image_id"] == img and p.get("category_id") == c]
            pb = [p["bbox"] for p in pl]
            sc = np.array([p.get("score", 1.0) for p in pl], dtype=float)
            tp, _, _ = greedy_match(pb, sc, gb)
            table[c].append((len(gb), sc, tp))

    def eval_idx(idxs):
        res = {}
        for c in ALL_CLS:
            n_gt = sum(table[c][i][0] for i in idxs)
            if n_gt == 0:
                res[c] = None
            else:
                sc = np.concatenate([table[c][i][1] for i in idxs])
                tp = np.concatenate([table[c][i][2] for i in idxs])
                res[c] = _ap(n_gt, sc, tp)
        return res

    full = eval_idx(range(len(img_ids)))
    per_class = {c: (0.0 if full[c] is None else full[c]) for c in ALL_CLS}

    def macro(ap_dict, cls_ids):
        vals = [ap_dict[c] for c in cls_ids if ap_dict[c] is not None]
        return float(np.mean(vals)) if vals else 0.0

    out = {
        "per_class": per_class,
        "Base": macro(full, BASE),
        "Near-OOV": macro(full, NEAR),
        "Far-OOV": macro(full, FAR),
        "ci_95": {},
    }

    if bootstrap > 0 and img_ids:
        rng = np.random.default_rng(seed)
        draws = {k: [] for k in ALL_CLS + ["Base", "Near-OOV", "Far-OOV"]}
        for _ in range(bootstrap):
            sample = rng.integers(0, len(img_ids), size=len(img_ids))
            ap = eval_idx(sample)
            for c in ALL_CLS:
                if ap[c] is not None:
                    draws[c].append(ap[c])
            for name, ids in [("Base", BASE), ("Near-OOV", NEAR), ("Far-OOV", FAR)]:
                vals = [ap[c] for c in ids if ap[c] is not None]
                if vals:
                    draws[name].append(float(np.mean(vals)))
        for k, v in draws.items():
            if v:
                lo, hi = np.percentile(v, [2.5, 97.5])
                out["ci_95"][k] = (float(lo), float(hi))
            else:
                out["ci_95"][k] = (0.0, 0.0)
    return out


def compute_recall_at_k(gt, preds, k=20):
    tiers = {"Base": BASE, "Near-OOV": NEAR, "Far-OOV": FAR}
    n_gt = {t: 0 for t in tiers}
    ious = {t: [] for t in tiers}

    for img in {g["image_id"] for g in gt}:
        gl = [g for g in gt if g["image_id"] == img]
        pl = [p for p in preds if p["image_id"] == img]
        pl = sorted(pl, key=lambda p: -p.get("score", 1.0))[:k]

        pb = [p["bbox"] for p in pl]
        ps = [p.get("score", 1.0) for p in pl]
        gb = [g["bbox"] for g in gl]
        tp, gi, mi = greedy_match(pb, ps, gb)

        for g in gl:
            for t, ids in tiers.items():
                if g["category_id"] in ids:
                    n_gt[t] += 1
        for i, hit in enumerate(tp):
            if hit:
                cat = gl[gi[i]]["category_id"]
                for t, ids in tiers.items():
                    if cat in ids:
                        ious[t].append(mi[i])

    out = {}
    for t in tiers:
        rec = len(ious[t]) / n_gt[t] if n_gt[t] > 0 else 0.0
        mean_iou = float(np.mean(ious[t])) if ious[t] else 0.0
        out[t] = {"recall": rec, "mean_iou": mean_iou}
    return out


def compute_open_set(gt, preds, conf=0.25):
    novel = set(NEAR + FAR)
    n_novel = sum(1 for g in gt if g["category_id"] in novel)
    u_hit = 0
    a_ose = 0

    for img in {g["image_id"] for g in gt}:
        gl = [g for g in gt if g["image_id"] == img]
        pl = [p for p in preds if p["image_id"] == img and p.get("score", 1.0) >= conf]

        pb = [p["bbox"] for p in pl]
        ps = [p.get("score", 1.0) for p in pl]
        gb = [g["bbox"] for g in gl]
        tp, gi, _ = greedy_match(pb, ps, gb)

        for i, hit in enumerate(tp):
            if hit and gl[gi[i]]["category_id"] in novel:
                pred_cat = pl[i].get("category_id")
                if pred_cat == "unknown":
                    u_hit += 1
                elif pred_cat in BASE:
                    a_ose += 1

    u_recall = u_hit / n_novel if n_novel > 0 else 0.0
    return {"U-Recall": u_recall, "A-OSE": a_ose}


def compute_ood_metrics(base_scores, novel_scores):
    y = np.concatenate([np.ones(len(base_scores)), np.zeros(len(novel_scores))])
    s = np.concatenate([base_scores, novel_scores])
    fpr, tpr, _ = roc_curve(y, s)
    idx = min(int(np.searchsorted(tpr, 0.95)), len(fpr) - 1)
    return {"AUROC": float(roc_auc_score(y, s)), "FPR@95": float(fpr[idx])}
