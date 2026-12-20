import csv
import json
import shutil
import time

import cv2
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO

import eval_utils
from config import AQUARIUM_DIR, BASE_DIR, CLASS_NAMES, CLEAN_DIR, DATA_DIR, M0_DIR, M1_OUT, M1_RUNS, ROOT, SEED, set_seed

M4_OUT = ROOT / "outputs" / "m4"
M4_RUNS = ROOT / "runs" / "m4"
SYN_DIR = DATA_DIR / "m4_syn"

BASE_NAMES = CLASS_NAMES[:4]
MODES_5SHOT = ["hard", "feather", "poisson"]


def load_eval_data():
    eval_images = json.loads((M0_DIR / "eval_images.json").read_text(encoding="utf-8"))
    eval_gt = json.loads((M0_DIR / "eval_gt.json").read_text(encoding="utf-8"))
    return eval_images, eval_gt


def measure_fps(model, eval_images, conf=0.25):
    # GPU warmup (5 images) + cuda synchronize before/after timing
    device = 0 if torch.cuda.is_available() else "cpu"
    paths = [str(AQUARIUM_DIR / rec["image_path"]) for rec in eval_images]
    for p in paths[:5]:
        model.predict(p, conf=conf, device=device, verbose=False)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for p in paths:
        model.predict(p, conf=conf, device=device, verbose=False)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return len(paths) / elapsed if elapsed > 0 else 0.0


def predict_yolo(weight_path, eval_images, save_path, conf=0.01, class_names=None):
    if save_path.exists():
        return json.loads(save_path.read_text(encoding="utf-8")), None

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(weight_path))
    if class_names is not None:
        model.set_classes(class_names)

    fps = measure_fps(model, eval_images, conf=conf)
    preds = []
    for rec in eval_images:
        res = model.predict(str(AQUARIUM_DIR / rec["image_path"]), conf=conf, device=device, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            continue

        xyxy = res.boxes.xyxy.cpu().numpy()
        scores = res.boxes.conf.cpu().numpy()
        classes = res.boxes.cls.cpu().numpy().astype(int)
        for box, sc, cls_id in zip(xyxy, scores, classes):
            x1, y1, x2, y2 = box
            preds.append({
                "image_id": int(rec["image_id"]),
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "category_id": int(cls_id),
                "score": float(sc),
            })

    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(preds, indent=2), encoding="utf-8")
    return preds, fps


def make_5shot_dataset(mode):
    # Combine clean_base_imgs (0..3) + matched synthetic dataset (4..6)
    syn_path = SYN_DIR / f"syn_{mode}"
    if not syn_path.exists():
        return None

    ds_dir = DATA_DIR / f"aquarium_5shot_{mode}"
    train_img_out = ds_dir / "train" / "images"
    train_lbl_out = ds_dir / "train" / "labels"
    if ds_dir.exists():
        shutil.rmtree(ds_dir)
    train_img_out.mkdir(parents=True, exist_ok=True)
    train_lbl_out.mkdir(parents=True, exist_ok=True)

    for src_dir in [CLEAN_DIR / "train", syn_path]:
        for img_p in (src_dir / "images").iterdir():
            shutil.copy2(img_p, train_img_out / img_p.name)
        for lbl_p in (src_dir / "labels").iterdir():
            shutil.copy2(lbl_p, train_lbl_out / lbl_p.name)

    yaml_path = ds_dir / "data.yaml"
    yaml_path.write_text(
        f'path: "{DATA_DIR.resolve().as_posix()}"\n'
        f"train: aquarium_5shot_{mode}/train/images\n"
        "val: aquarium_base/dev_base/images\n"
        "nc: 7\n"
        f"names: {CLASS_NAMES}\n",
        encoding="utf-8",
    )
    return yaml_path


def train_5shot_yolo(mode, data_yaml):
    last_pt = M4_RUNS / f"5shot_{mode}" / "weights" / "last.pt"
    if last_pt.exists():
        return last_pt

    set_seed(SEED)
    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO("yolov8n.pt")
    model.train(
        data=str(data_yaml),
        epochs=25,
        imgsz=640,
        seed=SEED,
        workers=2,
        device=device,
        project=str(M4_RUNS),
        name=f"5shot_{mode}",
        exist_ok=True,
    )
    return last_pt


def calibrate_yoloworld_tau(eval_images):
    # Calibrate 95% base keep-rate threshold strictly on train_base (no peeking)
    cal_path = M4_OUT / "yoloworld_os_cal.json"
    if cal_path.exists():
        return json.loads(cal_path.read_text(encoding="utf-8"))["tau_yw"]

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO("yolov8s-worldv2.pt")
    model.set_classes(BASE_NAMES)

    train_img_dir = BASE_DIR / "train_base" / "images"
    train_lbl_dir = BASE_DIR / "train_base" / "labels"
    matched_scores = []

    for img_p in sorted(train_img_dir.iterdir()):
        lbl_p = train_lbl_dir / f"{img_p.stem}.txt"
        if not lbl_p.exists():
            continue

        img = cv2.imread(str(img_p))
        h, w = img.shape[:2]

        # YOLO normalized center -> pixel [x, y, w, h]
        gt_boxes = []
        for line in lbl_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            _, cx, cy, bw, bh = map(float, line.split())
            pw, ph = bw * w, bh * h
            gt_boxes.append([cx * w - pw / 2, cy * h - ph / 2, pw, ph])

        res = model.predict(str(img_p), conf=0.01, device=device, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0 or not gt_boxes:
            continue

        xyxy = res.boxes.xyxy.cpu().numpy()
        scores = res.boxes.conf.cpu().numpy()
        p_boxes = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in xyxy]
        tp, _, _ = eval_utils.greedy_match(p_boxes, scores, gt_boxes)
        for is_hit, sc in zip(tp, scores):
            if is_hit:
                matched_scores.append(float(sc))

    tau_yw = float(np.quantile(matched_scores, 0.05)) if matched_scores else 0.25
    M4_OUT.mkdir(parents=True, exist_ok=True)
    cal_path.write_text(json.dumps({"tau_yw": tau_yw, "n_matched": len(matched_scores)}, indent=2), encoding="utf-8")
    return tau_yw


def eval_yoloworld_os(eval_images, tau_yw):
    save_path = M4_OUT / "preds_yoloworld_os.json"
    if save_path.exists():
        return json.loads(save_path.read_text(encoding="utf-8"))

    raw_preds, _ = predict_yolo("yolov8s-worldv2.pt", eval_images, M4_OUT / "preds_yoloworld_os_raw.json", conf=0.01, class_names=BASE_NAMES)
    os_preds = []
    for p in raw_preds:
        pred = dict(p)
        # Relabel low-confidence base detections as "unknown"
        if pred["score"] < tau_yw:
            pred["category_id"] = "unknown"
        os_preds.append(pred)

    save_path.write_text(json.dumps(os_preds, indent=2), encoding="utf-8")
    return os_preds


def two_sided_error_attribution(eval_gt, proposals, hybrid_preds):
    # Recall side: every novel GT box -> True hit / Misnamed (M2/M3) / Localisation miss (M1)
    # Precision side: every predicted novel box -> True hit / Class swap / Background FP
    rec_counts = {"True hit": 0, "Misnamed/unrejected (M2/M3)": 0, "Localisation miss (M1)": 0}
    prec_counts = {"True hit": 0, "Class swap (Base<->Novel)": 0, "Background FP (coral/water)": 0}

    novel_ids = {4, 5, 6}
    for img_id in sorted({g["image_id"] for g in eval_gt}):
        all_gt = [g for g in eval_gt if g["image_id"] == img_id]
        novel_gt = [g for g in all_gt if g["category_id"] in novel_ids]
        props = sorted([p for p in proposals if p["image_id"] == img_id], key=lambda x: -x.get("score", 1.0))[:20]
        novel_preds = [p for p in hybrid_preds if p["image_id"] == img_id and p.get("category_id") in novel_ids and p.get("score", 1.0) >= 0.25]

        # Recall side
        if novel_gt:
            gb = [g["bbox"] for g in novel_gt]
            pb_prop = [p["bbox"] for p in props]
            ps_prop = [p.get("score", 1.0) for p in props]
            tp_prop, gi_prop, _ = eval_utils.greedy_match(pb_prop, ps_prop, gb)
            covered_gt = {int(gi_prop[i]) for i, hit in enumerate(tp_prop) if hit}

            for j, g in enumerate(novel_gt):
                if j not in covered_gt:
                    rec_counts["Localisation miss (M1)"] += 1
                    continue
                same_cls_preds = [p for p in novel_preds if p["category_id"] == g["category_id"]]
                if any(eval_utils.iou_one(p["bbox"], g["bbox"]) >= 0.5 for p in same_cls_preds):
                    rec_counts["True hit"] += 1
                else:
                    rec_counts["Misnamed/unrejected (M2/M3)"] += 1

        # Precision side
        if novel_preds:
            all_gb = [g["bbox"] for g in all_gt]
            pb = [p["bbox"] for p in novel_preds]
            ps = [p.get("score", 1.0) for p in novel_preds]
            tp_any, gi_any, _ = eval_utils.greedy_match(pb, ps, all_gb)

            for i, p in enumerate(novel_preds):
                if not tp_any[i]:
                    prec_counts["Background FP (coral/water)"] += 1
                elif all_gt[gi_any[i]]["category_id"] == p["category_id"]:
                    prec_counts["True hit"] += 1
                else:
                    prec_counts["Class swap (Base<->Novel)"] += 1

    # Plot 2-sided attribution bar chart
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, title, counts in [
        (axes[0], "Recall Side (Novel GT Objects)", rec_counts),
        (axes[1], "Precision Side (Predicted Novel Boxes)", prec_counts),
    ]:
        labels = list(counts.keys())
        vals = list(counts.values())
        ax.bar(range(len(labels)), vals, color=["seagreen", "darkorange", "crimson"])
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=8.5)
        ax.set_ylabel("Box count")
        ax.set_title(title)
        for idx, v in enumerate(vals):
            ax.text(idx, v + 0.5, str(v), ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    out_path = M4_OUT / "m4_error_attribution.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved error attribution: {out_path}")


def fmt_ap_ci(ap_res, key):
    val = ap_res[key]
    lo, hi = ap_res["ci_95"][key]
    return f"{val:.3f} [{lo:.3f}, {hi:.3f}]"


def save_qualitative_panels(eval_images, eval_gt, yw_preds, poisson_preds):
    # Pick one eval image containing a novel animal (starfish/stingray/puffin)
    chosen = None
    for rec in eval_images:
        img_id = rec["image_id"]
        if any(g["image_id"] == img_id and g["category_id"] >= 4 for g in eval_gt):
            chosen = rec
            break
    if chosen is None:
        return

    img_id = chosen["image_id"]
    img_rgb = cv2.cvtColor(cv2.imread(str(AQUARIUM_DIR / chosen["image_path"])), cv2.COLOR_BGR2RGB)
    panels = [
        ("Ground Truth", [g for g in eval_gt if g["image_id"] == img_id]),
        ("YOLO-World OV", [p for p in yw_preds if p["image_id"] == img_id and p["score"] >= 0.25]),
        ("5-Shot Poisson (last.pt)", [p for p in poisson_preds if p["image_id"] == img_id and p["score"] >= 0.25] if poisson_preds else []),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (title, boxes) in zip(axes, panels):
        ax.imshow(img_rgb)
        for b in boxes:
            x, y, w, h = b["bbox"]
            cid = b["category_id"]
            color = "lime" if cid < 4 else "red"
            ax.add_patch(patches.Rectangle((x, y), w, h, lw=2, edgecolor=color, facecolor="none"))
            ax.text(x, max(10, y - 4), CLASS_NAMES[cid], color="white", fontsize=8, bbox=dict(facecolor=color, alpha=0.8, pad=1, edgecolor="none"))
        ax.set_title(title)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(M4_OUT / "m4_qualitative.png", dpi=180)
    plt.close(fig)
    print(f"Saved qualitative panel: {M4_OUT / 'm4_qualitative.png'}")


def main():
    set_seed(SEED)
    M4_OUT.mkdir(parents=True, exist_ok=True)
    eval_images, eval_gt = load_eval_data()
    fps_map = json.loads((M4_OUT / "fps.json").read_text(encoding="utf-8")) if (M4_OUT / "fps.json").exists() else {}

    # 1. Closed YOLOv8n baseline (conf >= 0.25)
    closed_preds, closed_fps = predict_yolo(M1_RUNS / "trap_yolo" / "weights" / "last.pt", eval_images, M4_OUT / "preds_closed_yolo.json", conf=0.25)
    if closed_fps is not None:
        fps_map["Closed"] = closed_fps

    # 2. YOLO-World OV (7 names) & calibrated Open-Set (4 names)
    yw_ov_preds, yw_fps = predict_yolo("yolov8s-worldv2.pt", eval_images, M4_OUT / "preds_yoloworld_ov.json", conf=0.01, class_names=CLASS_NAMES)
    if yw_fps is not None:
        fps_map["OV E2E"] = yw_fps
    tau_yw = calibrate_yoloworld_tau(eval_images)
    yw_os_preds = eval_yoloworld_os(eval_images, tau_yw)

    # 3. 5-shot YOLOv8n (Hard / Feather / Poisson) — always evaluate last.pt
    five_shot_preds = {}
    for mode in MODES_5SHOT:
        data_yaml = make_5shot_dataset(mode)
        if data_yaml is None:
            print(f"5-shot {mode}: waiting for {SYN_DIR / f'syn_{mode}'}")
            five_shot_preds[mode] = None
            continue
        last_pt = train_5shot_yolo(mode, data_yaml)
        preds, fps = predict_yolo(last_pt, eval_images, M4_OUT / f"preds_5shot_{mode}.json", conf=0.01)
        five_shot_preds[mode] = preds
        if fps is not None:
            fps_map[f"5-Shot {mode}"] = fps

    (M4_OUT / "fps.json").write_text(json.dumps(fps_map, indent=2), encoding="utf-8")

    # 4. Two-sided error attribution (requires Partner A's Hybrid OV predictions)
    prop_path = M1_OUT / "proposals_trap_yolo_epoch25.json"
    hybrid_ov_path = M4_OUT / "preds_hybrid_ov.json"
    if prop_path.exists() and hybrid_ov_path.exists():
        two_sided_error_attribution(
            eval_gt,
            json.loads(prop_path.read_text(encoding="utf-8")),
            json.loads(hybrid_ov_path.read_text(encoding="utf-8")),
        )

    # 5. Build 6-row Master Table through unified eval_utils.py
    hybrid_os_path = M4_OUT / "preds_hybrid_os.json"
    oracle_ov_path = M4_OUT / "preds_oracle_ov.json"
    oracle_os_path = M4_OUT / "preds_oracle_os.json"

    table_specs = [
        ("Closed", "YOLOv8n (base, conf>=0.25)", closed_preds, closed_preds, fps_map.get("Closed"), True),
        (
            "Hybrid",
            "YOLOv8-prop + CLIP (+bg, MCM)",
            json.loads(hybrid_ov_path.read_text(encoding="utf-8")) if hybrid_ov_path.exists() else None,
            json.loads(hybrid_os_path.read_text(encoding="utf-8")) if hybrid_os_path.exists() else None,
            fps_map.get("Hybrid"),
            False,
        ),
        (
            "Oracle",
            "GT boxes + CLIP (+MCM)",
            json.loads(oracle_ov_path.read_text(encoding="utf-8")) if oracle_ov_path.exists() else None,
            json.loads(oracle_os_path.read_text(encoding="utf-8")) if oracle_os_path.exists() else None,
            None,
            False,
        ),
        ("OV E2E", "YOLO-World (7 names / cal. OS)", yw_ov_preds, yw_os_preds, fps_map.get("OV E2E"), False),
        ("5-Shot", "YOLOv8n + Hard Paste", five_shot_preds["hard"], five_shot_preds["hard"], fps_map.get("5-Shot hard"), False),
        ("5-Shot", "YOLOv8n + Alpha Feather", five_shot_preds["feather"], five_shot_preds["feather"], fps_map.get("5-Shot feather"), False),
        ("5-Shot", "YOLOv8n + Chap05 Poisson", five_shot_preds["poisson"], five_shot_preds["poisson"], fps_map.get("5-Shot poisson"), False),
    ]

    rows = []
    for family, system, ov_p, os_p, fps_val, is_closed in table_specs:
        if ov_p is None:
            rows.append([family, system, "N/A", "N/A", "N/A", "N/A", "N/A", "N/A"])
            continue

        ap = eval_utils.compute_ap50(eval_gt, ov_p, bootstrap=200, seed=SEED)
        os_m = eval_utils.compute_open_set(eval_gt, os_p, conf=0.25) if os_p is not None else {"U-Recall": None, "A-OSE": None}

        near_str = "-" if is_closed else fmt_ap_ci(ap, "Near-OOV")
        far_str = "-" if is_closed else fmt_ap_ci(ap, "Far-OOV")
        urec_str = "-" if (is_closed or family == "5-Shot" or os_m["U-Recall"] is None) else f"{os_m['U-Recall']:.3f}"
        aose_str = str(os_m["A-OSE"]) if os_m["A-OSE"] is not None else "N/A"
        fps_str = f"{fps_val:.1f}" if fps_val is not None else "-"

        rows.append([family, system, fmt_ap_ci(ap, "Base"), near_str, far_str, urec_str, aose_str, fps_str])

    csv_path = M4_OUT / "m4_master_table.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Family", "System", "Base_AP50_CI", "Near_AP50_CI", "Far_AP50_CI", "U_Rec", "A_OSE", "FPS"])
        w.writerows(rows)
    print(f"Saved Master Table: {csv_path}")

    # 6. Qualitative panels
    save_qualitative_panels(eval_images, eval_gt, yw_ov_preds, five_shot_preds["poisson"])


if __name__ == "__main__":
    main()
