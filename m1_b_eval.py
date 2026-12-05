import csv
import json
import cv2
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO

import eval_utils
from config import AQUARIUM_DIR, BASE_DIR, CLASS_NAMES, M0_DIR, M1_OUT, M1_RUNS

EPOCHS = [0, 5, 10, 15, 25]


def get_weight_path(model_name, epoch):
    # Ultralytics saves epoch0.pt after pass 1, so Epoch 0 must use pretrained yolov8n.pt
    if epoch == 0:
        return "yolov8n.pt"
    wdir = M1_RUNS / model_name / "weights"
    return wdir / ("last.pt" if epoch == 25 else f"epoch{epoch}.pt")


def get_proposals(weight_path, eval_images, save_path):
    if save_path.exists():
        return json.loads(save_path.read_text(encoding="utf-8"))

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(weight_path))
    proposals = []

    for rec in eval_images:
        img_path = AQUARIUM_DIR / rec["image_path"]
        # Low conf + class-agnostic NMS to measure pure objectness proposals
        res = model.predict(
            str(img_path), conf=0.01, agnostic_nms=True, max_det=20, device=device, verbose=False
        )[0]
        if res.boxes is None or len(res.boxes) == 0:
            continue

        xyxy = res.boxes.xyxy.cpu().numpy()
        scores = res.boxes.conf.cpu().numpy()
        for i in np.argsort(-scores)[:20]:
            x1, y1, x2, y2 = xyxy[i]
            proposals.append({
                "image_id": int(rec["image_id"]),
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "score": float(scores[i]),
            })

    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(proposals, indent=2), encoding="utf-8")
    return proposals


def plot_curve(results):
    trap = results["trap_yolo"]
    clean = results["clean_yolo"]

    plt.figure(figsize=(8, 5))
    plt.plot(EPOCHS, [trap[e]["Base"]["recall"] for e in EPOCHS], "o-", label="Base (Trap YOLO)")
    plt.plot(EPOCHS, [trap[e]["Near-OOV"]["recall"] for e in EPOCHS], "s-", label="Near-OOV on train_base (Trap)")
    plt.plot(EPOCHS, [clean[e]["Near-OOV"]["recall"] for e in EPOCHS], "s--", color="gray", label="Near-OOV on clean_base (Control)")
    plt.plot(EPOCHS, [trap[e]["Far-OOV"]["recall"] for e in EPOCHS], "^-", color="black", label="Far-OOV on train_base (Trap)")
    plt.plot(EPOCHS, [clean[e]["Far-OOV"]["recall"] for e in EPOCHS], "^:", color="dimgray", label="Far-OOV on clean_base (Control)")

    # Highlight the causal suppression gap on Near-OOV at Epoch 25
    y_clean = clean[25]["Near-OOV"]["recall"]
    y_trap = trap[25]["Near-OOV"]["recall"]
    plt.annotate("", xy=(25, y_trap), xytext=(25, y_clean), arrowprops=dict(arrowstyle="<->", color="crimson", lw=1.5))
    plt.annotate(
        f"Gap {y_clean - y_trap:+.3f}",
        xy=(25, (y_clean + y_trap) / 2),
        xytext=(-8, 0),
        textcoords="offset points",
        ha="right",
        color="crimson",
    )

    plt.title("M1 Causal Suppression: Epoch 0 -> 25 vs. Clean-Base Control")
    plt.xlabel("Fine-tuning epoch")
    plt.ylabel("Class-agnostic Recall@20")
    plt.xticks(EPOCHS)
    plt.ylim(0, 1.05)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig(M1_OUT / "m1_suppression_curve.png", dpi=200)
    plt.close()


def save_qualitative(eval_images, eval_gt, clean_preds, trap_preds):
    # Pick an eval image with a novel animal caught by Clean YOLO but missed by Trap YOLO
    chosen = None
    for rec in eval_images:
        img_id = rec["image_id"]
        novel_gt = [g for g in eval_gt if g["image_id"] == img_id and g["category_id"] >= 4]
        if not novel_gt:
            continue
        if chosen is None:
            chosen = rec

        c_boxes = [p["bbox"] for p in clean_preds if p["image_id"] == img_id][:20]
        t_boxes = [p["bbox"] for p in trap_preds if p["image_id"] == img_id][:20]
        if any(
            any(eval_utils.iou_one(pb, g["bbox"]) >= 0.5 for pb in c_boxes)
            and not any(eval_utils.iou_one(pb, g["bbox"]) >= 0.5 for pb in t_boxes)
            for g in novel_gt
        ):
            chosen = rec
            break

    if chosen is None:
        return

    img_id = chosen["image_id"]
    img_bgr = cv2.imread(str(AQUARIUM_DIR / chosen["image_path"]))
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)  # Convert BGR (OpenCV) to RGB (matplotlib)

    panels = [
        ("Ground Truth (Green=Base, Red=Novel)", [g for g in eval_gt if g["image_id"] == img_id], True),
        ("Clean YOLO Ep25 (top-20)", [p for p in clean_preds if p["image_id"] == img_id][:20], False),
        ("Trap YOLO Ep25 (top-20)", [p for p in trap_preds if p["image_id"] == img_id][:20], False),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (title, boxes, is_gt), box_color in zip(axes, panels, ["lime", "cyan", "orange"]):
        ax.imshow(img_rgb)
        for b in boxes:
            x, y, w, h = b["bbox"]
            color = ("lime" if b["category_id"] < 4 else "red") if is_gt else box_color
            ax.add_patch(patches.Rectangle((x, y), w, h, lw=2, edgecolor=color, facecolor="none"))
            if is_gt:
                ax.text(x, max(10, y - 4), CLASS_NAMES[b["category_id"]], color="white", fontsize=8,
                        bbox=dict(facecolor=color, alpha=0.8, pad=1, edgecolor="none"))
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(M1_OUT / "m1_b_qualitative.png", dpi=180)
    plt.close(fig)


def main():
    eval_images = json.loads((M0_DIR / "eval_images.json").read_text(encoding="utf-8"))
    eval_gt = json.loads((M0_DIR / "eval_gt.json").read_text(encoding="utf-8"))

    # 1. Evaluate Epoch 0, 5, 10, 15, 25 for both Trap and Clean models
    results = {}
    for model_name in ["trap_yolo", "clean_yolo"]:
        results[model_name] = {}
        for ep in EPOCHS:
            json_name = "proposals_coco_epoch0.json" if ep == 0 else f"proposals_{model_name}_epoch{ep}.json"
            preds = get_proposals(get_weight_path(model_name, ep), eval_images, M1_OUT / json_name)
            m = eval_utils.compute_recall_at_k(eval_gt, preds, k=20)
            results[model_name][ep] = m
            print(f"{model_name:10s} ep={ep:2d} | Base={m['Base']['recall']:.3f} | Near={m['Near-OOV']['recall']:.3f} | Far={m['Far-OOV']['recall']:.3f}")

    # 2. Causal sanity check at Epoch 25
    n_trap = len(list((BASE_DIR / "train_base" / "images").iterdir()))
    n_clean = len(json.loads((AQUARIUM_DIR / "clean_base_imgs.json").read_text(encoding="utf-8")))
    print(f"\nSanity check: train_base={n_trap} imgs, clean_base={n_clean} imgs")
    for tier in ["Base", "Near-OOV", "Far-OOV"]:
        c = results["clean_yolo"][25][tier]["recall"]
        t = results["trap_yolo"][25][tier]["recall"]
        print(f"  {tier:8s}: Clean={c:.4f} | Trap={t:.4f} | Gap={c - t:+.4f}")

    # 3. 4-proposer comparison table (includes Partner A's MSER JSONs if available)
    proposers = [
        ("Raw MSER (A)", M1_OUT / "proposals_raw_mser.json"),
        ("Enhanced MSER (A)", M1_OUT / "proposals_enhanced_mser.json"),
        ("Clean YOLO (Ep25)", M1_OUT / "proposals_clean_yolo_epoch25.json"),
        ("Trap YOLO (Ep25)", M1_OUT / "proposals_trap_yolo_epoch25.json"),
    ]
    rows = []
    for name, path in proposers:
        if path.exists():
            m = eval_utils.compute_recall_at_k(eval_gt, json.loads(path.read_text(encoding="utf-8")), k=20)
            rows.append([
                name,
                f"{m['Base']['recall']:.4f}", f"{m['Base']['mean_iou']:.4f}",
                f"{m['Near-OOV']['recall']:.4f}", f"{m['Near-OOV']['mean_iou']:.4f}",
                f"{m['Far-OOV']['recall']:.4f}", f"{m['Far-OOV']['mean_iou']:.4f}",
            ])
        else:
            rows.append([name, "N/A", "N/A", "N/A", "N/A", "N/A", "N/A"])

    with (M1_OUT / "m1_proposer_table.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Proposer", "Base_R@20", "Base_mIoU", "Near_R@20", "Near_mIoU", "Far_R@20", "Far_mIoU"])
        w.writerows(rows)

    # 4. Save curve & qualitative visual
    plot_curve(results)
    clean_ep25 = json.loads((M1_OUT / "proposals_clean_yolo_epoch25.json").read_text(encoding="utf-8"))
    trap_ep25 = json.loads((M1_OUT / "proposals_trap_yolo_epoch25.json").read_text(encoding="utf-8"))
    save_qualitative(eval_images, eval_gt, clean_ep25, trap_ep25)
    print(f"Saved table and plots in {M1_OUT}")


if __name__ == "__main__":
    main()
