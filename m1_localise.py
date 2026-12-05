

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DEV_IMAGE = (
    DATA / "aquarium_base" / "dev_base" / "images"
    / "IMG_2280_jpeg_jpg.rf.3d19ffd22045bc8bc871c888aedcfa31.jpg"
)
OUTPUT = DATA / "m1"


def read_image(path):
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    return image




def raw_map(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    kernal = np.ones((3,3),dtype=np.uint8)
    opened = cv2.morphologyEx(gray,cv2.MORPH_OPEN,kernal)
    smoothed = cv2.morphologyEx(opened,cv2.MORPH_CLOSE,kernal)
    return smoothed


def find_boxes(gray):
    detector = cv2.MSER_create()
    regions, boxes = detector.detectRegions(gray)
    return boxes


def rank_and_keep(boxes, gray):
    height, width = gray.shape
    image_area = height * width
    candidates = []
    scores = []
    for box in boxes:
        x, y, w, h = box
        area_ratio = w*h / image_area

        if area_ratio < 0.005 or area_ratio > 0.45:
            continue
        aspect_ratio = max(w,h) / min(w,h)
        if aspect_ratio > 6:
            continue
        inside = gray[y:y + h, x:x + w]
        left = max(0, x - 5)
        top = max(0, y - 5)
        right = min(width, x + w + 5)
        bottom = min(height, y + h + 5)
        expanded = gray[top:bottom, left:right]

        ring_pixels = expanded.size - inside.size
        if ring_pixels == 0:
            continue

        ring_mean = (expanded.sum() - inside.sum()) / ring_pixels
        score = float(abs(inside.mean() - ring_mean))

        candidates.append(box)
        scores.append(score)

    if not candidates:
        return []

   
    kept = cv2.dnn.NMSBoxes(
        candidates, scores, score_threshold=0.0, nms_threshold=0.5
    )
    ranked = sorted(kept, key=lambda index: scores[index], reverse=True)
    return [(candidates[index], scores[index]) for index in ranked[:20]]


def enhanced_map(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))

   
    bright = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    # Measure each pixel's color distance from the median Lab chroma.
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    a = lab[:, :, 1].astype(np.float32)
    b = lab[:, :, 2].astype(np.float32)
    chroma = np.hypot(a - np.median(a), b - np.median(b))

   
    bright = cv2.normalize(bright, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    dark = cv2.normalize(dark, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
    chroma = cv2.normalize(chroma, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)

    return np.maximum(np.maximum(bright, dark), chroma)


def propose(image, method):
    gray = raw_map(image) if method == "raw" else enhanced_map(image)
    boxes = find_boxes(gray)
    return rank_and_keep(boxes, gray)


def save_preview(method):
    image = read_image(DEV_IMAGE)
    if method == "gray":
        preview = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        preview = image.copy()
        for (x, y, w, h), score in propose(image, method):
            cv2.rectangle(preview, (int(x), int(y)), (int(x + w), int(y + h)),
                          (0, 255, 0), 2)
    path = OUTPUT / f"preview_{method}.jpg"
    cv2.imwrite(str(path), preview)
    print(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_proposals(name, rows):
    path = OUTPUT / f"{name}.json"
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(path)


def run_eval():

    images = read_json(DATA / "m0" / "eval_images.json")
    for method in ("raw", "enhanced"):
        rows = []
        for record in images:
            image = read_image(DATA / "aquarium" / record["image_path"])
            for box, score in propose(image, method):
                rows.append({
                    "image_id": record["image_id"],
                    "bbox": [float(value) for value in box],
                    "score": float(score),
                })
        save_proposals(f"mser_{method}", rows)


def iou(box_a, box_b):
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    w = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    h = max(0, min(ay + ah, by + bh) - max(ay, by))
    overlap = w * h
    union = aw * ah + bw * bh - overlap
    return overlap / union if union > 0 else 0.0


def compare_scene():
    images = read_json(DATA / "m0" / "eval_images.json")
    gt = read_json(DATA / "m0" / "eval_gt.json")
    trap = read_json(OUTPUT / "yolo_trap_25.json")
    raw = read_json(OUTPUT / "mser_raw.json")
    enhanced = read_json(OUTPUT / "mser_enhanced.json")

    def covers(target, proposals):
        return any(
            row["image_id"] == target["image_id"]
            and iou(target["bbox"], row["bbox"]) >= 0.5
            for row in proposals
        )

    # Find a novel object that YOLO misses and MSER matches.
    novel_ids = {4, 5, 6}
    for target in gt:
        if target["category_id"] not in novel_ids:
            continue

        mser_found = covers(target, raw) or covers(target, enhanced)
        if mser_found and not covers(target, trap):
            break
    else:
        print("No novel object was missed by YOLO and matched by MSER.")
        return

    image_id = target["image_id"]
    record = next(row for row in images if row["image_id"] == image_id)
    image = read_image(DATA / "aquarium" / record["image_path"])

    def draw_box(panel, box, color):
        x, y, w, h = box
        cv2.rectangle(
            panel,
            (int(x), int(y)),
            (int(x + w), int(y + h)),
            color,
            3,
        )

    panels = []
    for title, proposals in [
        ("Trap YOLO", trap),
        ("Raw MSER", raw),
        ("Enhanced MSER", enhanced),
    ]:
        panel = image.copy()

        # Draw predicted boxes in green.
        for row in proposals:
            if row["image_id"] == image_id:
                draw_box(panel, row["bbox"], (0, 255, 0))

        # Draw the selected object's ground-truth box in red.
        draw_box(panel, target["bbox"], (0, 0, 255))
        cv2.rectangle(panel, (0, 0), (360, 45), (0, 0, 0), -1)
        cv2.putText(
            panel,
            title,
            (10, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2,
        )
        panels.append(panel)

    path = OUTPUT / f"scene_{image_id}.jpg"
    cv2.imwrite(str(path), np.hstack(panels))
    print(f"Comparison image saved to {path}")




def train_yolo():
    from ultralytics import YOLO

    base = DATA / "aquarium_base"

    clean_names = {
        Path(path).name
        for path in read_json(DATA / "aquarium" / "clean_base_imgs.json")
    }
    clean_images = [
        path.as_posix()
        for path in sorted((base / "train_base" / "images").iterdir())
        if path.name in clean_names
    ]

    clean_list = OUTPUT / "clean_train.txt"
    clean_list.write_text("\n".join(clean_images), encoding="utf-8")

    # Keep the training setup the same and change the image source.
    for name, train_source in [
        ("trap", "train_base/images"),
        ("clean", clean_list.as_posix()),
    ]:
        config = OUTPUT / f"{name}_train.yaml"
        config.write_text(
            f"path: {json.dumps(base.as_posix())}\n"
            f"train: {json.dumps(train_source)}\n"
            "val: dev_base/images\n"
            "names: [fish, jellyfish, penguin, shark]\n",
            encoding="utf-8",
        )

        model = YOLO("yolov8n.pt")
        model.train(
            data=str(config),
            epochs=25,
            seed=42,
            device=0,
            project=str(OUTPUT / "yolo_runs"),
            name=name,
        )


def export_yolo_proposals():
    from ultralytics import YOLO

    images = read_json(DATA / "m0" / "eval_images.json")
    runs = OUTPUT / "yolo_runs"
    trap = runs / "trap" / "weights"
    clean = runs / "clean" / "weights"

    checkpoints = {
        "yolo_trap_0": "yolov8n.pt",
        "yolo_trap_5": trap / "after_5_epochs.pt",
        "yolo_trap_10": trap / "after_10_epochs.pt",
        "yolo_trap_15": trap / "after_15_epochs.pt",
        "yolo_trap_25": trap / "last.pt",
        "yolo_clean_25": clean / "last.pt",
    }

    for name, weights in checkpoints.items():
        model = YOLO(str(weights))
        rows = []

        for record in images:
            image_path = DATA / "aquarium" / record["image_path"]
            result = model.predict(
                source=str(image_path),
                imgsz=640,
                conf=0.01,
                agnostic_nms=True,
                iou=0.5,
                max_det=20,
                device=0,
                verbose=False,
            )[0]

            boxes = result.boxes.xyxy.cpu().tolist()
            scores = result.boxes.conf.cpu().tolist()

            for (x1, y1, x2, y2), score in zip(boxes, scores):
                rows.append({
                    "image_id": record["image_id"],
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": score,
                })

        save_proposals(name, rows)

def recall_at_20(gt, proposals):
    from collections import defaultdict

    groups = ("Base", "Base", "Base", "Base", "Near", "Near", "Far")
    totals = dict.fromkeys(groups, 0)
    hits = dict.fromkeys(groups, 0)
    matched_ious = []
    gt_by_image = defaultdict(list)
    boxes_by_image = defaultdict(list)

    for target in gt:
        gt_by_image[target["image_id"]].append(target)
        totals[groups[target["category_id"]]] += 1
    for box in proposals:
        boxes_by_image[box["image_id"]].append(box)

    for image_id, targets in gt_by_image.items():
        boxes = sorted(boxes_by_image[image_id], key=lambda box: box["score"], reverse=True)
        remaining = targets.copy()
        for box in boxes[:20]:
            if not remaining:
                break
            overlaps = [iou(box["bbox"], target["bbox"]) for target in remaining]
            index = int(np.argmax(overlaps))
            if overlaps[index] >= 0.5:
                # Count each ground-truth box at most once.
                target = remaining.pop(index)
                hits[groups[target["category_id"]]] += 1
                matched_ious.append(overlaps[index])

    result = {group: hits[group] / total if total else float("nan")
              for group, total in totals.items()}
    result["Mean IoU"] = float(np.mean(matched_ious)) if matched_ious else float("nan")
    return result


def compare_results():
    epochs = [0, 5, 10, 15, 25]
    trap_names = [f"yolo_trap_{epoch}" for epoch in epochs]
    names = [*trap_names, "yolo_clean_25", "mser_raw", "mser_enhanced"]
    missing = [f"{name}.json" for name in names if not (OUTPUT / f"{name}.json").is_file()]
    if missing:
        print("Missing proposal files:", ", ".join(missing))
        return

    import matplotlib.pyplot as plt

    gt = read_json(DATA / "m0" / "eval_gt.json")

    def evaluate(name):
        boxes = read_json(OUTPUT / f"{name}.json")
        return recall_at_20(gt, boxes)

    trap = [evaluate(name) for name in trap_names]
    clean = evaluate("yolo_clean_25")

    print("Raw MSER:", evaluate("mser_raw"))
    print("Enhanced MSER:", evaluate("mser_enhanced"))
    print("Clean YOLO:", clean)
    print("Trap YOLO:", trap[-1])

    for group in ("Base", "Near", "Far"):
        plt.plot(epochs, [result[group] for result in trap], "o-", label=f"Trap {group}")
        plt.scatter(25, clean[group], marker="x", label=f"Clean {group}")

    plt.xlabel("Epoch")
    plt.ylabel("Recall@20")
    plt.legend()
    plt.savefig(OUTPUT / "yolo_recall_at_20.png")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="M1 aquarium proposals")
    parser.add_argument(
        "step", nargs="?", default="gray",
        choices=("gray", "raw", "enhanced", "eval", "scene",
                 "train-yolo", "eval-yolo", "compare"),
    )
    step = parser.parse_args().step
    OUTPUT.mkdir(parents=True, exist_ok=True)

    if step in ("gray", "raw", "enhanced"):
        save_preview(step)
    elif step == "eval":
        run_eval()
    elif step == "scene":
        compare_scene()
    elif step == "train-yolo":
        train_yolo()
    elif step == "eval-yolo":
        export_yolo_proposals()
    elif step == "compare":
        compare_results()


if __name__ == "__main__":
    main()

