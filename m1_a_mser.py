import argparse
import json

import cv2
import numpy as np

import eval_utils
from config import AQUARIUM_DIR, BASE_DIR, M0_DIR, M1_OUT

DEV_IMAGE = (
    BASE_DIR / "dev_base" / "images"
    / "IMG_2280_jpeg_jpg.rf.3d19ffd22045bc8bc871c888aedcfa31.jpg"
)

PROPOSAL_PATHS = {
    "raw": M1_OUT / "proposals_raw_mser.json",
    "enhanced": M1_OUT / "proposals_enhanced_mser.json",
}


def read_image(path):
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    return image


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def raw_map(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    kernel = np.ones((3, 3), dtype=np.uint8)
    opened = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)


def find_boxes(gray):
    detector = cv2.MSER_create()
    _, boxes = detector.detectRegions(gray)
    return boxes


def rank_and_keep(boxes, gray):
    height, width = gray.shape
    image_area = height * width
    candidates = []
    scores = []

    for box in boxes:
        x, y, w, h = box
        area_ratio = (w * h) / image_area
        if area_ratio < 0.005 or area_ratio > 0.45:
            continue
        if min(w, h) == 0 or max(w, h) / min(w, h) > 6:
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
    if len(kept) == 0:
        return []

    kept_indices = np.asarray(kept).reshape(-1).tolist()
    ranked = sorted(kept_indices, key=lambda index: scores[index], reverse=True)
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
        for (x, y, w, h), _ in propose(image, method):
            cv2.rectangle(
                preview,
                (int(x), int(y)),
                (int(x + w), int(y + h)),
                (0, 255, 0),
                2,
            )
    path = M1_OUT / f"preview_{method}.jpg"
    cv2.imwrite(str(path), preview)
    print(path)


def run_eval():
    images = read_json(M0_DIR / "eval_images.json")
    for method, out_path in PROPOSAL_PATHS.items():
        rows = []
        for record in images:
            image = read_image(AQUARIUM_DIR / record["image_path"])
            for box, score in propose(image, method):
                rows.append({
                    "image_id": record["image_id"],
                    "bbox": [float(value) for value in box],
                    "score": float(score),
                })
        out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(out_path)


def compare_scene():
    trap_path = M1_OUT / "proposals_trap_yolo_epoch25.json"
    raw_path = PROPOSAL_PATHS["raw"]
    enhanced_path = PROPOSAL_PATHS["enhanced"]
    missing = [p.name for p in (trap_path, raw_path, enhanced_path) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing proposal files in {M1_OUT}: {', '.join(missing)}. "
            "Run `python m1_a_mser.py eval` and `python m1_b_eval.py` first."
        )

    images = read_json(M0_DIR / "eval_images.json")
    gt = read_json(M0_DIR / "eval_gt.json")
    trap = read_json(trap_path)
    raw = read_json(raw_path)
    enhanced = read_json(enhanced_path)

    def covers(target, proposals):
        return any(
            row["image_id"] == target["image_id"]
            and eval_utils.iou_one(target["bbox"], row["bbox"]) >= 0.5
            for row in proposals
        )

    # Find a novel object that Trap YOLO misses and MSER matches.
    novel_ids = {4, 5, 6}
    chosen_target = None
    for target in gt:
        if target["category_id"] not in novel_ids:
            continue
        mser_found = covers(target, raw) or covers(target, enhanced)
        if mser_found and not covers(target, trap):
            chosen_target = target
            break

    if chosen_target is None:
        print("No novel object was missed by Trap YOLO and matched by MSER.")
        return

    image_id = chosen_target["image_id"]
    record = next(row for row in images if row["image_id"] == image_id)
    image = read_image(AQUARIUM_DIR / record["image_path"])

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
        ("Trap YOLO (Ep25)", trap),
        ("Raw MSER (A)", raw),
        ("Enhanced MSER (A)", enhanced),
    ]:
        panel = image.copy()
        for row in proposals:
            if row["image_id"] == image_id:
                draw_box(panel, row["bbox"], (0, 255, 0))

        draw_box(panel, chosen_target["bbox"], (0, 0, 255))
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

    path = M1_OUT / f"scene_{image_id}.jpg"
    cv2.imwrite(str(path), np.hstack(panels))
    print(f"Comparison image saved to {path}")


def main():
    parser = argparse.ArgumentParser(description="M1-A classical MSER proposals")
    parser.add_argument(
        "step",
        nargs="?",
        default="eval",
        choices=("gray", "raw", "enhanced", "eval", "scene"),
    )
    step = parser.parse_args().step
    M1_OUT.mkdir(parents=True, exist_ok=True)

    if step in ("gray", "raw", "enhanced"):
        save_preview(step)
    elif step == "eval":
        run_eval()
    elif step == "scene":
        compare_scene()


if __name__ == "__main__":
    main()
