import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import cv2
import matplotlib.pyplot as plt
import numpy as np

from config import AQUARIUM_DIR, CLASS_NAMES, M0_DIR, M1_RUNS, RAW_TO_BASE, ROOT, SEED

OUT = ROOT / "outputs/m4"
SYN = ROOT / "data/m4"
BG = "underwater background, water, rocks, coral"
MAX_PLAN_TRIES = 20


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cutout_mask(image, bbox, seed_center=False):
    x, y, w, h = map(round, bbox)
    rect = (x + 5, y + 5, w - 10, h - 10)
    labels = np.zeros(image.shape[:2], dtype=np.uint8)
    bg, fg = np.zeros((1, 65)), np.zeros((1, 65))
    if seed_center:
        left, top, width, height = rect
        labels[top:top + height, left:left + width] = cv2.GC_PR_FGD
        center = (left + width // 2, top + height // 2)
        axes = (max(2, width // 8), max(2, height // 8))
        cv2.ellipse(labels, center, axes, 0, 0, 360, cv2.GC_FGD, -1)
        cv2.grabCut(image, labels, None, bg, fg, 5, cv2.GC_INIT_WITH_MASK)
    else:
        cv2.grabCut(image, labels, rect, bg, fg, 5, cv2.GC_INIT_WITH_RECT)
    foreground = (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)
    mask = foreground.astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, regions, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n == 1:
        return mask
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    mask = (regions == largest).astype(np.uint8) * 255
    padded = np.pad(mask, 1)
    cv2.floodFill(padded, None, (0, 0), 128)
    mask[padded[1:-1, 1:-1] == 0] = 255
    return mask


def make_masks():
    rows = sorted(read_json(M0_DIR / "cutout_pool/manifest.json"),
                  key=lambda row: (row["category_id"], row["crop_path"]))
    if len(rows) != 15:
        raise ValueError(f"Expected 15 cutouts, found {len(rows)}")

    fig, axes = plt.subplots(3, 5, figsize=(12, 7))
    for ax, row in zip(axes.flat, rows):
        path = Path(row["crop_path"])
        image = cv2.imread(str(M0_DIR / path))
        if image is None:
            raise ValueError(f"Could not read image: {M0_DIR / path}")

        mask = cutout_mask(image, row["bbox_in_crop"])
        if not mask.any():
            print(f"Retrying with a foreground seed: {path}")
            mask = cutout_mask(image, row["bbox_in_crop"], seed_center=True)

        dest = OUT / "masks" / path.relative_to("cutout_pool")
        dest.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dest), mask)

        ax.imshow(mask, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{path.parent.name} {path.stem}")
        ax.axis("off")

    fig.savefig(OUT / "mask_contact_sheet.png", bbox_inches="tight")
    plt.close(fig)


def paste_plan(background, rows, rng, base_boxes=()):
    H, W = background.shape[:2]
    limit = int(0.45 * min(H, W))
    plan = []
    for row in rng.sample(rows, rng.randint(1, 2)):
        path = Path(row["crop_path"])
        patch = cv2.imread(str(M0_DIR / path))
        mask = cv2.imread(str(OUT / "masks" / path.relative_to("cutout_pool")), 0)
        if mask is None or not mask.any():
            raise ValueError(f"Inspect the missing/empty mask for {path}")
        if rng.random() < 0.5:
            patch, mask = cv2.flip(patch, 1), cv2.flip(mask, 1)
        h, w = mask.shape
        diagonal = np.hypot(h, w)

        # Shrink a big cutout first, so that even the largest random scale (1.3) fits the limit.
        # The random scale then still changes the size of every cutout.
        fit_scale = min(1.0, (limit - 12) / (1.3 * diagonal))
        random_scale = rng.uniform(0.7, 1.3)
        scale = fit_scale * random_scale
        size = int(np.ceil(diagonal * scale)) + 12
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-25, 25), scale)
        matrix[:, 2] += ((size - w) / 2, (size - h) / 2)
        patch = cv2.warpAffine(patch, matrix, (size, size), borderMode=cv2.BORDER_REFLECT_101)
        mask = cv2.warpAffine(mask, matrix, (size, size), flags=cv2.INTER_NEAREST)
        bx, by, bw, bh = cv2.boundingRect(mask)
        if bw == 0 or bh == 0:
            raise ValueError(f"Empty warped mask for {path}")

        # The new cutout must not cover a base animal or an earlier cutout.
        used_boxes = list(base_boxes)
        for pasted_item in plan:
            pasted_box = pasted_item[-1]
            used_boxes.append(pasted_box)

        position = find_free_position(W, H, size, (bx, by, bw, bh), used_boxes, rng)
        if position is None:
            return None  # No room for this cutout: compose() will draw a new plan.

        x, y = position
        new_box = (x + bx, y + by, bw, bh)
        plan.append((patch, mask, x, y, row["category_id"], new_box))
    return plan


def find_free_position(W, H, size, mask_box, used_boxes, rng):
    """Try 100 random positions. Return (x, y), or None if every one overlaps."""
    bx, by, bw, bh = mask_box
    for attempt in range(100):
        # Keep the patch at least 8 pixels away from every image border.
        x = rng.randint(8, W - size - 8)
        y = rng.randint(8, H - size - 8)
        new_box = (x + bx, y + by, bw, bh)

        is_free = True
        for used_box in used_boxes:
            if boxes_overlap(new_box, used_box):
                is_free = False
                break

        if is_free:
            return x, y
    return None


def make_plan(background, rows, rng, base_boxes):
    """Draw random plans until one fits (new cutouts, sizes and positions each time)."""
    for attempt in range(MAX_PLAN_TRIES):
        plan = paste_plan(background, rows, rng, base_boxes)
        if plan is not None:
            return plan
    return None


def boxes_overlap(a, b):
    x, y, w, h = a
    X, Y, W, H = b
    return x < X + W and X < x + w and y < Y + H and Y < y + h


def render(background, plan, mode):
    if mode not in ("hard", "feather", "poisson"):
        raise ValueError(f"Unknown blend mode: {mode}")
    image = background.copy()
    for patch, mask, x, y, _, _ in plan:
        h, w = mask.shape
        roi = image[y:y + h, x:x + w]
        if mode == "hard":
            roi[mask > 0] = patch[mask > 0]
        elif mode == "feather":
            alpha = cv2.GaussianBlur(mask, (7, 7), 0)[..., None] / 255
            roi[:] = np.rint(alpha * patch + (1 - alpha) * roi)
        else:
            mask = cv2.dilate(mask, np.ones((11, 11), np.uint8))
            bx, by, bw, bh = cv2.boundingRect(mask)
            center = (x + bx + bw // 2, y + by + bh // 2)
            image = cv2.seamlessClone(patch, image, mask, center, cv2.NORMAL_CLONE)
    return image


def compose(count=150):
    rows = read_json(M0_DIR / "cutout_pool/manifest.json")
    clean = read_json(AQUARIUM_DIR / "clean_base_imgs.json")
    rng = random.Random(SEED)
    for i, name in enumerate(rng.sample(sorted(clean), count)):
        path = AQUARIUM_DIR / name
        background = cv2.imread(str(path))
        H, W = background.shape[:2]
        raw = path.parent.parent / "labels" / f"{path.stem}.txt"
        raw_rows = [line.split() for line in raw.read_text().splitlines() if line.strip()]
        base_boxes = []
        for _, cx, cy, w, h in raw_rows:
            cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
            base_boxes.append((cx - w / 2, cy - h / 2, w, h))
        plan = make_plan(background, rows, rng, base_boxes)
        if plan is None:
            raise ValueError(f"No free space for a cutout in {name}")
        labels = [f"{RAW_TO_BASE[int(c)]} {' '.join(coords)}" for c, *coords in raw_rows]
        for _, _, _, _, cls, (x, y, w, h) in plan:
            labels.append(f"{cls} {(x+w/2)/W} {(y+h/2)/H} {w/W} {h/H}")
        for mode in ("hard", "feather", "poisson"):
            folder = SYN / f"syn_{mode}"
            (folder / "images").mkdir(parents=True, exist_ok=True)
            (folder / "labels").mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(folder / "images" / f"{i:03}.png"), render(background, plan, mode)):
                raise OSError(f"Could not save synthetic image {i}")
            (folder / "labels" / f"{i:03}.txt").write_text("\n".join(labels) + "\n")


def poisson_demo():
    src, dst = np.r_[np.zeros(35), np.ones(30), np.zeros(35)], np.linspace(0, .2, 100)
    fig, ax = plt.subplots()
    for lo, hi in [(36, 63), (30, 69)]:
        n = hi - lo - 1
        A = -2 * np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1)
        rhs = np.diff(src[lo:hi + 1], n=2)
        rhs[0] -= dst[lo]
        rhs[-1] -= dst[hi]
        curve = dst.copy()
        curve[lo + 1:hi] = np.linalg.solve(A, rhs)
        ax.plot(curve, label=f"{lo}..{hi}")
    ax.plot(src, "--", label="Source")
    ax.plot(dst, "--", label="Target")
    ax.legend()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "poisson_demo.png")
    plt.close(fig)


def clip_decisions(boxes, cosine, mode, temperature, tau):
    from m3_a_reject import mcm_scores

    logits = cosine / temperature
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = exp / exp.sum(axis=1, keepdims=True)
    mcm = mcm_scores(cosine[:, :4], temperature) if mode == "os" else None
    predictions = []
    for i, box in enumerate(boxes):
        cls = int(probs[i].argmax())
        if cls == probs.shape[1] - 1:
            continue
        score = box["score"]
        if mode == "ov":
            score *= probs[i, cls]
        else:
            cls = cls if mcm[i] >= tau else "unknown"
        predictions.append({**box, "category_id": cls, "score": float(score)})
    return predictions


def calibrate_ov(model, tokenizer, device, prompts):
    import torch
    from torch.nn.functional import normalize

    cache_path = OUT / "ov_temperature.json"
    if cache_path.is_file():
        saved = read_json(cache_path)
        if saved["prompts"] == prompts:
            return saved["temperature"]
    manifest = read_json(M0_DIR / "crops_manifest.json")
    labels = {row["crop_id"]: row["category_id"] for row in manifest}
    with np.load(ROOT / "outputs/m2/clip_cache.npz") as cache:
        features = cache["train_embeddings"]
        targets = np.array([labels[key] for key in cache["train_crop_ids"]])
    with torch.inference_mode():
        text = normalize(model.encode_text(tokenizer(prompts).to(device)), dim=-1)
    cosine = features @ text.float().cpu().numpy().T
    temperatures = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    losses = []
    for temperature in temperatures:
        logits = cosine / temperature
        logits -= logits.max(axis=1, keepdims=True)
        losses.append(np.mean(np.log(np.exp(logits).sum(axis=1)) - logits[np.arange(len(targets)), targets]))
    best = temperatures[int(np.argmin(losses))]
    OUT.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"prompts": prompts, "temperature": best}, indent=2), encoding="utf-8")
    return best


def detect(system, mode, weights=None, limit=None, ov_temperature=None):
    import torch
    from PIL import Image
    from torch.nn.functional import normalize

    from eval_utils import greedy_match
    from m2_a_clip import load_clip
    from m3_a_reject import mcm_scores

    if system not in ("hybrid", "oracle") or mode not in ("ov", "os"):
        raise ValueError("Use hybrid or oracle, with mode ov or os.")
    images = read_json(M0_DIR / "eval_images.json")
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive.")
        images = images[:limit]
    calibration = read_json(ROOT / "outputs/m3/m3_calibration.json")
    names = CLASS_NAMES if mode == "ov" else calibration["base_class_names"]
    prompts = [calibration["prompt_template"].replace("{class}", c) for c in names] + [BG]
    temperature = calibration["temperature"]
    if mode == "ov" and ov_temperature is not None:
        temperature = ov_temperature
    if temperature <= 0:
        raise ValueError("Temperature must be positive.")
    tau = calibration["tau_mcm"]
    gt = defaultdict(list)
    for row in read_json(M0_DIR / "eval_gt.json"):
        gt[row["image_id"]].append(row)

    model, preprocess, tokenizer, device = load_clip()
    if mode == "ov" and ov_temperature is None:
        temperature = calibrate_ov(model, tokenizer, device, prompts)
    if system == "hybrid":
        from ultralytics import YOLO

        if weights is None:
            weights = M1_RUNS / "clean_yolo/weights/last.pt"
            if not weights.is_file():
                weights = ROOT / "m1/yolo_runs/clean/weights/last.pt"
        yolo = YOLO(str(weights))

    with torch.inference_mode():
        text = normalize(model.encode_text(tokenizer(prompts).to(device)), dim=-1)

    @torch.inference_mode()
    def infer(record):
        image_id = record["image_id"]
        image = cv2.imread(str(AQUARIUM_DIR / record["image_path"]))
        if image is None:
            raise ValueError(f"Could not read {record['image_path']}")
        if system == "hybrid":
            result = yolo.predict(image, conf=0.01, max_det=20, agnostic_nms=True,
                                  device=device, verbose=False)[0].boxes
            boxes = [
                {"image_id": image_id, "bbox": [x1, y1, x2 - x1, y2 - y1], "score": score}
                for (x1, y1, x2, y2), score in zip(result.xyxy.tolist(), result.conf.tolist())
            ]
        else:
            boxes = [{"image_id": image_id, "bbox": row["bbox"], "score": 1.0}
                     for row in gt[image_id]]

        crops, valid = [], []
        height, width = image.shape[:2]
        for box in boxes:
            x, y, w, h = box["bbox"]
            left, top = max(0, int(x - 0.1 * w)), max(0, int(y - 0.1 * h))
            right = min(width, int(np.ceil(x + 1.1 * w)))
            bottom = min(height, int(np.ceil(y + 1.1 * h)))
            if left < right and top < bottom:
                rgb = cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_BGR2RGB)
                crops.append(preprocess(Image.fromarray(rgb)))
                valid.append(box)
        if not crops:
            return [], boxes, valid, None
        features = normalize(model.encode_image(torch.stack(crops).to(device)), dim=-1)
        cosine = (features @ text.T).float().cpu().numpy()
        return clip_decisions(valid, cosine, mode, temperature, tau), boxes, valid, cosine

    timed = system == "hybrid" and limit is None
    if timed:
        for record in images[:5]:
            infer(record)
        if device == "cuda":
            torch.cuda.synchronize()
    start = perf_counter()
    predictions, proposals, os_batches = [], [], []
    for record in images:
        found, boxes, valid, cosine = infer(record)
        predictions.extend(found)
        proposals.extend(boxes)
        if system == "hybrid" and mode == "os" and cosine is not None:
            os_batches.append((record["image_id"], valid, cosine))
    if timed and device == "cuda":
        torch.cuda.synchronize()
    fps = len(images) / (perf_counter() - start) if timed else None
    stats = {"fps": fps, "images": len(images), "temperature": temperature}

    if system == "hybrid" and mode == "os":
        matched = passed = kept = 0
        for image_id, boxes, cosine in os_batches:
            targets = gt[image_id]
            hits, indices, _ = greedy_match(
                [box["bbox"] for box in boxes], [box["score"] for box in boxes],
                [row["bbox"] for row in targets]
            )
            mcm = mcm_scores(cosine[:, :4], temperature)
            for i, (hit, index) in enumerate(zip(hits, indices)):
                if hit and targets[index]["category_id"] < 4:
                    matched += 1
                    passed += int(mcm[i] >= tau)
                    kept += int(mcm[i] >= tau and cosine[i].argmax() != 4)
        stats.update(matched_base=matched, base_mcm_keep_rate=passed / matched if matched else None,
                     base_pipeline_keep_rate=kept / matched if matched else None)

    folder = OUT / "smoke" if limit is not None else OUT
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{system}_{mode}"
    (folder / f"{stem}_predictions.json").write_text(json.dumps(predictions), encoding="utf-8")
    (folder / f"{stem}_run.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    if system == "hybrid":
        (folder / f"{stem}_proposals.json").write_text(json.dumps(proposals), encoding="utf-8")
    return predictions, stats


def detect_all(limit=None):
    """Run the Hybrid and the Oracle, each in open-vocabulary and open-set mode."""
    for system in ("hybrid", "oracle"):
        for mode in ("ov", "os"):
            predictions, stats = detect(system, mode, limit=limit)
            print(f"{system} {mode}: {len(predictions)} boxes, {stats}")


def main():
    parser = argparse.ArgumentParser(description="M4A: masks, compositing, Poisson demo, Hybrid")
    parser.add_argument("step", choices=("masks", "compose", "demo", "detect", "all"))
    parser.add_argument("--limit", type=int, help="detect only: first N eval images, as a quick test")
    args = parser.parse_args()

    if args.step in ("masks", "all"):
        make_masks()
    if args.step in ("compose", "all"):
        compose()
    if args.step in ("demo", "all"):
        poisson_demo()
    if args.step in ("detect", "all"):
        detect_all(args.limit)


if __name__ == "__main__":
    main()
