from pathlib import Path
import argparse
import json
import random
import shutil
from collections import Counter
from math import ceil, floor

import cv2
PROJECT_DIR = Path(__file__).resolve().parent.parent
TRAIN_DIR = PROJECT_DIR / "data" / "aquarium" / "train"

NOVEL_IDS = {3, 5, 6}
SOURCE_TO_PROJECT_ID = {0: 0, 1: 1, 2: 2, 3: 5, 4: 3, 5: 6, 6: 4}
CLASS_NAMES = ("fish", "jellyfish", "penguin", "shark", "stingray", "puffin", "starfish")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Five cutouts per novel class, picked by eye from TRAIN photos only.
# Rules: whole animal visible, nothing in front of it, clean GrabCut outline,
# five different photos. Each entry is (photo name, line number of the box in its label file).
CUTOUT_CHOICES = {
    "stingray": [("IMG_8424", 0), ("IMG_2627", 0), ("IMG_2623", 0), ("IMG_2590", 2), ("IMG_2549", 0)],
    "puffin": [("IMG_2290", 0), ("IMG_2284", 0), ("IMG_2286", 0), ("IMG_8531", 0), ("IMG_3160", 0)],
    "starfish": [("IMG_2383", 0), ("IMG_3187", 0), ("IMG_3181", 0), ("IMG_2545", 2), ("IMG_2376", 0)],
}

def has_novel_object(label_path):
    for line in label_path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if not fields:
            continue

        class_id = int(fields[0])
        if class_id in NOVEL_IDS:
            return True

    return False
def build_eval_gt(aquarium_dir, output_dir):
    # Roboflow source ID -> project ID.
    source_to_project_id = {
        0: 0,  # fish
        1: 1,  # jellyfish
        2: 2,  # penguin
        3: 5,  # puffin
        4: 3,  # shark
        5: 6,  # starfish
        6: 4,  # stingray
    }
    class_names = (
        "fish", "jellyfish", "penguin", "shark",
        "stingray", "puffin", "starfish",
    )

    ground_truth = []
    eval_images = []
    instance_counts = Counter()

    for split in ("valid", "test"):
        images_dir = aquarium_dir / split / "images"
        labels_dir = aquarium_dir / split / "labels"

        for image_path in sorted(images_dir.iterdir()):
            if not image_path.is_file() or image_path.suffix.lower() not in {
                ".jpg", ".jpeg", ".png",
            }:
                continue

            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Could not read image: {image_path}")

            height, width = image.shape[:2]
            image_id = len(eval_images)
            eval_images.append(
                {
                    "image_id": image_id,
                    "image_path": image_path.relative_to(aquarium_dir).as_posix(),
                }
            )

            label_path = labels_dir / f"{image_path.stem}.txt"
            for line in label_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue

                source_id, cx_norm, cy_norm, w_norm, h_norm = line.split()
                category_id = source_to_project_id[int(source_id)]

                box_width = float(w_norm) * width
                box_height = float(h_norm) * height
                # Two raw shark labels in the test split have zero width and height.
                if box_width <= 0 or box_height <= 0:
                    continue
                x = float(cx_norm) * width - box_width / 2
                y = float(cy_norm) * height - box_height / 2

                ground_truth.append(
                    {
                        "image_id": image_id,
                        "bbox": [x, y, box_width, box_height],
                        "category_id": category_id,
                    }
                )
                instance_counts[category_id] += 1

    output_dir.mkdir(parents=True, exist_ok=True)
    gt_path = output_dir / "eval_gt.json"
    images_path = output_dir / "eval_images.json"

    gt_path.write_text(json.dumps(ground_truth, indent=2), encoding="utf-8")
    images_path.write_text(json.dumps(eval_images, indent=2), encoding="utf-8")

    print(f"Saved {len(ground_truth)} boxes from {len(eval_images)} eval images.")
    print(f"Ground truth: {gt_path}")
    print(f"Image index: {images_path}")

    for category_id, class_name in enumerate(class_names):
        count = instance_counts[category_id]
        print(f"{class_name}: {count} instances")
        if category_id >= 4 and count < 20:
            print(f"Warning: {class_name} has fewer than 20 eval instances.")

            
def build_base_splits(train_dir, output_dir):
    images_dir = train_dir / "images"
    labels_dir = train_dir / "labels"

   
    base_ids = {0: 0, 1: 1, 2: 2, 4: 3}

    image_paths = sorted(
        path for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    random.Random(42).shuffle(image_paths)
    train_count = int(len(image_paths) * 0.85)

    splits = {
        "train_base": image_paths[:train_count],
        "dev_base": image_paths[train_count:],
    }

    for split_name, split_images in splits.items():
        split_dir = output_dir / split_name
        (split_dir / "images").mkdir(parents=True, exist_ok=True)
        (split_dir / "labels").mkdir(parents=True, exist_ok=True)

        for image_path in split_images:
            label_path = labels_dir / f"{image_path.stem}.txt"
            base_lines = []

            for line in label_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue

                source_id, *coords = line.split()
                source_id = int(source_id)

                if source_id in base_ids:
                    base_lines.append(" ".join([str(base_ids[source_id]), *coords]))

            shutil.copy2(image_path, split_dir / "images" / image_path.name)
            (split_dir / "labels" / label_path.name).write_text(
                "\n".join(base_lines),
                encoding="utf-8",
            )

        print(f"{split_name}: {len(split_images)} images")

    (output_dir / "data.yaml").write_text(
        f'path: "{output_dir.resolve().as_posix()}"\n'
        "train: train_base/images\n"
        "val: dev_base/images\n"
        "nc: 4\n"
        "names: [fish, jellyfish, penguin, shark]\n",
        encoding="utf-8",
    )


def read_rgb(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def save_rgb(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not save image: {path}")


def image_paths(directory):
    return sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def read_boxes(image_path, image):
    height, width = image.shape[:2]
    label_path = image_path.parent.parent / "labels" / f"{image_path.stem}.txt"
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        category_id, cx, cy, w, h = line.split()
        box_width = float(w) * width
        box_height = float(h) * height
        yield int(category_id), [
            float(cx) * width - box_width / 2,
            float(cy) * height - box_height / 2,
            box_width,
            box_height,
        ]


def padded_crop(image, bbox):
    x, y, width, height = bbox
    image_height, image_width = image.shape[:2]
    left = max(0, min(image_width - 1, floor(x - 0.10 * width)))
    top = max(0, min(image_height - 1, floor(y - 0.10 * height)))
    right = min(image_width, max(left + 1, ceil(x + 1.10 * width)))
    bottom = min(image_height, max(top + 1, ceil(y + 1.10 * height)))
    assert right - left >= 1 and bottom - top >= 1, f"Empty crop for box: {bbox}"
    return image[top:bottom, left:right], left, top


def build_gt_crops(aquarium_dir, base_dir, output_dir, eval_images, eval_gt):
    eval_boxes = {record["image_id"]: [] for record in eval_images}
    for record in eval_gt:
        eval_boxes[record["image_id"]].append((record["category_id"], record["bbox"]))

    manifest = []

    def save_crops(image, image_id, split, boxes):
        for category_id, bbox in boxes:
            crop, _, _ = padded_crop(image, bbox)
            crop_id = len(manifest)
            path = output_dir / "crops" / split / f"{crop_id:05d}.png"
            save_rgb(path, cv2.resize(crop, (224, 224)))
            manifest.append({
                "crop_id": crop_id,
                "image_id": image_id,
                "split": split,
                "bbox": bbox,
                "category_id": category_id,
                "class_name": CLASS_NAMES[category_id],
                "crop_path": path.relative_to(output_dir).as_posix(),
            })

    for record in eval_images:
        image_id = record["image_id"]
        image = read_rgb(aquarium_dir / record["image_path"])
        save_crops(image, image_id, "eval", eval_boxes[image_id])

    first_train_id = max(eval_boxes, default=-1) + 1
    for image_id, path in enumerate(
        image_paths(base_dir / "train_base" / "images"), start=first_train_id
    ):
        image = read_rgb(path)
        save_crops(image, image_id, "train_base", read_boxes(path, image))

    (output_dir / "crops_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    counts = Counter(record["split"] for record in manifest)
    print(f"Saved {counts['train_base']} train_base crops and {counts['eval']} eval crops.")


def find_train_image(train_images, photo_name):
    """Find the one train photo whose file name starts with photo_name."""
    matches = []
    for path in train_images:
        if path.name.startswith(photo_name + "_"):
            matches.append(path)
    if len(matches) != 1:
        raise ValueError(f"Expected one photo for {photo_name}, found {len(matches)}.")
    return matches[0]


def build_cutout_pool(aquarium_dir, output_dir):
    train_images = image_paths(aquarium_dir / "train" / "images")
    manifest = []

    for class_name, choices in CUTOUT_CHOICES.items():
        category_id = CLASS_NAMES.index(class_name)

        for index, (photo_name, box_index) in enumerate(choices, start=1):
            source = find_train_image(train_images, photo_name)
            image = read_rgb(source)
            boxes = list(read_boxes(source, image))
            source_id, bbox = boxes[box_index]

            # Stop if the dataset version changed and this box is another animal.
            if SOURCE_TO_PROJECT_ID[source_id] != category_id:
                raise ValueError(f"Box {box_index} of {photo_name} is not a {class_name}.")

            crop, left, top = padded_crop(image, bbox)
            path = output_dir / "cutout_pool" / class_name / f"{index:02d}.png"
            save_rgb(path, crop)

            # The box was measured on the full photo; move it into the crop.
            x, y, width, height = bbox
            bbox_in_crop = [x - left, y - top, width, height]
            manifest.append({
                "category_id": category_id,
                "class_name": class_name,
                "source_image": source.relative_to(aquarium_dir).as_posix(),
                "source_bbox": bbox,
                "bbox_in_crop": bbox_in_crop,
                "crop_path": path.relative_to(output_dir).as_posix(),
            })
        print(f"Saved {len(choices)} cutouts for {class_name}.")

    (output_dir / "cutout_pool" / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


def save_eval_previews(aquarium_dir, output_dir, eval_images, eval_gt):
    for record in random.Random(42).sample(eval_images, 3):
        image_id = record["image_id"]
        image = read_rgb(aquarium_dir / record["image_path"])
        for annotation in eval_gt:
            if annotation["image_id"] != image_id:
                continue
            x, y, width, height = annotation["bbox"]
            cv2.rectangle(
                image, (round(x), round(y)),
                (round(x + width), round(y + height)), (0, 255, 0), 2,
            )
            cv2.putText(
                image, CLASS_NAMES[annotation["category_id"]],
                (round(x), max(15, round(y) - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
            )
        save_rgb(output_dir / "eval_previews" / f"eval_{image_id:03d}.jpg", image)
    print("Saved 3 eval previews.")


def main():
    parser = argparse.ArgumentParser(description="M0: splits, GT crops and cutout pool")
    parser.add_argument("step", nargs="?", default="all", choices=("all", "cutouts"))
    step = parser.parse_args().step

    # Rebuild only the 15 cutouts; the splits and crops stay untouched.
    if step == "cutouts":
        build_cutout_pool(TRAIN_DIR.parent, PROJECT_DIR / "data" / "m0")
        return

    images_dir = TRAIN_DIR / "images"
    labels_dir = TRAIN_DIR / "labels"
    clean_base_imgs = []

    for image_path in sorted(images_dir.iterdir()):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue

        label_path = labels_dir / f"{image_path.stem}.txt"

        if not has_novel_object(label_path):
            clean_base_imgs.append(image_path)

    aquarium_dir = TRAIN_DIR.parent
    output_path = aquarium_dir / "clean_base_imgs.json"
    if not output_path.exists():
        relative_paths = [
        path.relative_to(aquarium_dir).as_posix()
        for path in clean_base_imgs
]
        output_path.write_text(json.dumps(relative_paths, indent=2), encoding="utf-8")

        print(f"Saved {len(relative_paths)} into {output_path}")
    base_dir = PROJECT_DIR / "data" / "aquarium_base"
    output_dir = PROJECT_DIR / "data" / "m0"
    build_base_splits(TRAIN_DIR, base_dir)
    build_eval_gt(aquarium_dir, output_dir)
    eval_images = json.loads((output_dir / "eval_images.json").read_text(encoding="utf-8"))
    eval_gt = json.loads((output_dir / "eval_gt.json").read_text(encoding="utf-8"))
    build_gt_crops(aquarium_dir, base_dir, output_dir, eval_images, eval_gt)
    build_cutout_pool(aquarium_dir, output_dir)
    save_eval_previews(aquarium_dir, output_dir, eval_images, eval_gt)

if __name__ == "__main__":
    main()
