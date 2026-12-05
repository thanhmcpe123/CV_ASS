import json
import shutil
import torch
from ultralytics import YOLO

from config import AQUARIUM_DIR, BASE_DIR, CLEAN_DIR, DATA_DIR, M1_RUNS, RAW_TO_BASE, SEED, set_seed


def make_clean_base():
    # Build a YOLO training folder using only images that originally had 0 novel animals
    clean_imgs = json.loads((AQUARIUM_DIR / "clean_base_imgs.json").read_text(encoding="utf-8"))
    train_dir = CLEAN_DIR / "train"
    if train_dir.exists():
        shutil.rmtree(train_dir)

    img_out = train_dir / "images"
    lbl_out = train_dir / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    for rel_path in clean_imgs:
        src_img = AQUARIUM_DIR / rel_path
        src_lbl = AQUARIUM_DIR / "train" / "labels" / f"{src_img.stem}.txt"

        # Remap class IDs to 0..3 (specifically shark: 4 -> 3)
        new_lines = []
        for line in src_lbl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            cls_id, *coords = line.split()
            cls_id = int(cls_id)
            if cls_id in RAW_TO_BASE:
                new_lines.append(" ".join([str(RAW_TO_BASE[cls_id]), *coords]))

        shutil.copy2(src_img, img_out / src_img.name)
        (lbl_out / src_lbl.name).write_text("\n".join(new_lines), encoding="utf-8")

    # Share the exact same dev_base validation split as train_base
    yaml_path = CLEAN_DIR / "data.yaml"
    yaml_path.write_text(
        f'path: "{DATA_DIR.resolve().as_posix()}"\n'
        "train: aquarium_clean_base/train/images\n"
        "val: aquarium_base/dev_base/images\n"
        "nc: 4\n"
        "names: [fish, jellyfish, penguin, shark]\n",
        encoding="utf-8",
    )

    n_trap = len(list((BASE_DIR / "train_base" / "images").iterdir()))
    print(f"train_base: {n_trap} images | clean_base: {len(clean_imgs)} images")
    return yaml_path


def train_yolo(data_yaml, name):
    set_seed(SEED)
    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO("yolov8n.pt")
    model.train(
        data=str(data_yaml),
        epochs=25,
        imgsz=640,
        seed=SEED,
        save_period=5,
        workers=2,
        device=device,
        project=str(M1_RUNS),
        name=name,
        exist_ok=True,
    )


if __name__ == "__main__":
    clean_yaml = make_clean_base()

    # 1. Trap model: trained on train_base (unlabelled novel animals remain in pixels)
    train_yolo(BASE_DIR / "data.yaml", "trap_yolo")

    # 2. Causal control: trained on clean_base (zero unlabelled novel animals)
    train_yolo(clean_yaml, "clean_yolo")
