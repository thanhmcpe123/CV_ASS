import argparse
import csv
import json
from pathlib import Path
import open_clip
import torch
from PIL import Image
import numpy as np
ROOT = Path(__file__).resolve().parent
M0 = ROOT / "data" / "m0"
OUTPUT = ROOT / "outputs" / "m2"
CLASS_NAMES = ("fish", "jellyfish", "penguin", "shark", "stingray", "puffin", "starfish")
PROMPTS = ("{class}", "a photo of a {class}", "an underwater photo of a {class}")
BATCH_SIZE = 32


def read_manifest():
    path = M0 / "crops_manifest.json"
    return json.loads(path.read_text(encoding="utf-8"))


def save_table(name, headers, rows):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / name
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        writer.writerows(rows)
    print(f"Saved: {path}")


def load_clip():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "ViT-B-32-quickgelu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained="openai", device=device
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(model_name)
    return model, preprocess, tokenizer, device


def read_clip_batch(rows, preprocess, device):
    image_tensors = []
    for row in rows:
        with Image.open(M0 / row["crop_path"]) as image:
            image_tensors.append(preprocess(image.convert("RGB")))
    return torch.stack(image_tensors).to(device)


def encode_crops(rows, model, preprocess, device):
    embeddings = []
    with torch.inference_mode():
        for start in range(0, len(rows), BATCH_SIZE):
            batch = read_clip_batch(rows[start:start + BATCH_SIZE], preprocess, device)
            features = model.encode_image(batch)
            embeddings.append(torch.nn.functional.normalize(features, dim=-1))
    return torch.cat(embeddings, dim=0)


def clip_one():
    """Try CLIP on one starfish crop before evaluating the full split."""
    crop = None
    for row in read_manifest():
        if row["split"] == "eval" and row["class_name"] == "starfish":
            crop = row
            break
    if crop is None:
            raise SystemExit("No starfish crop in the M0 eval split.")

    crop_path = M0 / crop["crop_path"]
    if not crop_path.is_file():
        raise SystemExit(f"Missing M0 crop: {crop_path}")

    print(f"Crop: {crop_path}")
    print(f"Ground truth: {crop['class_name']}")
    model, preprocess, tokenizer, device = load_clip()

    # Load and preprocess the crop as a batch of one RGB image.
    with Image.open(crop_path) as image:
        image_batch = preprocess(image.convert("RGB")).unsqueeze(0).to(device)

    # Encode the crop and all seven bare class names.
    text_batch = tokenizer(list(CLASS_NAMES)).to(device)
    with torch.inference_mode():
        image_features = model.encode_image(image_batch)
        text_features = model.encode_text(text_batch)

    # Normalize each row and print the seven cosine scores.
    image_features = torch.nn.functional.normalize(image_features, dim=-1)
    text_features = torch.nn.functional.normalize(text_features, dim=-1)
    scores = (image_features @ text_features.T)[0]
    for name, score in zip(CLASS_NAMES, scores.tolist()):
        print(f"{name}: {score:.4f}")

    # Convert the highest-scoring index back to a class name.
    best_index = scores.argmax().item()
    prediction = CLASS_NAMES[best_index]
    print(f"Prediction: {prediction}")
    print(f"Correct: {prediction == crop['class_name']}")


def compare_prompts():
    # Evaluate all three prompts on eval and report per-class accuracy.
    manifest = read_manifest()
    rows = [row for row in manifest if row["split"] == "eval"]
    labels = np.array([row["category_id"] for row in rows])
    model, preprocess, tokenizer, device = load_clip()
    image_features = encode_crops(rows, model, preprocess, device)

    best_accuracy = -1
    best_predictions = None
    best_template = None
    prompt_features = []
    table = []
    for template in PROMPTS:
        texts = [template.format(**{"class": name}) for name in CLASS_NAMES]
        print(f"{template}: {texts}")
        text_batch = tokenizer(texts).to(device)
        with torch.inference_mode():
            text_features = torch.nn.functional.normalize(model.encode_text(text_batch), dim=-1)
            scores = image_features @ text_features.T
            predictions = scores.argmax(dim=1).cpu().numpy()
        prompt_features.append(text_features.cpu().numpy())
        correct = predictions == labels
        accuracy = correct.mean()
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_predictions = predictions
            best_template = template
        class_accuracies = []
        for class_id in range(len(CLASS_NAMES)):
            mask = labels == class_id
            class_accuracies.append(correct[mask].mean() if mask.any() else "")
        table.append([template, accuracy, *class_accuracies])

    save_table("m2_prompt_table.csv", ["prompt", "accuracy", *CLASS_NAMES], table)

    # Plot a 7-by-7 confusion matrix for the best-performing prompt.
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    display = ConfusionMatrixDisplay.from_predictions(
        labels, best_predictions, labels=range(len(CLASS_NAMES)),
        display_labels=CLASS_NAMES, xticks_rotation=45,
    )
    display.ax_.set_title(best_template)
    display.figure_.savefig(OUTPUT / "prompt_confusion_matrix.png", bbox_inches="tight")
    plt.close(display.figure_)

    # Save embeddings in crop, prompt, and class order.
    train_rows = [row for row in manifest if row["split"] == "train_base"]
    train_features = encode_crops(train_rows, model, preprocess, device)
    np.savez(
        OUTPUT / "clip_cache.npz",
        train_embeddings=train_features.cpu().numpy(),
        eval_embeddings=image_features.cpu().numpy(),
        text_embeddings=np.stack(prompt_features),
        train_crop_ids=np.array([row["crop_id"] for row in train_rows]),
        eval_crop_ids=np.array([row["crop_id"] for row in rows]),
        class_names=np.array(CLASS_NAMES),
        prompt_templates=np.array(PROMPTS),
    )


def color_versions(rgb, gamma, reference_lab):
    import cv2

    # Chap02, slides 7 and 14.
    means = rgb.mean(axis=(0, 1), keepdims=True)
    gray_world = np.clip(rgb * means.mean() / np.maximum(means, 1e-6), 0, 1)
    gamma_rgb = np.power(rgb, gamma)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    crop_mean = lab.mean(axis=(0, 1))
    crop_std = lab.std(axis=(0, 1))
    ref_mean = reference_lab.mean(axis=(0, 1))
    ref_std = reference_lab.std(axis=(0, 1))
    adjusted_lab = (lab - crop_mean) * ref_std / np.maximum(crop_std, 1e-6) + ref_mean
    reinhard = cv2.cvtColor(adjusted_lab, cv2.COLOR_LAB2RGB)
    return rgb, gray_world, gamma_rgb, reinhard


def read_dev_crops():
    import cv2
    from preprocess.data_prep import image_paths, padded_crop, read_boxes, read_rgb

    dev_images = ROOT / "data" / "aquarium_base" / "dev_base" / "images"
    for path in image_paths(dev_images):
        image = read_rgb(path)
        for label, bbox in read_boxes(path, image):
            crop, _, _ = padded_crop(image, bbox)
            yield cv2.resize(crop, (224, 224)).astype(np.float32) / 255, label


@torch.inference_mode()
def compare_color(reference_path):
    import cv2

    with Image.open(reference_path) as image:
        reference_rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    reference_lab = cv2.cvtColor(reference_rgb, cv2.COLOR_RGB2LAB)

    model, preprocess, tokenizer, device = load_clip()
    normalize = torch.nn.functional.normalize
    text = normalize(model.encode_text(tokenizer(list(CLASS_NAMES)).to(device)), dim=-1)

    def predict(versions):
        images = []
        for rgb in versions:
            pixels = np.clip(rgb, 0, 1) * 255
            pixels = np.rint(pixels).astype(np.uint8)
            images.append(Image.fromarray(pixels))
        batch = torch.stack([preprocess(image) for image in images]).to(device)
        features = normalize(model.encode_image(batch), dim=-1)
        scores = features @ text.T
        return scores.argmax(dim=1).cpu().numpy()

    # Select gamma on dev_base before evaluating the four treatments.
    candidates = (0.65, 0.7, 0.75)
    gamma_hits = np.zeros(len(candidates), dtype=int)
    for rgb, label in read_dev_crops():
        predictions = predict([np.power(rgb, value) for value in candidates])
        gamma_hits += (label == predictions) # One correct/incorrect value per candidate.
    gamma = candidates[gamma_hits.argmax()]

    rows = [row for row in read_manifest() if row["split"] == "eval"]
    hits = np.zeros(4, dtype=int)
    for row in rows:
        with Image.open(M0 / row["crop_path"]) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
        predictions = predict(color_versions(rgb, gamma, reference_lab))
        hits += predictions == row["category_id"]

    print(f"Gamma selected on dev_base: {gamma}")
    table = []
    for name, count in zip(("Raw", "Gray-World", "Gamma", "Reinhard"), hits):
        print(f"{name}: {count / len(rows):.2%}")
        table.append([
            name, int(count), len(rows), count / len(rows),
            gamma if name == "Gamma" else "",
            reference_path.name if name == "Reinhard" else "",
        ])
    save_table(
        "m2_photometric_table.csv",
        ["treatment", "correct", "total", "accuracy", "gamma", "reference_image"],
        table,
    )


def main():
    steps = {
        "clip-one": clip_one, "prompts": compare_prompts, "color": compare_color,
    }
    parser = argparse.ArgumentParser(description="M2A: CLIP prompts and color repair")
    parser.add_argument("step", nargs="?", default="clip-one", choices=steps)
    parser.add_argument("--reference", type=Path, help="Daylight reference image for color")
    args = parser.parse_args()
    if args.step == "color":
        if args.reference is None or not args.reference.is_file():
            parser.error("color requires --reference pointing to an existing daylight photo")
        compare_color(args.reference)
    else:
        steps[args.step]()


if __name__ == "__main__":
    main()
