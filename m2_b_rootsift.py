import csv
import json

import cv2
import matplotlib.pyplot as plt
import numpy as np
import open_clip
import torch
from PIL import Image
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.svm import SVC

from config import CLASS_NAMES, M0_DIR, ROOT, SEED, set_seed

M2_OUT = ROOT / "outputs" / "m2"
BASE_IDS = {0, 1, 2, 3}
BASE_NAMES = CLASS_NAMES[:4]  # ["fish", "jellyfish", "penguin", "shark"]
ANGLES = [0, 30, 60, 90, 180]
NUM_WORDS = 128
CLIP_PROMPT = "a photo of a {class}"


def load_base_crops(split_name):
    """Read the M0 manifest and load RGB crops for the 4 Base classes (0..3)."""
    manifest_path = M0_DIR / "crops_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Run preprocess/data_prep.py first."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    images = []
    labels = []
    for row in manifest:
        if row["split"] != split_name:
            continue
        if row["category_id"] not in BASE_IDS:
            continue

        crop_path = M0_DIR / row["crop_path"]
        bgr = cv2.imread(str(crop_path))
        if bgr is None:
            raise FileNotFoundError(f"Could not read crop: {crop_path}")

        # Convert BGR (OpenCV default) to RGB immediately so all downstream steps agree.
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        images.append(rgb)
        labels.append(int(row["category_id"]))

    return images, np.array(labels, dtype=int)


def rotate_crop(rgb_image, angle):
    """Rotate a crop around its center using Chap04 inverse affine warping."""
    if angle == 0:
        return rgb_image.copy()

    height, width = rgb_image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, scale=1.0)
    # cv2.warpAffine performs inverse mapping T^-1(x', y') with bilinear interpolation.
    return cv2.warpAffine(rgb_image, matrix, (width, height))


def extract_rootsift(rgb_image, sift):
    """Extract orientation-aligned SIFT descriptors and convert them to RootSIFT."""
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    _, descriptors = sift.detectAndCompute(gray, None)

    # Tiny or blurry crops may produce zero keypoints; return an empty array safely.
    if descriptors is None or len(descriptors) == 0:
        return np.zeros((0, 128), dtype=np.float32)

    descriptors = descriptors.astype(np.float32)
    l1_norms = np.sum(np.abs(descriptors), axis=1, keepdims=True)
    l1_normalized = descriptors / (l1_norms + 1e-7)
    rootsift = np.sqrt(l1_normalized)
    return rootsift


def build_bovw_vocabulary(train_images, sift):
    """Cluster all training RootSIFT descriptors into k=128 visual words."""
    all_descriptors = []
    for image in train_images:
        desc = extract_rootsift(image, sift)
        if len(desc) > 0:
            all_descriptors.append(desc)

    stacked = np.vstack(all_descriptors)
    kmeans = MiniBatchKMeans(n_clusters=NUM_WORDS, random_state=SEED)
    kmeans.fit(stacked)
    return kmeans


def compute_bovw_histograms(images, sift, kmeans):
    """Map each crop's RootSIFT descriptors to a 128-bin visual word histogram."""
    histograms = np.zeros((len(images), NUM_WORDS), dtype=np.float32)
    for idx, image in enumerate(images):
        desc = extract_rootsift(image, sift)
        if len(desc) == 0:
            # Keep an all-zero 128-dim SIFT block when no keypoints are detected.
            continue
        word_ids = kmeans.predict(desc)
        counts = np.bincount(word_ids, minlength=NUM_WORDS)
        histograms[idx] = counts.astype(np.float32)
    return histograms


def extract_hsv_histogram(rgb_image):
    """Compute an L2-normalized 24-bin HSV color histogram (12 H + 6 S + 6 V)."""
    hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)
    h_hist = cv2.calcHist([hsv], [0], None, [12], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], None, [6], [0, 256]).flatten()
    v_hist = cv2.calcHist([hsv], [2], None, [6], [0, 256]).flatten()

    hist = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float32)
    norm = np.linalg.norm(hist)
    if norm > 0:
        hist = hist / norm
    return hist


def compute_hsv_histograms(images):
    """Compute 24-bin HSV histograms for a list of RGB crops."""
    return np.vstack([extract_hsv_histogram(img) for img in images])


def load_clip_4base():
    """Load ViT-B-32 CLIP and precompute normalized text embeddings for the 4 Base classes."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "ViT-B-32-quickgelu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained="openai", device=device
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(model_name)

    prompts = [CLIP_PROMPT.format(**{"class": name}) for name in BASE_NAMES]
    tokens = tokenizer(prompts).to(device)
    with torch.inference_mode():
        text_features = model.encode_text(tokens)
        text_features = torch.nn.functional.normalize(text_features, dim=-1)

    return model, preprocess, text_features, device


def predict_clip_base(images, model, preprocess, text_features, device):
    """Classify RGB crops into the 4 Base classes via zero-shot CLIP cosine similarity."""
    predictions = []
    batch_size = 32
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            batch_imgs = images[start:start + batch_size]
            tensors = [preprocess(Image.fromarray(img)) for img in batch_imgs]
            batch = torch.stack(tensors).to(device)

            image_features = model.encode_image(batch)
            image_features = torch.nn.functional.normalize(image_features, dim=-1)
            scores = image_features @ text_features.T
            predictions.append(scores.argmax(dim=1).cpu().numpy())

    return np.concatenate(predictions)


def save_results(rows):
    """Save the rotation sweep table (CSV) and accuracy curve (PNG)."""
    M2_OUT.mkdir(parents=True, exist_ok=True)

    csv_path = M2_OUT / "m2_rotation_table.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["angle_deg", "clip_base_acc", "rootsift_hsv_svm_acc", "n_eval_base"])
        writer.writerows(rows)
    print(f"Saved table: {csv_path}")

    angles = [row[0] for row in rows]
    clip_accs = [row[1] for row in rows]
    sift_accs = [row[2] for row in rows]

    plt.figure(figsize=(7, 4.5))
    plt.plot(angles, clip_accs, "o-", label="CLIP zero-shot (ViT-B-32)")
    plt.plot(angles, sift_accs, "s--", label="RootSIFT-BoVW + HSV SVM")
    plt.title("Chap04 Rotation Invariance Stress Test (Base Classes)")
    plt.xlabel("Rotation angle (degrees)")
    plt.ylabel("4-Class Base Accuracy")
    plt.xticks(angles)
    plt.ylim(0.0, 1.05)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()

    plot_path = M2_OUT / "m2_rotation_sweep.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f"Saved plot: {plot_path}")


def main():
    set_seed(SEED)

    # Step 1: Load train_base and eval Base crops (0..3: fish, jellyfish, penguin, shark).
    train_images, train_labels = load_base_crops("train_base")
    eval_images, eval_labels = load_base_crops("eval")
    print(f"Loaded {len(train_images)} train_base crops and {len(eval_images)} eval Base crops.")

    # Step 2: Build the 128-word RootSIFT BoVW vocabulary on train_base.
    sift = cv2.SIFT_create()
    kmeans = build_bovw_vocabulary(train_images, sift)

    # Step 3: Encode train_base crops into TF-IDF BoVW + 24-bin HSV features.
    train_bovw_counts = compute_bovw_histograms(train_images, sift, kmeans)
    tfidf = TfidfTransformer()
    train_tfidf = tfidf.fit_transform(train_bovw_counts).toarray().astype(np.float32)
    train_hsv = compute_hsv_histograms(train_images)
    X_train = np.hstack([train_tfidf, train_hsv])

    # Step 4: Train the 4-class Base SVM.
    svm = SVC(kernel="rbf", random_state=SEED)
    svm.fit(X_train, train_labels)
    print(f"Trained 4-class SVM on feature shape: {X_train.shape}")

    # Step 5: Load zero-shot CLIP for the 4 Base classes.
    clip_model, preprocess, text_features, device = load_clip_4base()

    # Step 6: Sweep rotation angles (0 -> 180 deg) on eval Base crops.
    rows = []
    for angle in ANGLES:
        rotated_eval = [rotate_crop(img, angle) for img in eval_images]

        eval_bovw_counts = compute_bovw_histograms(rotated_eval, sift, kmeans)
        eval_tfidf = tfidf.transform(eval_bovw_counts).toarray().astype(np.float32)
        eval_hsv = compute_hsv_histograms(rotated_eval)
        X_eval = np.hstack([eval_tfidf, eval_hsv])

        sift_preds = svm.predict(X_eval)
        sift_acc = float(np.mean(sift_preds == eval_labels))

        clip_preds = predict_clip_base(rotated_eval, clip_model, preprocess, text_features, device)
        clip_acc = float(np.mean(clip_preds == eval_labels))

        print(f"Angle {angle:3d} deg | CLIP={clip_acc:.4f} | RootSIFT+HSV SVM={sift_acc:.4f}")
        rows.append([angle, clip_acc, sift_acc, len(eval_labels)])

    # Step 7: Save CSV comparison table and rotation sweep curve.
    save_results(rows)


if __name__ == "__main__":
    main()
