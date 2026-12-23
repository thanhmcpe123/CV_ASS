# CV_ASS: Out-of-Vocabulary Object Detection on Aquarium Images

Our project for Computer Vision (CO3057). We train a detector on 4 base animals (fish, jellyfish, penguin, shark) and check how it handles 3 animals it never got labels for (stingray, puffin, starfish). The full write-up is in our report.

Team: Bùi Đức Nguyên (2452842), Cao Đức Thành (2453164).

## Setup

We used Python 3.12. A GPU helps a lot, since M1 and M4 train YOLOv8n. We ran those steps on a Colab T4 (`notebook/`).

```text
pip install -r requirements.txt
```

YOLO and CLIP weights download by themselves the first time you run the scripts.

Dataset: download **Aquarium Combined** in **YOLOv8** format from [Roboflow Universe](https://universe.roboflow.com/brad-dwyer/aquarium-combined) and unzip it into `data/aquarium/`. Our copy has 638 images (448 train, 127 valid, 63 test). In this version `3 = puffin`, `5 = starfish`, `6 = stingray`.

On Colab, set `OOV_ROOT` to the project folder on Drive so `config.py` can find `data/`.

## How to run

Run from the repo root, in this order:

```text
python preprocess/data_prep.py
python m1_a_mser.py eval
python m1_b_train.py
python m1_b_eval.py
python m2_a_clip.py prompts
python m2_a_clip.py color --reference daylight.jpg
python m2_b_rootsift.py
python m3_a_reject.py
python m3_b_geometry.py
python m4_compose_hybrid.py all
python m4_b_benchmark.py
```

- `data_prep.py` splits the 448 train images into 380 train_base and 68 dev_base, merges valid + test into 190 eval images, and builds the crops and novel cutouts.
- `m2_a_clip.py color` needs a daylight reference photo for Reinhard color transfer. It is not included here; any clear daylight photo saved as `daylight.jpg` in the repo root works, though the Reinhard number will move a bit with a different photo.
- `m2_a_clip.py prompts` writes `outputs/m2/clip_cache.npz`, and M3 and M4 read it, so run it first.
- Use `python m4_compose_hybrid.py detect --limit 5` for a quick test before running the hybrid on all 190 images.

## Files

| File | What it does |
|---|---|
| `config.py` | paths, seed (42), class names |
| `preprocess/data_prep.py` | M0: splits, crops, cutout pool |
| `eval_utils.py` | IoU, Recall@20, AP50 + bootstrap CI, U-Recall, A-OSE, AUROC |
| `m1_a_mser.py` | M1: raw and enhanced MSER proposals |
| `m1_b_train.py`, `m1_b_eval.py` | M1: clean vs trap YOLOv8n, Recall@20 per epoch |
| `m2_a_clip.py` | M2: CLIP prompts and color fixes |
| `m2_b_rootsift.py` | M2: RootSIFT + HSV SVM vs CLIP under rotation |
| `m3_a_reject.py`, `m3_b_geometry.py` | M3: linear probe + MSP, MCM, prototype distances |
| `m4_compose_hybrid.py` | M4: GrabCut masks, hard/feather/Poisson paste, hybrid and oracle runs |
| `m4_b_benchmark.py` | M4: 5-shot YOLO, YOLO-World, master table, error plots |

## Results

All our results are already in `outputs/`, so you can check the numbers without rerunning anything:

- `outputs/m1/m1_proposer_table.csv` (Table 3.1)
- `outputs/m2/m2_prompt_table.csv`, `m2_photometric_table.csv`, `m2_rotation_table.csv` (Table 3.2)
- `outputs/m3/m3_rejector_table.csv` (Table 3.3)
- `outputs/m4/m4_master_table.csv` (Table 3.4)

The figures in the report come from the `.png` files in the same folders.
