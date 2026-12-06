# CV_ASS

## Download Aquarium Dataset for M0

Use **Aquarium Combined** in **YOLOv8 Object Detection** format, keeping all 7 classes and the three splits (`train`, `valid`, `test`). Download the same version across the team so everyone shares the identical raw dataset.

### Option 1 — Roboflow CLI

Open CMD or PowerShell at the repository root and run:

```text
python -m pip install --upgrade roboflow
roboflow login
roboflow download "duc-nguyen-n8cso/aquarium-vfyie/1" -f yolov8 -l ".\data\aquarium"
```

- At the `login` step, open the [CLI login page](https://app.roboflow.com/auth-cli) printed by the command, copy your **authentication token**, paste it into the terminal, and press Enter. Keep your token private and wait for `Logged in` before running the download command.
- The command above uses version **1** of the Aquarium project in workspace `duc-nguyen-n8cso`. Your account needs access to the project to use this command. If using another project, get `workspace/project/version` under **Versions** and inform the team which version you used.
- `-f yolov8` selects the label format and `-l` specifies the extraction directory. The CLI automatically downloads and extracts into `data/aquarium/`.

### Option 2 — Browser ZIP Download

Open **Versions** in the team project, select version **1**, and choose **Download Dataset** or **Export Dataset**. Select **YOLOv8 → Download ZIP** and extract into `data/aquarium/`. If you do not have access to the team project, you can use the source dataset on [Aquarium Combined on Roboflow Universe](https://universe.roboflow.com/brad-dwyer/aquarium-combined).

You can skip the **Tags** section. Keep the `puffin`, `starfish`, and `stingray` labels in the download so M0 can still read the raw labels.

### Post-Download Check

```text
dir data\aquarium
type data\aquarium\data.yaml
```

The verified version 1 contains `data.yaml` and **638 images**. Each split has `images/` and `labels/` folders, with **448** train images, **127** valid images, and **63** test images.

Read `names` in `data.yaml` to get source IDs. This version has `3 = puffin`, `5 = starfish`, and `6 = stingray`. When writing `data_prep.py`, use the raw labels to identify `clean_base_imgs` before filtering out novel labels, then remap IDs according to the specification for M0 outputs.

When moving to Colab, you can place the entire `aquarium/` folder on Google Drive and point scripts to the mounted directory. Keep a copy of the raw dataset to re-run M0 if needed.
