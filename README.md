# LOAN-DR: how to run

## 1. Requirements

- Python 3.12
- An NVIDIA GPU with CUDA (all images are kept in GPU memory; about 4 GB is enough)

```bash
pip install -r requirements.txt
```

If pip installs a CPU-only PyTorch, install the CUDA build for your system from
[pytorch.org](https://pytorch.org/get-started/locally/) first, then run the command above again.

## 2. Dataset

Download version 0.3 of the Paraguay fundus dataset from [Zenodo](https://zenodo.org/records/4891308) and unzip it
next to this folder, so the seven class folders sit in `../paraguay/`:

```
Eye1/
├── paraguay/
│   ├── 1. No DR signs/
│   ├── 2. Mild (or early) NPDR/
│   ├── ...
│   └── 7. Advanced PDR/
└── loan_dr/        ← run commands from here
```

The dataset path is set by `SRC` near the top of `prep.py`. If your dataset is somewhere else, change `SRC` to
point to the folder that contains the seven class folders.

## 3. Run everything

```bash
./run_all.sh
```

This preprocesses the images, trains all 25 experiments, then runs the explainability and analysis steps. On one
GPU it takes about 1.5 hours with 3 trainings in parallel. Finished runs are skipped, so you can stop and restart it.
To change how many trainings share the GPU:

```bash
JOBS=1 ./run_all.sh
```

## 4. Run step by step

```bash
python3 prep.py                                     # crop, enhance, cache images; make the train/val/test split
python3 train.py --model loan_dr --task t2          # train one model on one task
python3 xai.py --task t2                            # explainability maps and scores
python3 analysis.py                                 # all tables and figures
```

`train.py` options:

| Option | Values | Default |
|---|---|---|
| `--model` | `loan_dr`, `loan_dr_noms`, `loan_dr_noattn`, `loan_dr_noord`, `resnet50`, `densenet121`, `efficientnet_b0`, `mobilenetv3`, `convnext_tiny`, `vit_small` | required |
| `--task` | `t1` (binary), `t2` (4-class), `t3` (6-class) | `t2` |
| `--img` | `enh` (enhanced), `raw` | `enh` |
| `--tag` | output folder name | model name |
| `--epochs` | number of epochs | `20` |

## 5. Outputs

| Folder | Content |
|---|---|
| `data/` | Cached images and `meta.csv` (labels and split) |
| `runs/<task>/<tag>/` | `best.pt` (weights), `pred.npz` (test predictions), `log.json` (per-epoch history) |
| `runs/logs/` | Training logs |
| `results/tables/` | All tables (`.csv` and LaTeX `.tex`) |
| `results/figures/` | All figures (`.pdf` and `.png`) |

## 6. Compile the paper

```bash
cd paper
pdflatex main.tex && pdflatex main.tex
```

Run it twice so cross-references resolve; BibTeX is not needed. On Overleaf, upload `paper/main.tex` and the
`paper/figures/` folder. If you regenerate the results, copy the updated figure PDFs from `results/figures/` into
`paper/figures/`.
