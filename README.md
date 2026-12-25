# eurosat-mlops

End-to-end MLOps project for land use / land cover classification on Sentinel-2 satellite imagery.
The goal is not only to train a good model, but to build the full lifecycle around it:
reproducible training, experiment tracking, model registry, orchestration, serving and monitoring.

> **Status:** Phase 1 — reproducible baseline training ✅

## Results

| Model | Input | Test accuracy | Test loss |
|---|---|---|---|
| ResNet18 (ImageNet pretrained, full fine-tuning) | RGB 64×64 | **96.9%** | 0.097 |

Metrics are computed on a held-out, stratified test split (15% of the data) that is never used
for training or model selection. The checkpoint is selected by best validation accuracy.

## Dataset

[EuroSAT](https://github.com/phelber/EuroSAT) (RGB version): 27,000 labeled 64×64 patches from
Sentinel-2 covering 10 classes:

`AnnualCrop` · `Forest` · `HerbaceousVegetation` · `Highway` · `Industrial` · `Pasture` ·
`PermanentCrop` · `Residential` · `River` · `SeaLake`

- **Splits:** 70 / 15 / 15 (train / val / test), stratified by class, fixed seed.
- **License:** MIT (see the original repository).
- The data is downloaded locally into `data/` and is **not** committed to the repo.

> Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). *EuroSAT: A Novel Dataset and Deep
> Learning Benchmark for Land Use and Land Cover Classification.* IEEE Journal of Selected Topics
> in Applied Earth Observations and Remote Sensing, 12(7), 2217–2226.

## Training setup

| Parameter | Value |
|---|---|
| Backbone | ResNet18, `ResNet18_Weights.DEFAULT` |
| Optimizer | Adam, lr = 1e-4 |
| Loss | Cross-entropy |
| Batch size | 16 |
| Epochs | 20 |
| Augmentation (train) | Random horizontal flip |
| Normalization | ImageNet mean / std |

All hyperparameters and transforms live in a YAML config (`configs/train/`), so a run can be
reproduced or modified without touching code.

## Project structure

```
eurosat-mlops/
├── configs/
│   └── train/
│       └── train.yaml.example   # copy to train.yaml and set local paths
├── notebooks/                   # data exploration
├── src/eurosat_mlops/
│   ├── data.py                  # sample listing, stratified splits, Dataset, DataLoader
│   ├── model.py                 # ResNet18 with a new classification head
│   ├── train.py                 # train / val loop, checkpoints, CLI entry point
│   └── utils.py                 # config loading, transforms from YAML, checkpoint saving
├── pyproject.toml               # dependencies and tasks (pixi)
└── pixi.lock                    # exact, reproducible environment
```

## Quickstart

Requirements: Linux or WSL2, [pixi](https://pixi.sh) and an NVIDIA GPU with CUDA 12
(it also runs on CPU, just slower).

```bash
# 1. Clone and install the environment
git clone https://github.com/Julio93800/eurosat-mlops.git
cd eurosat-mlops
pixi install

# 2. Download EuroSAT (RGB) into data/
pixi run python -c "from torchvision.datasets import EuroSAT; EuroSAT('data', download=True)"

# 3. Create your config and set data.root and train.output_path
cp configs/train/train.yaml.example configs/train/train.yaml
#   data.root:          <repo>/data/eurosat/42750
#   train.output_path:  where checkpoints will be saved

# 4. Train
pixi run train -conf configs/train/train.yaml
```

## Roadmap

- [x] **Phase 1:** reproducible baseline training (pixi, YAML config, stratified splits)
- [ ] **Phase 2:** experiment tracking and Model Registry with MLflow (`@staging` / `@production` aliases)
- [ ] **Phase 3:** data and training pipeline orchestrated with Prefect
- [ ] **Phase 4:** model serving with FastAPI + Docker
- [ ] **Phase 5:** data drift monitoring with Evidently (simulated sensor / resolution change)
- [ ] **Phase 6:** tests (pytest), Makefile and CI with GitHub Actions
- [ ] **Phase 7:** cloud deployment

## License

MIT