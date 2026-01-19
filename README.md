# Calibration-free Global Real-time Flood Inundation Forecasting with Artificial Intelligence

Flood-AI is an AI-based framework for **global-scale, high-resolution flood inundation forecasting**. It combines satellite observations, meteorological/hydrological reanalysis, geophysical layers, and weather forecasts to produce **10-meter flood inundation forecasts** with **>10-day lead times**, without local calibration.

This repository provides code for **training, evaluation, inference (GeoTIFF outputs), and metric reporting**.

## Data

The core training/evaluation data are built on the **Global Flood Forecasting (GFF) multimodal dataset**:

- `https://zenodo.org/records/14184289`

This project also uses public data products including (see paper for full details):

- HydroATLAS: `https://www.hydrosheds.org/hydroatlas`
- Dartmouth Flood Observatory: `https://floodobservatory.colorado.edu/temp/`
- Copernicus DEM (PRISM portal): `https://prism-dem-open.copernicus.eu/pd-desk-open-access/prismDownload`
- ERA5 / ERA5-Land: `https://cds.climate.copernicus.eu/cdsapp#!/dataset/reanalysis-era5-single-levels?tab=overview`
- KuroSiwo flood maps: `https://github.com/Orion-AI-Lab/KuroSiwo`
- Sentinel-1 (ASF): `https://search.asf.alaska.edu/`
- HAND: `https://storymaps.arcgis.com/stories/fcd5cba6104645349f59e504042bacd6`
- ECMWF Open Data / TIGGE: `https://apps.ecmwf.int/datasets/data/tigge`

**Data-processing code references**

- GFF data-processing & flood-map generation:
  - `https://github.com/Multihuntr/gff/tree/main`
- Pretrained FloodViT / SNUNet on KuroSiwo:
  - `https://github.com/Orion-AI-Lab/KuroSiwo`

## Installation and Requirements

**Environment:** To run this code, you will need Python and several scientific libraries. Key requirements include:

- Python 3.8+ (tested with Python 3.9)
- PyTorch (for deep learning model training/inference; tested with PyTorch 1.12+ or 2.x, with CUDA for GPU acceleration)
- TorchMetrics (for evaluation metrics like F1, precision, recall)
- Geospatial libraries: GeoPandas, Rasterio, Shapely/pyogrio (for handling geospatial data and reading/writing GeoTIFFs and shapefiles)
- Data handling: pandas, numpy, etc.
- Matplotlib (for plotting results like confusion matrices and flood map previews)

We recommend using a Python virtual environment. You can install the required packages via pip or conda. For example, using pip:

```
pip install torch torchmetrics geopandas rasterio pandas numpy matplotlib
```

> **Note:** Installing GeoPandas and Rasterio might require system dependencies (GEOS, GDAL, etc.). If you encounter installation issues, consider using **conda** (e.g., `conda install geopandas rasterio -c conda-forge`) to easily handle these dependencies.

**Hardware:** Training the model benefits from a CUDA-compatible GPU (the model will automatically use a GPU if available). CPU-only execution is possible but will be significantly slower, especially for training on large datasets. Ensure you have sufficient disk space for the dataset (the full GFF dataset is large, with several GBs of data).

## Usage and Configuration

The training/evaluation behavior can be adjusted through various command-line arguments (defined in **Hyperparameter.py**). Some commonly used options include:

- `--data_folder`: Path to the root of the dataset (default: `data/gff`).
- `--is_train`: Whether to run training before evaluation (default is `True`). Set this to `False` if you want to **skip training** and just run inference/evaluation using a pre-trained model (in this case, ensure `output/<fold>/best.ckpt` exists or provide a checkpoint).
- `--fold`: Which data partition (fold) to use for train/val/test split (0–4, default 4). Five-fold cross-validation splits are defined by the dataset.
- `--epoch`: Number of training epochs (default 10).
- `--batch_size`: Batch size for training (default 16).
- `--base_lr`: Base learning rate for the AdamW optimizer (default 0.0015) and `--lr_decay` for learning rate schedule per epoch (default 0.8).
- `--emb_dim`, `--cond_dim`, `--n_layers`, `--num_heads`: Model architecture parameters (embedding dimension, conditioning dimension, number of transformer layers, and attention heads). These define the backbone model (by default, a Vision Transformer-based architecture for flood mapping).
- `--data_sources`: Which input data modalities to use. By default, all available sources are enabled (ERA5, ERA5-Land, GloFAS, HydroATLAS, DEM, HAND, Sentinel-1, etc.). You can toggle these to ablate or if certain data files are not available.
- *...and others*. Run `python train.py --help` to see the full list of options and their default values.

For typical use, you might not need to change most settings. Ensure the `--data_folder` is correct, and optionally adjust `--batch_size` or training epochs based on your hardware capability. The default hyperparameters were chosen to reproduce the results in our paper. Training for 10 epochs on the full dataset with a modern GPU may take on the order of several hours, depending on batch size and I/O speed.

## Demo: Single-case Inference (`demo_one_case_infer.py`)

This script runs **inference on one GFF case** (one ROI) and writes:

- a **predicted flood inundation GeoTIFF** aligned to the case floodmap grid
- optional **per-class metrics** (F1 / Precision / Recall) and a **confusion matrix** figure
- optional **quicklook PNGs** for ground truth and prediction (best-effort)

### Prerequisites

1. You have a prepared GFF-style dataset directory (with `rois/`, exported modality rasters, etc.).
2. You have a trained checkpoint:
   - either `ckpt/best.ckpt` (default), or
   - any `best.ckpt` produced under `output/<fold>/*_save_model/best.ckpt`.

> Note: The script will attempt to load normalization statistics (`norms.json`/`norms.pt`).  
> If not found, it falls back to `utils.load_dataset(args)` which can be slow.

### Key Inputs

For a given `--case_id` (e.g. `267-1-2018-02-02`), the script expects to find:

- ROI meta file under: `<data_folder>/rois/<case_id>*.(json|geojson)`
- flood map GeoTIFF referenced by the meta file (e.g. `meta["floodmap"]`)
- tile grid (vector) referenced by the meta file (e.g. `meta["visit_tiles"]`)
- exported modality rasters co-located with the floodmap (e.g. `*-era5.tif`, `*-glofas.nc`, etc.) depending on `--data_sources`

### Example Commands

```bash
python demo_single_case_infer.py ^
  --data_folder data\gff ^
  --case_id 267-1-2018-02-02 ^
  --checkpoint ckpt\best.ckpt ^
  --weather_csv data\gff\rois\pred_weather_267-1-2018-02-02.csv ^
  --out_dir output\demo ^
  --batch_size 16
```





## Algorithm

![image-20260119165425220](docs/algorithm1.png)

![image-20260119165443482](docs/algorithm2.png)

![image-20260119165500491](docs/algorithm3.png)

