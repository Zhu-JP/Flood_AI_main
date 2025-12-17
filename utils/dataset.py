from __future__ import annotations

from pathlib import Path
import functools
import pandas as pd
import torch
from typing import Dict, Tuple

from .geo import get_world_coast
from .io import tif_data_ram, nc_data_ram, shapely_bounds_to_rasterio_window, resample_xr, get_tile, _get_tile_uncached
from .metrics import make_metrics, update_metrics, compute_metrics  # re-exported in __init__
from .masking import processing_blockout_fnc, flatten_classes, fname_is_ks   # re-exported in __init__


def read_partitions(folder: Path, fold: int):
    """Read train/val/test partitions based on the provided fold ID."""
    import constants

    test_partition = fold
    val_partition = (test_partition + 1) % constants.N_PARTITIONS
    val_partition_fname = f"floodmap_partition_{val_partition}.txt"
    test_partition_fname = f"floodmap_partition_{test_partition}.txt"
    train_fnames, val_fnames, test_fnames = {}, {}, {}
    for fpath in list((folder / "partitions").glob("floodmap_partition_?.txt")):
        fnames = pd.read_csv(fpath, header=None)[0].values.tolist()
        if fpath.name == test_partition_fname:
            test_fnames[fpath.name] = fnames
        elif fpath.name == val_partition_fname:
            val_fnames[fpath.name] = fnames
        else:
            train_fnames[fpath.name] = fnames
    return train_fnames, val_fnames, test_fnames


def get_norms(args) -> Dict[str, tuple]:
    """Load normalization statistics for configured sources."""
    import torch
    import utils.normalisation as normalisation

    norms = {}
    data_folder = Path(args.data_folder)
    if "era5" in args.data_sources:
        era5_norm = normalisation.get_era5_norm(data_folder, args.era5_keys)
        norms["era5"] = (
            torch.tensor(era5_norm["mean"].values).reshape((1, 1, -1, 1, 1)),
            torch.tensor(era5_norm["std"].values).reshape((1, 1, -1, 1, 1)),
        )
    if "era5_land" in args.data_sources:
        era5l_norm = normalisation.get_era5_land_norm(data_folder, args.era5_land_keys)
        norms["era5_land"] = (
            torch.tensor(era5l_norm["mean"].values).reshape((1, 1, -1, 1, 1)),
            torch.tensor(era5l_norm["std"].values).reshape((1, 1, -1, 1, 1)),
        )
    if "glofas" in args.data_sources:
        glofas_norm = normalisation.get_glofas_norm(data_folder, args.fold, args.glofas_keys)
        norms["glofas"] = (
            torch.tensor(glofas_norm["mean"].values).reshape((1, 1, -1, 1, 1)),
            torch.tensor(glofas_norm["std"].values).reshape((1, 1, -1, 1, 1)),
        )
    if "hydroatlas_basin" in args.data_sources:
        hydroatlas_norm = normalisation.get_hydroatlas_norm(data_folder, args.hydroatlas_keys)
        norms["hydroatlas_basin"] = (
            torch.tensor(hydroatlas_norm["mean"].values).reshape((1, -1, 1, 1)),
            torch.tensor(hydroatlas_norm["std"].values).reshape((1, -1, 1, 1)),
        )
    if "dem_local" in args.data_sources or "dem_context" in args.data_sources:
        dem_norm = normalisation.get_dem_norm(data_folder, fold=args.fold)
        norms["dem"] = (
            torch.tensor(dem_norm["mean"].values).reshape((1, -1, 1, 1)),
            torch.tensor(dem_norm["std"].values).reshape((1, -1, 1, 1)),
        )
    if "hand" in args.data_sources:
        hand_norm = normalisation.get_hand_norm(data_folder, fold=args.fold)
        norms["hand"] = (
            torch.tensor(hand_norm["mean"].values).reshape((1, -1, 1, 1)),
            torch.tensor(hand_norm["std"].values).reshape((1, -1, 1, 1)),
        )
    if "s1" in args.data_sources:
        s1_norm = normalisation.get_s1_norm(data_folder, fold=args.fold)
        norms["s1"] = (
            torch.tensor(s1_norm["mean"].values).reshape((1, -1, 1, 1)),
            torch.tensor(s1_norm["std"].values).reshape((1, -1, 1, 1)),
        )
    return norms


def load_dataset(args):
    """Return dataloaders and shared resources with a configurable loader backend."""
    from dataloader import FloodForecastDataset_random, FloodForecastDataset_streaming

    all_data = {}
    all_data["norms"] = get_norms(args)
    g = torch.Generator()
    g.manual_seed(args.seed)

    data_folder = Path(args.data_folder).expanduser()
    train_fnames, val_fnames, test_fnames = read_partitions(data_folder, args.fold)
    all_data["basins_df"], all_data["world_coast"] = get_world_coast(args)

    # Select dataset implementation
    loader_kind = getattr(args, "loader", "precompute")
    DatasetCls = FloodForecastDataset_streaming if loader_kind == "streaming" else FloodForecastDataset_random

    train_ds = DatasetCls(data_folder, args, meta_fnames=train_fnames, label_sources=getattr(args, "train_label_sources", None), state="train")
    val_ds = DatasetCls(data_folder, args, meta_fnames=val_fnames, state="val")
    test_ds = DatasetCls(data_folder, args, meta_fnames=test_fnames, state="test")

    all_data["train_dl"] = train_ds
    all_data["val_dl"] = val_ds
    all_data["test_dl"] = test_ds
    return all_data
