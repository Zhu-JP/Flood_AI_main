from __future__ import annotations

import re
import numpy as np
import constants
from .io import tif_data_ram, shapely_bounds_to_rasterio_window


def fname_is_ks(fname: str) -> bool:
    """Return True if filename matches Kuroshio test naming pattern."""
    return re.match(r"\d{3}-\d{1,2}-", fname) is not None


def flatten_classes_tile(tile: np.ndarray, n_classes: int) -> np.ndarray:
    """Map raw labels to {background, water} with ignore index for >2."""
    # tile = tile.copy()
    tile[tile > 2] = -100  # ignored
    if n_classes == 2:
        tile[tile == 2] = 1
    return tile


def flatten_pred_targ_classes(n_classes, pred_tile, targ_tile, *_, **__):
    """Extra-processing function signature used during evaluation.

    Accepts (n_classes, pred_tile, targ_tile, fname, window) and returns
    the mapped prediction/target tiles.
    """
    pred_tile = flatten_classes_tile(pred_tile, n_classes)
    targ_tile = flatten_classes_tile(targ_tile, n_classes)
    return pred_tile, targ_tile


def flatten_classes(*args, **kwargs):
    """Backward-compatible dispatcher.

    - flatten_classes(tile, n_classes) -> tile (np.ndarray)
    - flatten_classes(n_classes, pred_tile, targ_tile, ...) -> (pred_tile, targ_tile)
    """
    if len(args) >= 2 and isinstance(args[0], np.ndarray):
        tile, n_classes = args[0], args[1]
        return flatten_classes_tile(tile, n_classes)
    # Assume extra_processing-style call
    return flatten_pred_targ_classes(*args, **kwargs)


def processing_blockout_fnc(cache_folder, block: str):
    """Return a function that masks out specific areas before class flattening."""
    def blockout_inner(n_classes, pred_tile, targ_tile, fmap_fname, window):
        if n_classes == 2 and block == "kurosiwo-pw":
            mask = targ_tile == constants.KUROSIWO_PW_CLASS
            pred_tile[mask] = -100
            targ_tile[mask] = -100
        elif n_classes == 2 and block == "worldcover-water":
            worldcover_tif_fpath = cache_folder / f"{fmap_fname.stem}-worldcover.tif"
            tif = tif_data_ram(worldcover_tif_fpath)
            cover = tif.read(window=window)
            mask = (cover == constants.WORLDCOVER_PW_CLASS)
            pred_tile[mask] = -100
            targ_tile[mask] = -100
        elif n_classes == 2 and block == "gswe-3":
            gswe_tif_path = cache_folder / f"{fmap_fname.stem}-gswe.tif"
            tif = tif_data_ram(gswe_tif_path)
            cover = tif.read(window=window)
            mask = (cover == constants.GSWE_STRICTEST_CLASS)[None]
            pred_tile[mask] = -100
            targ_tile[mask] = -100
        return flatten_pred_targ_classes(n_classes, pred_tile, targ_tile, fmap_fname, window)
    return blockout_inner
