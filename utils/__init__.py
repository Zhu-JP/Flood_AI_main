# Re-export public API to maintain backward compatibility
from .seed import seed_packages
from .io import (
    tif_data_ram,
    nc_data_ram,
    get_tile,
    _get_tile_uncached,
    shapely_bounds_to_rasterio_window,
    resample_xr,
)
from .geo import (
    convert_affine,
    convert_shp,
    convert_crs,
    get_world_coast,
    get_coast_masks,
)
from .metrics import make_metrics, update_metrics, compute_metrics
from .masking import (
    flatten_classes,                  # tile-first signature (backward compatible)
    flatten_pred_targ_classes,        # n_classes-first for extra_processing
    processing_blockout_fnc,
    fname_is_ks,
)
from .dataset import load_dataset
from .plotting import plot_flood_map
from .timeutil import (
    parse_date,
    prepare_train_list,
    find_earlier_train_samples,
)
from .misc import recursive_todevice

__all__ = [
    # seed
    "seed_packages",
    # IO
    "tif_data_ram", "nc_data_ram", "get_tile", "_get_tile_uncached",
    "shapely_bounds_to_rasterio_window", "resample_xr",
    # GEO
    "convert_affine", "convert_shp", "convert_crs",
    "get_world_coast", "get_coast_masks",
    # Metrics
    "make_metrics", "update_metrics", "compute_metrics",
    # Masking / classes
    "flatten_classes", "flatten_pred_targ_classes", "processing_blockout_fnc", "fname_is_ks",
    # Dataset
    "load_dataset",
    # Plotting
    "plot_flood_map",
    # Time utils
    "parse_date", "prepare_train_list", "find_earlier_train_samples",
    # Misc
    "recursive_todevice",
]
