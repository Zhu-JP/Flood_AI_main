from __future__ import annotations

from pathlib import Path
import functools
import numpy as np
import rasterio
import xarray
from typing import Tuple


@functools.cache
def tif_data_ram(fpath: Path) -> rasterio.DatasetReader:
    """Load a GeoTIFF into a Rasterio MemoryFile, returning a dataset handle."""
    memfile = rasterio.MemoryFile()
    with open(fpath, "rb") as tif:
        memfile.write(tif.read())
    tif = rasterio.open(memfile, "r+")
    return tif


def _get_tile_uncached(
    tif: rasterio.DatasetReader,
    bounds: Tuple[float, float, float, float] | None = None,
    bounds_px: Tuple[int, int, int, int] | None = None,
    bounds_in_px: bool = False,
    align: bool = False,
) -> np.ndarray:
    """Read a window from a raster, either in CRS bounds or pixel bounds."""
    if bounds is not None and not bounds_in_px:
        window = shapely_bounds_to_rasterio_window(bounds, tif.transform, align=align)
    elif (bounds is not None and bounds_in_px) or bounds_px is not None:
        window = shapely_bounds_to_rasterio_window(bounds_px, align=align)
    else:
        raise ValueError("Either `bounds` or `bounds_px` must be provided.")
    return tif.read(window=window, resampling=rasterio.enums.Resampling.bilinear)


def get_tile(*args, cache: bool = False, **kwargs) -> np.ndarray:
    """Convenience wrapper to choose cached vs. uncached tile read."""
    if cache:
        if isinstance(args[0], Path):
            tif = tif_data_ram(args[0])  # type: ignore[index]
        else:
            tif = tif_data_ram(args[0].name)  # type: ignore[index]
        return _get_tile_uncached(tif, *args[1:], **kwargs)
    return _get_tile_uncached(*args, **kwargs)


def shapely_bounds_to_rasterio_window(bounds, transform=None, align: bool = True):
    """Convert Shapely bounds (xlo, ylo, xhi, yhi) to Rasterio window.

    If `transform` is provided, input bounds are in CRS coordinates and will be
    converted to pixel space using the inverse transform.
    """
    xlo, ylo, xhi, yhi = bounds

    if transform is not None:
        coords = np.array(((xlo, ylo), (xhi, yhi)))
        (xlo, ylo), (xhi, yhi) = np.array((~transform) * coords.T).T

    if xhi < xlo:
        xlo, xhi = xhi, xlo
    if yhi < ylo:
        ylo, yhi = yhi, ylo

    if align:
        xlo, ylo, xhi, yhi = round(xlo), round(ylo), round(xhi), round(yhi)

    return ((ylo, yhi), (xlo, xhi))


@functools.cache
def nc_data_ram(fpath: Path, start=None, end=None):
    """Load a NetCDF dataset into RAM (optionally slicing over time)."""
    ds = xarray.open_dataset(fpath)
    if start is not None:
        ds = ds.sel(time=slice(start, end))
    return ds.compute()


def resample_xr(
    arr: xarray.Dataset,
    bounds: tuple[int, int, int, int],
    size: tuple[int, int],
    method: str = "nearest",
    x_key: str = "x",
    y_key: str = "y",
):
    """Resample an xarray.Dataset over a target spatial grid."""
    xlo, ylo, xhi, yhi = bounds
    xs = np.linspace(xlo, xhi, size[1])
    ys = np.linspace(yhi, ylo, size[0])
    kwargs = {x_key: xs, y_key: ys}
    return arr.interp(**kwargs, method=method, kwargs={"fill_value": "extrapolate"})
