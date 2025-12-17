from __future__ import annotations

from pathlib import Path
import numpy as np
import shapely
import pyproj
import geopandas
from typing import Union
from shapely.geometry.base import BaseGeometry as Geometry

from .io import tif_data_ram
import shapely.ops
import numpy as np


def convert_shp(shp, op: callable):
    """Apply a coordinate transform operator to a shapely geometry or array of points."""
    if isinstance(shp, np.ndarray):
        shp = shp.copy()
    coords = shapely.get_coordinates(shp).astype(np.float64)
    coords_transformed = op(coords)
    shp = shapely.set_coordinates(shp, coords_transformed)
    return shp


def convert_affine(shp, transform, dtype=np.float64):
    """Apply an affine transform to a shapely geometry or array of XY points."""
    op = lambda coords: np.array(transform * coords.T, dtype=dtype).T
    return convert_shp(shp, op)


def convert_crs(shp: Union[Geometry, np.ndarray], _from: str, _to: str):
    """Project a geometry or array-of-points from one CRS to another."""
    if _from == _to:
        return shp
    project = pyproj.Transformer.from_crs(_from, _to, always_xy=True).transform
    if isinstance(shp, shapely.Geometry):
        return shapely.ops.transform(project, shp)
    op = lambda xy: np.stack(project(xy[..., 0], xy[..., 1]), axis=-1)
    return convert_shp(shp, op)


def get_world_coast(args):
    """Build/Load a buffered global coastline geometry for coastal masking."""
    args.hydroatlas_path = Path(args.hydroatlas_path)
    basin_path = args.hydroatlas_path / "BasinATLAS_v10_shp"
    basins04_fname = "BasinATLAS_v10_lev04.shp"
    basins_df = geopandas.read_file(basin_path / basins04_fname, use_arrow=True, engine="pyogrio")
    coast_fpath = args.hydroatlas_path / f"world_coast_{args.coast_buffer}.gpkg"
    if coast_fpath.exists():
        world_coast = geopandas.read_file(coast_fpath, use_arrow=True, engine="pyogrio").geometry
    else:
        print("Combining basin geometries to derive world coastline (this may take ~20 minutes)...", end="")
        coast_geom = shapely.unary_union(np.array(basins_df.geometry.values)).simplify(0.01)
        neg_buffer = shapely.buffer(coast_geom, -args.coast_buffer)
        pos_buffer = shapely.buffer(coast_geom, args.coast_buffer)
        world_coast = shapely.difference(pos_buffer, neg_buffer)
        print("done.")
        gdf = geopandas.GeoDataFrame({"geometry": [world_coast]}, geometry="geometry", crs=basins_df.crs)
        gdf.to_file(coast_fpath)
    return basins_df, world_coast


def get_coast_masks(
    folder: Path,
    fnames: list[str],
    basins_df: geopandas.GeoDataFrame,
    world_coast: shapely.Geometry,
    coast_buffer: float = 0.3,
):
    """Pre-compute coastal tile masks for a list of ROI meta files."""
    import json
    import tqdm

    coast_masks = {}
    for fname in tqdm.tqdm(fnames, "Getting coast masks"):
        if not (folder / fname).exists():
            continue
        with open(folder / fname) as f:
            meta = json.load(f)
        tile_fpath = folder / meta["visit_tiles"]
        tiles = geopandas.read_file(tile_fpath, engine="pyogrio", use_arrow=True)
        if tiles.crs != "EPSG:4326":
            tiles = tiles.to_crs("EPSG:4326")

        try:
            if "HYBAS_ID_4" in meta.keys():
                basin_idx = basins_df.HYBAS_ID.values.tolist().index(meta["HYBAS_ID_4"])
            else:
                basin_idx = basins_df.HYBAS_ID.values.tolist().index(meta["HYBAS_ID"])
        except Exception:
            continue

        basin_geom = np.array(basins_df.geometry.values)[basin_idx]
        basin_buffer = shapely.buffer(basin_geom, coast_buffer)
        basin_coast = shapely.intersection(basin_buffer, world_coast)

        tile_geoms = np.array(tiles.geometry.values)[:, None]
        mask = shapely.intersects(tile_geoms, basin_coast)
        coast_masks[fname] = mask
    return coast_masks
