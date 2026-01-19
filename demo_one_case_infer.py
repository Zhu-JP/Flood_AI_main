# demo_one_case_infer.py
from __future__ import annotations

import argparse
import base64
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import shapely
import torch
from torch.nn.utils.rnn import pad_sequence
from shapely.geometry import Polygon

import constants
import utils
import data_sources
from model import Model
from Hyperparameter import build_parser, _defaulted_paths
from loss import DeterministicCrossEntropyLoss  # not strictly needed, but keeps environment consistent
from torchmetrics.classification import (
    MulticlassF1Score,
    MulticlassPrecision,
    MulticlassRecall,
    MulticlassConfusionMatrix,
)

from utils.dataset import get_norms

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _find_case_meta(rois_dir: Path, case_id: str) -> Path:
    p = rois_dir / case_id
    if p.exists():
        return p
    for ext in [".json", ".geojson"]:
        cand = rois_dir / f"{case_id}{ext}"
        if cand.exists():
            return cand
    cands = list(rois_dir.glob(f"{case_id}*.json")) + list(rois_dir.glob(f"{case_id}*.geojson"))
    if not cands:
        raise FileNotFoundError(f"Cannot find meta file for case_id={case_id} under {rois_dir}")
    cands = sorted(cands)
    logging.warning(f"Meta file not uniquely identified; using: {cands[0].name}")
    return cands[0]


def _mk_context_geom(args, geom_4326: shapely.Geometry):
    degrees = constants.CONTEXT_DEGREES / 2 if args.half_extent_context else constants.CONTEXT_DEGREES
    w = h = degrees
    lon, lat = shapely.get_coordinates(geom_4326.centroid)[0]
    lonlo, latlo = lon - w / 2, lat + h / 2
    lonhi, lathi = lon + w / 2, lat - h / 2
    return shapely.box(lonlo, latlo, lonhi, lathi)


def _adjust_longitude_poly(poly: Polygon) -> Polygon:
    coords = list(poly.exterior.coords)
    adjusted = []
    for x, y in coords:
        if x < 0:
            x += 360
        adjusted.append((x, y))
    return Polygon(adjusted)


def _lat_slice(ds, miny: float, maxy: float):
    lat = ds["latitude"].values
    if len(lat) >= 2 and lat[0] > lat[-1]:
        return slice(maxy, miny)
    return slice(miny, maxy)


def decode_weather_pred_b64(b64: str, T: int, D: int) -> np.ndarray:
    raw = base64.b64decode(b64.encode("ascii"))
    arr = np.frombuffer(raw, dtype=np.float32)
    return arr.reshape(T, D)


class WeatherPredCSV:
    """Read tile-wise weather_pred from the CSV exported by export_pred_weather_case_to_csv.py"""

    def __init__(self, csv_path: Path):
        self.csv_path = csv_path
        self._cache: Dict[int, np.ndarray] = {}
        self._df = pd.read_csv(csv_path)

    def get(self, tile_idx: int) -> np.ndarray:
        if tile_idx in self._cache:
            return self._cache[tile_idx]
        sub = self._df[self._df["tile_idx"] == tile_idx]
        if len(sub) != 1:
            raise KeyError(f"weather csv missing tile_idx={tile_idx} (rows={len(sub)})")
        row = sub.iloc[0]
        arr = decode_weather_pred_b64(row["weather_pred_b64"], int(row["T"]), int(row["D"]))
        self._cache[tile_idx] = arr
        return arr


def _load_weather_pred_single_from_nc(ds_weather, meta: dict, geom_4326: shapely.Geometry, grid_size: int = 32) -> np.ndarray:
    import xarray as xr  # local import to avoid forcing dependency if using CSV

    pre_date = pd.to_datetime(meta["pre1_date"]).replace(tzinfo=None)
    post_date = pd.to_datetime(meta["post_date"]).replace(tzinfo=None)
    ds_subset = ds_weather.sel(time=slice(pre_date, post_date))

    geom_adj = _adjust_longitude_poly(geom_4326)
    minx, miny, maxx, maxy = geom_adj.bounds
    ds_window = ds_subset.sel(longitude=slice(minx, maxx), latitude=_lat_slice(ds_subset, miny, maxy))

    if len(ds_window.longitude) == 0 or len(ds_window.latitude) == 0:
        c = geom_adj.centroid
        point = ds_subset[["u10", "v10", "cp", "tp"]].sel(longitude=c.x, latitude=c.y, method="nearest")
        arr = point.to_array().values.T  # [T,4]
        if arr.size == 0:
            return np.zeros((1, grid_size * grid_size * 4), dtype=np.float32)
        arr_full = np.tile(arr[:, None, None, :], (1, grid_size, grid_size, 1))
        return arr_full.reshape(arr.shape[0], -1).astype(np.float32)

    new_lon = np.linspace(minx, maxx, grid_size)
    new_lat = np.linspace(miny, maxy, grid_size)
    ds_resampled = ds_window.interp(longitude=new_lon, latitude=new_lat, method="linear")
    ds_vars = ds_resampled[["u10", "v10", "cp", "tp"]]
    da = ds_vars.to_array(dim="variable").transpose("time", "latitude", "longitude", "variable")
    arr = da.values  # [T,32,32,4]
    if arr.size == 0:
        return np.zeros((1, grid_size * grid_size * 4), dtype=np.float32)
    return arr.reshape(arr.shape[0], -1).astype(np.float32)


def _batchify_to_torch(examples: List[dict], n_classes: int) -> Dict[str, object]:
    """
    Build a batch dict compatible with your training loop:
      - arrays stacked to torch tensors
      - keep geom/crs/context_geom/fpaths/meta_fname/name as lists
      - pad weather_pred and provide lengths
    """
    keep_list = {"continent", "crs", "geom", "context_geom", "fpaths", "meta_fname", "name", "weather_pred"}
    keys = set()
    for e in examples:
        keys |= set(e.keys())
    batch: Dict[str, object] = {}
    for k in keys:
        batch[k] = [e[k] for e in examples if k in e]

    # convert non-keep keys to torch
    for k in list(batch.keys()):
        if k not in keep_list:
            v = batch[k]
            if len(v) == 0:
                continue
            if isinstance(v[0], np.ndarray):
                batch[k] = torch.as_tensor(np.stack(v))
            else:
                batch[k] = torch.as_tensor(np.asarray(v))

    # weather_pred padding
    if "weather_pred" in batch:
        seqs = [torch.as_tensor(np.asarray(a), dtype=torch.float32) for a in batch["weather_pred"]]  # type: ignore[index]
        lengths = torch.tensor([s.shape[0] for s in seqs], dtype=torch.long)
        lengths[lengths == 0] = 1
        padded = pad_sequence(seqs, batch_first=True, padding_value=0.0)
        if padded.shape[1] == 0:
            padded = torch.zeros([padded.shape[0], int(lengths.max().item()), padded.shape[-1]])
        batch["weather_pred"] = padded
        batch["lengths"] = lengths

    return batch


def _resolve_checkpoint(args) -> Path:
    base_name = f"{args.model_name}_bs_{args.batch_size}_lr_{args.base_lr}_ed_{args.emb_dim}_cd_{args.cond_dim}"
    ckpt = Path("output") / str(args.fold) / f"{base_name}_save_model" / "best.ckpt"
    if ckpt.exists():
        return ckpt

    # fallback: search
    cands = list((Path("output") / str(args.fold)).glob("*_save_model/best.ckpt"))
    if not cands:
        raise FileNotFoundError(f"Cannot find best.ckpt under output/{args.fold}/. Please pass --checkpoint.")
    cands = sorted(cands, key=lambda p: p.stat().st_mtime, reverse=True)
    logging.warning(f"Checkpoint not uniquely identified; using latest: {cands[0]}")
    return cands[0]


def _load_norms_fallback(args) -> dict:
    """
    Try to load norms from common locations; if not found, fall back to load_dataset(args).
    """
    from utils import load_dataset

    candidates = [
        Path(args.data_folder) / "norms.json",
        Path(args.data_folder) / "processed_data" / "norms.json",
        Path(args.data_folder) / "norms.pt",
        Path(args.data_folder) / "processed_data" / "norms.pt",
    ]
    for p in candidates:
        if p.exists() and p.suffix == ".json":
            with open(p, "r", encoding="utf-8") as f:
                logging.info(f"Loaded norms from {p}")
                return json.load(f)
        if p.exists() and p.suffix == ".pt":
            logging.info(f"Loaded norms from {p}")
            return torch.load(p, map_location="cpu")

    logging.warning("Norms file not found. Falling back to utils.load_dataset(args) to obtain norms (may be slow).")
    norms = get_norms(args)
    return norms


def main():
    # reuse your Hyperparameter parser
    parser = build_parser()


    parser.add_argument("--case_id", type=str, default="267-1-2018-02-02", help="e.g. 267-1-2018-02-02")
    parser.add_argument("--checkpoint", type=str, default="ckpt/best.ckpt", help="Path to best.ckpt; if None, auto-resolve from output/")
    parser.add_argument("--out_dir", type=str, default=f"output/demo/", help="Default: {data_folder}/gff/demo_{case_id}/")
    parser.add_argument("--weather_csv", type=str, default=r"data\gff\rois\pred_weather_267-1-2018-02-02.csv", help="If provided, read weather_pred from exported CSV (base64).")
    parser.add_argument("--use_weather_nc", default= False,action="store_true", help="If set, ignore --weather_csv and read pred_weather.nc directly.")
    parser.add_argument("--grid_size", type=int, default=32, help="weather interp grid size (must match training)")
    args = parser.parse_args()
    _defaulted_paths(args)

    data_folder = Path(args.data_folder)
    rois_dir = data_folder / "rois"

    out_dir = Path(args.out_dir) if args.out_dir else (data_folder / "gff" / f"demo_{args.case_id}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # meta + tiles
    meta_path = _find_case_meta(rois_dir, args.case_id)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    visit_tiles_path = meta_path.parent / meta["visit_tiles"]
    visit_tiles = gpd.read_file(visit_tiles_path, engine="pyogrio", use_arrow=True)
    visit_tiles_4326 = visit_tiles.to_crs("EPSG:4326")
    n_tiles = len(visit_tiles)
    logging.info(f"Case {args.case_id}: tiles={n_tiles}")

    args.cache_context_in_ram = True
    args.cache_local_in_ram = True

    # paths
    floodmap_path = rois_dir / meta["floodmap"]
    if not floodmap_path.exists():
        raise FileNotFoundError(f"Floodmap tif not found: {floodmap_path}")

    # output predicted tif
    pred_tif_path = out_dir / f"{Path(meta['floodmap']).stem}_PRED_{args.case_id}.tif"
    with rasterio.open(floodmap_path) as src:
        profile = src.profile
    if not pred_tif_path.exists():
        with rasterio.open(pred_tif_path, "w", **profile) as dst:
            pass
    logging.info(f"Prediction GeoTIFF: {pred_tif_path}")

    # load norms + model + ckpt
    norms = _load_norms_fallback(args)
    model = Model(args, norms).to(device)

    ckpt_path = Path(args.checkpoint) if args.checkpoint else _resolve_checkpoint(args)
    logging.info(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # optional weather source
    weather_from_csv: Optional[WeatherPredCSV] = None
    ds_weather = None
    if args.use_weather_nc:
        import xarray as xr
        pred_nc = data_folder / "pred_weather.nc"
        if not pred_nc.exists():
            raise FileNotFoundError(f"pred_weather.nc not found: {pred_nc}")
        ds_weather = xr.open_dataset(pred_nc)
        logging.info("weather_pred source: pred_weather.nc")
    else:
        if args.weather_csv:
            csv_path = Path(args.weather_csv)
        else:
            csv_path = data_folder / "rois" / f"pred_weather_{args.case_id}.csv"
        if csv_path.exists():
            weather_from_csv = WeatherPredCSV(csv_path)
            logging.info(f"weather_pred source: CSV {csv_path}")
        else:
            import xarray as xr
            pred_nc = data_folder / "pred_weather.nc"
            if not pred_nc.exists():
                raise FileNotFoundError(f"No weather_csv and pred_weather.nc not found: {pred_nc}")
            ds_weather = xr.open_dataset(pred_nc)
            logging.warning("weather CSV not found; falling back to pred_weather.nc (may be slower).")

    # case-level shared rasters (opened once)
    targ_tif = utils.tif_data_ram(floodmap_path)

    # Weather time window used by ERA5/GloFAS extraction
    future_name = constants.KUROSIWO_S1_NAMES[-1]
    weather_end = pd.to_datetime(meta[f"{future_name}_date"].rstrip("Z")).to_pydatetime()
    weather_start = weather_end - pd.Timedelta(days=(args.weather_window - 1)).to_pytimedelta()

    # open modality rasters/datasets (like dataloader.load_group_data)
    fpaths: Dict[str, Path] = {"floodmap": floodmap_path}

    era5_land_tif = era5_tif = hydro_tif = dem_context_tif = dem_local_tif = hand_tif = s1_tif = None
    glofas_ds = None
    glofas_lon_lo = glofas_lon_hi = None
    start_incl_first = None
    hydroatlas_band_idxs = None
    dem_nodata = None
    era5_land_day_strs = era5_day_strs = None
    era5_land_band_idxs = era5_band_idxs = None

    if "era5_land" in args.data_sources:
        fp = floodmap_path.with_name(floodmap_path.stem + "-era5-land.tif")
        era5_land_day_strs, era5_land_band_idxs = data_sources._era5_exported_band_idxs(
            fp, weather_start, weather_end, tuple(args.era5_land_keys)
        )
        era5_land_tif = utils.tif_data_ram(fp)
        fpaths["era5_land"] = fp

    if "era5" in args.data_sources:
        fp = floodmap_path.with_name(floodmap_path.stem + "-era5.tif")
        era5_day_strs, era5_band_idxs = data_sources._era5_exported_band_idxs(
            fp, weather_start, weather_end, tuple(args.era5_keys)
        )
        era5_tif = utils.tif_data_ram(fp)
        fpaths["era5"] = fp

    if "glofas" in args.data_sources:
        d_str = weather_end.strftime("%Y-%m-%d")
        fp = rois_dir / f"{meta['key']}_{d_str}.nc"
        glofas_ds = utils.nc_data_ram(fp)
        glofas_lon_lo, glofas_lon_hi = glofas_ds.longitude.min().item(), glofas_ds.longitude.max().item()
        from datetime import timedelta
        start_incl_first = weather_start - timedelta(days=1)
        fpaths["glofas"] = fp

    if "hydroatlas_basin" in args.data_sources:
        fp = floodmap_path.with_name(floodmap_path.stem + "-hydroatlas.tif")
        hydro_tif = utils.tif_data_ram(fp)
        # lazy band idxs
        with rasterio.open(fp) as tif:
            hydroatlas_band_idxs = tuple([1 + tif.descriptions.index(k) for k in args.hydroatlas_keys])
        fpaths["hydroatlas_basin"] = fp

    if "dem_context" in args.data_sources:
        fp = floodmap_path.with_name(floodmap_path.stem + "-dem-context.tif")
        dem_context_tif = utils.tif_data_ram(fp)
        with rasterio.open(fp) as tif:
            dem_nodata = tif.nodata
        fpaths["dem_context"] = fp

    if "dem_local" in args.data_sources:
        fp = floodmap_path.with_name(floodmap_path.stem + "-dem-local.tif")
        dem_local_tif = utils.tif_data_ram(fp)
        fpaths["dem_local"] = fp

    if "hand" in args.data_sources:
        fp = floodmap_path.with_name(floodmap_path.stem + "-hand.tif")
        hand_tif = utils.tif_data_ram(fp)
        fpaths["hand"] = fp

    if "s1" in args.data_sources:
        s1_stem = data_sources.get_s1_stem_from_meta(meta)
        fp = rois_dir / f"{s1_stem}-s1.tif"
        s1_tif = utils.tif_data_ram(fp)
        fpaths["s1"] = fp

    # resolution choice (same logic as precompute loader)
    if args.double_res_context and not args.half_extent_context:
        context_res = (constants.CONTEXT_RESOLUTION * 2,) * 2
    elif (not args.double_res_context) and args.half_extent_context:
        context_res = (constants.CONTEXT_RESOLUTION // 2,) * 2
    else:
        context_res = (constants.CONTEXT_RESOLUTION,) * 2

    # ----- Inference loop -----
    batch_size = int(args.batch_size)
    total_infer_time = 0.0
    total_samples = 0

    with rasterio.open(pred_tif_path, "r+") as out_tif:
        for start in range(0, n_tiles, batch_size):
            end = min(start + batch_size, n_tiles)
            examples = []

            for tile_idx in range(start, end):
                geom = visit_tiles.geometry.iloc[tile_idx]
                geom_4326 = visit_tiles_4326.geometry.iloc[tile_idx]
                context_geom = _mk_context_geom(args, geom_4326)

                # target tile (bands,H,W) => int64, flatten classes
                targ_idx = utils._get_tile_uncached(targ_tif, bounds=geom.bounds, align=True).astype(np.int64)
                targ_idx = utils.flatten_classes(targ_idx, args.n_classes)

                # weather_pred
                if weather_from_csv is not None:
                    weather_pred = weather_from_csv.get(tile_idx)
                else:
                    weather_pred = _load_weather_pred_single_from_nc(ds_weather, meta, geom_4326, grid_size=args.grid_size)

                # build sample dict
                sample: Dict[str, object] = {
                    "floodmap": targ_idx,
                    "continent": int(str(meta.get("HYBAS_ID", meta.get("HYBAS_ID_4")))[0]),
                    "crs": visit_tiles.crs,
                    "geom": geom,
                    "context_geom": context_geom,
                    "name": f"{args.case_id}",
                    "weather_pred": weather_pred,
                    "s1_lead_days": (pd.to_datetime(meta["post_date"]) - pd.to_datetime(meta["pre1_date"])).days,
                    "meta_fname": meta_path.name,
                    "fpaths": fpaths,
                }

                # load each modality
                if "era5_land" in args.data_sources:
                    data = data_sources.load_exported_era5(
                        era5_land_tif, era5_land_day_strs, era5_land_band_idxs,
                        context_geom, context_res,
                        keys=args.era5_land_keys,
                        cache_in_ram=True,
                    )
                    sample["era5_land"] = np.array(data, dtype=np.float32)

                if "era5" in args.data_sources:
                    data = data_sources.load_exported_era5(
                        era5_tif, era5_day_strs, era5_band_idxs,
                        context_geom, context_res,
                        keys=args.era5_keys,
                        cache_in_ram=True,
                    )
                    sample["era5"] = np.array(data, dtype=np.float32)

                if "glofas" in args.data_sources:
                    data = data_sources.load_glofas(
                        glofas_ds, glofas_lon_lo, glofas_lon_hi, start_incl_first,
                        context_geom, context_res,
                        weather_end,
                        bands=args.glofas_keys,
                        cache_in_ram=True,
                    )
                    sample["glofas"] = np.array(data, dtype=np.float32)

                if "hydroatlas_basin" in args.data_sources:
                    data = data_sources.load_pregenerated_raster(
                        hydro_tif, context_geom, context_res, hydroatlas_band_idxs, args.cache_context_in_ram
                    )
                    sample["hydroatlas_basin"] = np.array(data, dtype=np.float32)

                if "dem_context" in args.data_sources:
                    data = data_sources.load_pregenerated_raster(
                        dem_context_tif, context_geom, context_res, (1,), args.cache_context_in_ram
                    )
                    nan_mask = (data == dem_nodata)
                    data = np.array(data, dtype=np.float32)
                    data[nan_mask] = np.nan
                    sample["dem_context"] = data

                if "dem_local" in args.data_sources:
                    data = utils._get_tile_uncached(dem_local_tif, bounds=geom.bounds, align=True)
                    sample["dem_local"] = np.array(data, dtype=np.float32)

                if "hand" in args.data_sources:
                    data = utils._get_tile_uncached(hand_tif, bounds=geom.bounds, align=True)
                    sample["hand"] = np.array(data, dtype=np.float32)

                if "s1" in args.data_sources:
                    data = utils._get_tile_uncached(s1_tif, bounds=geom.bounds, align=True)
                    sample["s1"] = np.array(data, dtype=np.float32)

                examples.append(sample)

            batch = _batchify_to_torch(examples, args.n_classes)

            # move tensors to device (keep lists as-is)
            batch_dev = {}
            for k, v in batch.items():
                if torch.is_tensor(v):
                    batch_dev[k] = v.to(device)
                else:
                    batch_dev[k] = v

            # forward
            with torch.no_grad():
                t0 = time.time()
                # IMPORTANT: your train/eval pattern is model(example) then pop floodmap later
                pred_logits = model({k: v for k, v in batch_dev.items() if k != "floodmap"})
                t1 = time.time()

            infer_time = (t1 - t0)
            total_infer_time += infer_time
            total_samples += (end - start)

            pred_cls = pred_logits.argmax(dim=1).detach().cpu().numpy()  # [B,H,W]

            # write each tile to output GeoTIFF (same as train.py eval())
            for i in range(end - start):
                geom = examples[i]["geom"]
                window = utils.shapely_bounds_to_rasterio_window(geom.bounds, out_tif.transform)
                out_tif.write(pred_cls[i][None].astype(np.int16), window=window)

            logging.info(f"Infer tiles [{start}:{end}] done. batch_time={infer_time:.3f}s")

    # ----- Metrics (single-case) -----
    extra_processing = utils.processing_blockout_fnc(rois_dir, block="worldcover-water")

    f1 = MulticlassF1Score(args.n_classes, average="none", ignore_index=-100).to(device)
    prec = MulticlassPrecision(args.n_classes, average="none", ignore_index=-100).to(device)
    rec = MulticlassRecall(args.n_classes, average="none", ignore_index=-100).to(device)
    cm = MulticlassConfusionMatrix(args.n_classes, ignore_index=-100, normalize="true").to(device)

    with rasterio.open(pred_tif_path) as pred_tif, rasterio.open(floodmap_path) as gt_tif:
        for tile_idx in range(n_tiles):
            geom = visit_tiles.geometry.iloc[tile_idx]
            window = utils.shapely_bounds_to_rasterio_window(geom.bounds, pred_tif.transform)

            pred_tile = torch.as_tensor(pred_tif.read(window=window)).to(device)  # [1,H,W]
            targ_tile = torch.as_tensor(gt_tif.read(window=window)).to(device)    # [1,H,W]
            # apply the same evaluation-time processing
            pred_tile, targ_tile = extra_processing(args.n_classes, pred_tile, targ_tile, Path(meta["floodmap"]), window)

            # metrics expect [B,C,H,W] logits normally, but torchmetrics supports class indices for multiclass when preds are int
            # Here pred_tile is [1,H,W] already class index raster
            pred_idx = pred_tile.squeeze(0).long()  # [H,W]
            targ_idx = targ_tile.squeeze(0).long()  # [H,W]
            IGNORE = -100
            C = int(args.n_classes)

            pred_idx = pred_tile.squeeze(0).long()  # [H,W]
            targ_idx = targ_tile.squeeze(0).long()  # [H,W]

            # 1) 若GT tif有显式 nodata，先映射到 IGNORE
            gt_nodata = gt_tif.nodata
            if gt_nodata is not None:
                targ_idx = torch.where(targ_idx == int(gt_nodata), torch.tensor(IGNORE, device=device), targ_idx)

            # 2) 把所有不在 [0, C-1] 的GT值都当作 ignore
            invalid_t = (targ_idx < 0) | (targ_idx >= C)
            targ_idx = torch.where(invalid_t, torch.tensor(IGNORE, device=device), targ_idx)

            # 3) preds 也必须限制在 [0, C-1]，否则也会导致 unique_mapping 变大
            pred_idx = pred_idx.clamp(0, C - 1)
            f1.update(pred_idx, targ_idx)
            prec.update(pred_idx, targ_idx)
            rec.update(pred_idx, targ_idx)
            cm.update(pred_idx, targ_idx)

    f1_v = f1.compute().detach().cpu().numpy().tolist()
    p_v = prec.compute().detach().cpu().numpy().tolist()
    r_v = rec.compute().detach().cpu().numpy().tolist()
    cm_v = cm.compute().detach().cpu().numpy()

    metrics_out = {
        "case_id": args.case_id,
        "tiles": int(n_tiles),
        "avg_infer_time_per_tile_sec": float(total_infer_time / max(total_samples, 1)),
        "f1_per_class": f1_v,
        "precision_per_class": p_v,
        "recall_per_class": r_v,
    }
    metrics_json = out_dir / f"metrics_{args.case_id}.json"
    with open(metrics_json, "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=2)
    logging.info(f"Saved metrics: {metrics_json}")
    logging.info(f"F1 per class: {f1_v}")
    logging.info(f"Precision per class: {p_v}")
    logging.info(f"Recall per class: {r_v}")

    # save confusion matrix plot
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=(7, 5))
    ax.imshow(cm_v)
    ax.set_title(f"Confusion Matrix (normalized) - {args.case_id}")
    ax.set_xlabel("Pred")
    ax.set_ylabel("GT")
    fig.tight_layout()
    cm_png = out_dir / f"cm_{args.case_id}.png"
    fig.savefig(cm_png, dpi=200)
    plt.close(fig)
    logging.info(f"Saved CM figure: {cm_png}")

    # ----- Visualization (target/pred flood map) -----
    try:
        # Use your helper (best-effort)
        utils.plot_flood_map(utils.tif_data_ram(floodmap_path), title="Ground Truth Flood Areas",
                             save_path=out_dir / f"GT_{args.case_id}.png")
        utils.plot_flood_map(utils.tif_data_ram(pred_tif_path), title="Predicted Flood Areas",
                             save_path=out_dir / f"PRED_{args.case_id}.png")
        logging.info("Saved flood map PNGs (GT & PRED).")
    except Exception as e:
        logging.warning(f"plot_flood_map failed: {e}. You can still open the GeoTIFF: {pred_tif_path}")

    logging.info(f"Demo completed. Outputs in: {out_dir}")


if __name__ == "__main__":
    main()
