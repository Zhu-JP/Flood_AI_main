import datetime
import json
import os
import random
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import geopandas
import numpy as np
import pandas as pd
import rasterio
import shapely
import torch
import xarray as xr
from geopy.extra.rate_limiter import RateLimiter
from geopy.geocoders import Nominatim
from shapely.geometry import Polygon
from torch.nn.utils.rnn import pad_sequence

import constants
import data_sources
import pickle
import utils

# Optional reverse geocoding (slow; consider disabling in streaming mode)
geolocator = Nominatim(user_agent="flood_loader_geocoding")
reverse = RateLimiter(geolocator.reverse, min_delay_seconds=1)


def extract_address_info(location):
    """Extract (country, city) from geopy location."""
    if not location:
        return None, None
    address = location.raw.get("address", {})
    country = address.get("country", "")
    city_keys = [
        "city",
        "town",
        "village",
        "municipality",
        "county",
        "state_district",
        "region",
        "state",
    ]
    city = next((address[key] for key in city_keys if key in address), "")
    return country, city


class FloodForecastDataset_random(object):
    """Original precompute dataset.

    Builds and serializes grouped batches to disk, then loads them for training.
    """

    def __init__(
        self,
        folder: Path,
        args,
        meta_fnames,
        label_sources: List[str] | None = None,
        state: str = "train",
    ):
        self.folder = folder
        self.args = args
        self.state = state
        self.batch_size = args.batch_size
        self.coast_buffer = args.coast_buffer
        self.save_data_path = Path(args.save_data_path)
        self.save_batch_data_path = Path(args.save_batch_data_path)
        self.floodmap_path = self.folder / "rois"
        self.all_meta_fnames = meta_fnames
        self.label_sources = label_sources
        self.ds = xr.open_dataset(Path(args.data_folder) / "pred_weather.nc")

        self.metas, self.metas_map, self.tiles, self.num_sample, self.tiles_idx, self.name_map = (
            {},
            {},
            {},
            {},
            {},
            {},
        )
        for partition, fnames in self.all_meta_fnames.items():
            self.metas[partition], self.metas_map[partition] = self.load_tile_metas(fnames)
            (
                self.tiles[partition],
                self.tiles_idx[partition],
                self.num_sample[partition],
                self.name_map[partition],
            ) = self.load_tile_geoms(partition)
        self.meta_fnames = {
            partition: list(self.tiles[partition].keys()) for partition in self.all_meta_fnames.keys()
        }
        self.hydroatlas_band_idxs = None  # lazy
        self.dem_nodata = None
        self.num_batch = 0
        for _, num_sample in self.num_sample.items():
            self.num_batch += (
                num_sample // self.batch_size if num_sample % self.batch_size == 0 else (num_sample // self.batch_size) + 1
            )
        self.as_list = [
            "continent",
            "crs",
            "geom",
            "context_geom",
            "fpaths",
            "meta_fname",
            "name",
            "weather_pred",
        ]
        self.modal_list = [
            "era5_land",
            "era5",
            "glofas",
            "hydroatlas_basin",
            "dem_local",
            "hand",
            "s1",
        ]

    def mk_context_geom(self, geom: shapely.Geometry):
        degrees = constants.CONTEXT_DEGREES / 2 if self.args.half_extent_context else constants.CONTEXT_DEGREES
        w = h = degrees
        lon, lat = shapely.get_coordinates(geom.centroid)[0]
        lonlo, latlo = lon - w / 2, lat + h / 2
        lonhi, lathi = lon + w / 2, lat - h / 2
        return shapely.box(lonlo, latlo, lonhi, lathi)

    def load_tile_metas(self, meta_fnames):
        metas = []
        metas_map = {}
        for meta_fname in meta_fnames:
            meta_fpath = self.floodmap_path / meta_fname
            if meta_fpath.exists():
                with open(meta_fpath) as f:
                    meta = json.load(f)
                    floodmap_path = self.floodmap_path / meta["floodmap"]
                    fpath = floodmap_path.with_name(floodmap_path.stem + "-era5-land.tif")
                    if not fpath.exists():
                        continue
                if self.label_sources is None or meta["type"] in self.label_sources:
                    meta["meta_fname"] = meta_fname
                    metas.append(meta)
                    metas_map[meta_fname] = meta
        return metas, metas_map

    def get_geoms_name(self, geom):
        try:
            centroid = geom.centroid
            longitude = centroid.x
            latitude = centroid.y
            location = reverse((latitude, longitude), exactly_one=True, language="en")
            country, city = extract_address_info(location)
            if city and country:
                name = f"{city}, {country}"
            elif country:
                name = country
            else:
                name = "Unknown Area"
        except Exception:
            name = "Unknown Area"
            (latitude, longitude) = (None, None)
        return name, latitude, longitude

    def load_weather_pred(self, meta, geoms_4326):
        pre_date = pd.to_datetime(meta["pre1_date"]).replace(tzinfo=None)
        post_date = pd.to_datetime(meta["post_date"]).replace(tzinfo=None)
        ds_subset = self.ds.sel(time=slice(pre_date, post_date))

        def adjust_longitude(poly):
            coords = list(poly.exterior.coords)
            adjusted = []
            for x, y in coords:
                if x < 0:
                    x += 360
                adjusted.append((x, y))
            return Polygon(adjusted)

        result_list = []
        for geom in geoms_4326:
            geom_adjusted = adjust_longitude(geom)
            minx, miny, maxx, maxy = geom_adjusted.bounds
            ds_subset = self.ds.sel(time=slice(pre_date, post_date))
            ds_window = ds_subset.sel(longitude=slice(minx, maxx), latitude=slice(miny, maxy))
            if len(ds_window.longitude) == 0 or len(ds_window.latitude) == 0:
                centroid = geom_adjusted.centroid
                orog_at_point = ds_subset[["u10", "v10", "cp", "tp"]].sel(  # type: ignore[attr-defined]
                    longitude=centroid.x, latitude=centroid.y, method="nearest"
                )
                arr = orog_at_point.to_array().values.T
                arr_full = np.tile(arr[:, np.newaxis, np.newaxis, :], (1, 32, 32, 1))
                if len(arr) == 0:
                    result_list.append(np.zeros((1, 32 * 32 * 4)))
                else:
                    result_list.append(arr_full.reshape(arr.shape[0], -1))
            else:
                new_lon = np.linspace(minx, maxx, 32)
                new_lat = np.linspace(miny, maxy, 32)
                ds_resampled = ds_window.interp(longitude=new_lon, latitude=new_lat, method="linear")
                ds_vars = ds_resampled[["u10", "v10", "cp", "tp"]]
                da = ds_vars.to_array(dim="variable")
                da_ordered = da.transpose("time", "latitude", "longitude", "variable")
                arr = da_ordered.values.reshape(len(ds_resampled.time), -1)
                if len(arr) == 0:
                    result_list.append(np.zeros((1, 32, 32, 4)))
                else:
                    result_list.append(arr)
        return result_list

    def load_tile_geoms(self, partition):
        metas_map = self.metas_map[partition]
        tiles, tiles_idx = {}, {}
        num_sample = 0
        data_path = self.folder / f"{partition}_name_weather_pred.pkl"
        if os.path.exists(data_path):
            with open(data_path, "rb") as f:
                data_dict = pickle.load(f)  # type: ignore[name-defined]
        else:
            data_dict = {}
        name_map = {}
        for meta_fname, meta in metas_map.items():
            p = self.floodmap_path / meta["visit_tiles"]
            visit_tiles = geopandas.read_file(p, use_arrow=True, engine="pyogrio")
            geoms = list(visit_tiles.geometry)
            geoms_4326 = list(visit_tiles.to_crs("EPSG:4326").geometry)
            context_geoms = [self.mk_context_geom(geom) for geom in geoms_4326]
            s1_lead_days = self.get_s1_lead_days(meta)
            if os.path.exists(data_path):
                name, la, lo = data_dict[meta_fname]["name"]
                weather_pred = data_dict[meta_fname]["weather_pred"]
                data_dict[meta_fname] = {"name": (name, la, lo), "weather_pred": weather_pred}
            else:
                name, la, lo = self.get_geoms_name(geoms_4326[0])
                weather_pred = self.load_weather_pred(meta, geoms_4326)
                data_dict[meta_fname] = {"name": (name, la, lo), "weather_pred": weather_pred}
            name_map[Path(meta["floodmap"])] = (name, la, lo, s1_lead_days)
            location_names = [name] * len(geoms)
            crs_parallel = [visit_tiles.crs] * len(geoms)
            meta_parallel = [meta] * len(geoms)
            pairs = list(zip(meta_parallel, crs_parallel, geoms, context_geoms, location_names, weather_pred))
            tiles[meta_fname] = pairs
            tiles_idx[meta_fname] = list(range(len(pairs)))
            num_sample += len(pairs)
        if not os.path.exists(data_path):
            with open(data_path, "wb") as f:
                pickle.dump(data_dict, f, protocol=pickle.HIGHEST_PROTOCOL)  # type: ignore[name-defined]
        return tiles, tiles_idx, num_sample, name_map

    def get_s1_lead_days(self, meta):
        pre1_date = datetime.datetime.fromisoformat(meta["pre1_date"])
        post_date = datetime.datetime.fromisoformat(meta["post_date"])
        return (post_date - pre1_date).days

    def load_group_data(self, group_tiles, partition):
        tiles = self.tiles[partition]
        group = []
        for meta_fnames, tiles_idx in group_tiles.items():
            if len(tiles_idx) == 0: continue
            meta, _, _, _, _, _ = tiles[meta_fnames][tiles_idx[0]]
            floodmap_path = self.floodmap_path / meta["floodmap"]
            path = self.save_data_path / meta["floodmap"]
            # Weather data
            future_name = constants.KUROSIWO_S1_NAMES[-1]
            weather_end = datetime.datetime.fromisoformat(meta[f"{future_name}_date"].rstrip("Z"))
            weather_start = weather_end - datetime.timedelta(days=(self.args.weather_window - 1))
            s1_lead_days = self.get_s1_lead_days(meta)
            targ = utils.tif_data_ram(floodmap_path)
            fpaths = {"floodmap": floodmap_path}
            if "era5_land" in self.args.data_sources:
                fpath = floodmap_path.with_name(floodmap_path.stem + "-era5-land.tif")
                era5_land_day_strs, era5_land_band_idxs = data_sources._era5_exported_band_idxs(fpath, weather_start,
                                                                                                weather_end, tuple(
                        self.args.era5_land_keys))
                era5_land_tif = utils.tif_data_ram(fpath)
                fpaths["era5_land"] = fpath
            if "era5" in self.args.data_sources:
                fpath = floodmap_path.with_name(floodmap_path.stem + "-era5.tif")
                era5_day_strs, era5_band_idxs = data_sources._era5_exported_band_idxs(fpath, weather_start, weather_end,
                                                                                      tuple(self.args.era5_keys))
                era5_tif = utils.tif_data_ram(fpath)
                fpaths["era5"] = fpath
            if "glofas" in self.args.data_sources:
                d_str = weather_end.strftime("%Y-%m-%d")
                fpath = self.floodmap_path / f"{meta['key']}_{d_str}.nc"
                glofas_ds = utils.nc_data_ram(fpath)
                glofas_lon_lo, glofas_lon_hi = glofas_ds.longitude.min().item(), glofas_ds.longitude.max().item()
                start_incl_first = weather_start - datetime.timedelta(days=1)
                fpaths["glofas"] = fpath
            if "hydroatlas_basin" in self.args.data_sources:
                fpath = floodmap_path.with_name(floodmap_path.stem + "-hydroatlas.tif")
                if self.hydroatlas_band_idxs is None:
                    with rasterio.open(fpath) as tif:
                        # NOTE: only works because the band idxs are identical across hydroatlas rasters.
                        self.hydroatlas_band_idxs = tuple(
                            [1 + tif.descriptions.index(k) for k in self.args.hydroatlas_keys]
                        )
                hydro_tif = utils.tif_data_ram(fpath)
                fpaths["hydroatlas_basin"] = fpath
            if "dem_context" in self.args.data_sources:
                fpath = floodmap_path.with_name(floodmap_path.stem + "-dem-context.tif")
                dem_context_tif = utils.tif_data_ram(fpath)
                fpaths["dem_context"] = fpath
                if self.dem_nodata is None:
                    with rasterio.open(fpath) as tif:
                        self.dem_nodata = tif.nodata
            if "dem_local" in self.args.data_sources:
                fpath = floodmap_path.with_name(floodmap_path.stem + "-dem-local.tif")
                dem_local_tif = utils.tif_data_ram(fpath)
                fpaths["dem_local"] = fpath
            if "hand" in self.args.data_sources:
                fpath = floodmap_path.with_name(floodmap_path.stem + "-hand.tif")
                hand_tif = utils.tif_data_ram(fpath)
                fpaths["hand"] = fpath
            if "s1" in self.args.data_sources:
                s1_stem = utils.get_s1_stem_from_meta(meta)
                s1_path = self.floodmap_path / f"{s1_stem}-s1.tif"
                s1_tif = utils.tif_data_ram(s1_path)
                fpaths["s1"] = s1_path

            for idx in tiles_idx:
                meta, crs, geom, context_geom, name, weather_pred = tiles[meta_fnames][idx]
                hybas_key = "HYBAS_ID" if "HYBAS_ID" in meta else "HYBAS_ID_4"
                continent = int(str(meta[hybas_key])[0])
                if self.args.double_res_context and not self.args.half_extent_context:
                    context_res = (constants.CONTEXT_RESOLUTION * 2,) * 2
                elif not self.args.double_res_context and self.args.half_extent_context:
                    context_res = (constants.CONTEXT_RESOLUTION // 2,) * 2
                else:
                    context_res = (constants.CONTEXT_RESOLUTION,) * 2

                targ_idx = utils._get_tile_uncached(targ, bounds=geom.bounds, align=True)
                targ_idx = targ_idx.astype(np.int64)
                targ_idx = utils.flatten_classes(targ_idx, self.args.n_classes)
                result = {}
                result["floodmap"] = targ_idx
                result["continent"] = continent
                result["crs"] = crs
                result["geom"] = geom
                result["name"] = name
                result["weather_pred"] = weather_pred
                result["context_geom"] = context_geom
                result["s1_lead_days"] = s1_lead_days
                result["meta_fname"] = meta['meta_fname']
                result['fpaths'] = fpaths
                if "era5_land" in self.args.data_sources:
                    data = data_sources.load_exported_era5(era5_land_tif, era5_land_day_strs, era5_land_band_idxs,
                                                           context_geom, context_res,
                                                           keys=self.args.era5_land_keys,
                                                           cache_in_ram=self.args.cache_context_in_ram)
                    data = np.array(data, dtype=np.float32)
                    result["era5_land"] = data

                if "era5" in self.args.data_sources:
                    data = data_sources.load_exported_era5(era5_tif, era5_day_strs, era5_band_idxs, context_geom,
                                                           context_res,
                                                           keys=self.args.era5_keys,
                                                           cache_in_ram=self.args.cache_context_in_ram)
                    data = np.array(data, dtype=np.float32)
                    result["era5"] = data

                if "glofas" in self.args.data_sources:
                    data = data_sources.load_glofas(glofas_ds, glofas_lon_lo, glofas_lon_hi, start_incl_first,
                                                    context_geom, context_res, weather_end, bands=self.args.glofas_keys,
                                                    cache_in_ram=self.args.cache_context_in_ram)
                    data = np.array(data, dtype=np.float32)
                    result["glofas"] = data

                if "hydroatlas_basin" in self.args.data_sources:
                    data = data_sources.load_pregenerated_raster(hydro_tif, context_geom, context_res,
                                                                 self.hydroatlas_band_idxs,
                                                                 self.args.cache_context_in_ram)
                    data = np.array(data, dtype=np.float32)
                    result["hydroatlas_basin"] = data

                if "dem_context" in self.args.data_sources:
                    data = data_sources.load_pregenerated_raster(dem_context_tif, context_geom, context_res, (1,),
                                                                 self.args.cache_context_in_ram)
                    nan_mask = data == self.dem_nodata
                    data = np.array(data, dtype=np.float32)
                    data[nan_mask] = np.nan
                    result["dem_context"] = data

                if "dem_local" in self.args.data_sources:
                    data = utils._get_tile_uncached(dem_local_tif, bounds=geom.bounds, align=True)
                    data = np.array(data, dtype=np.float32)
                    result["dem_local"] = data

                if "hand" in self.args.data_sources:
                    data = utils._get_tile_uncached(hand_tif, bounds=geom.bounds, align=True)
                    data = np.array(data, dtype=np.float32)
                    result["hand"] = data

                if "s1" in self.args.data_sources:
                    data = utils._get_tile_uncached(s1_tif, bounds=geom.bounds, align=True)
                    data = np.array(data, dtype=np.float32)
                    result["s1"] = data
                group.append(result)

        return group

    def get_group_tiles(self, partition, num_group_sample, num_sample, tiles):
        group_tiles = {}
        nt_sum = 0
        mate_fname_list = list(self.tiles_idx[partition].keys())
        random.shuffle(mate_fname_list)
        for mate_fname in mate_fname_list:
            tiles_idx_list = self.tiles_idx[partition][mate_fname]
            if nt_sum >= num_group_sample: break
            nt = min(int((len(tiles[mate_fname]) / num_sample) * num_group_sample) + 1, len(tiles_idx_list))
            if nt + nt_sum > num_group_sample:
                nt = num_group_sample - nt_sum
            if nt <= 0: continue
            _idx = random.sample(tiles_idx_list, nt)
            self.tiles_idx[partition][mate_fname] = [item for item in tiles_idx_list if item not in _idx]
            group_tiles[mate_fname] = _idx
            nt_sum += nt
        return group_tiles

    def get_batch_data(self, example):
        result_keys = ['floodmap', 'fpaths', 'continent', 'crs', 'geom', 'context_geom', 'name', 'weather_pred',
                       's1_lead_days', 'meta_fname',
                       'era5_land', 'era5', 'glofas', 'hydroatlas_basin', 'dem_context', 'dem_local', 'hand', 's1']

        result = {k: [] for k in result_keys}
        for data in example:
            for key in result_keys:
                result[key].append(data[key])
        return result

    def example_to_torch(self, example):
        example_copy = example.copy()
        for key, data in example_copy.items():
            if key not in self.as_list:
                example[key] = [torch.as_tensor(np.asarray(value)) for value in data]
                example[key] = torch.stack(example[key])
            if key == 'weather_pred':
                tensors = [torch.FloatTensor(arr) for arr in data]

                # 获取原始长度并填充
                lengths = torch.tensor([t.shape[0] for t in tensors])
                lengths[lengths == 0] = 1
                padded_sequences = pad_sequence(
                    tensors,
                    batch_first=True,
                    padding_value=0.0  # 用0填充
                )
                if padded_sequences.shape[1] == 0:
                    padded_sequences = torch.zeros(
                        [padded_sequences.shape[0], len(lengths), padded_sequences.shape[-1]])
                example[key] = padded_sequences
                example['lengths'] = lengths
        return example

    def group_tiles_complete(self, group, group_tiles, tiles):
        tiles_idx, tiles_name = [], []
        for k, v in group_tiles.items():
            tiles_idx += v
            tiles_name += [k] * len(v)
        for i in range(len(group)):
            meta, crs, geom, context_geom, name, weather_pred = tiles[tiles_name[i]][tiles_idx[i]]
            group[i]['name'] = name
            group[i]['weather_pred'] = weather_pred
        return group

    def get_iterator(self):
        self.current_ind = 0

        def _wrapper():
            for partition, tiles in self.tiles.items():
                self.current_ind = 0
                num_sample = self.num_sample[partition]
                num_batch = num_sample // self.batch_size if num_sample % self.batch_size == 0 else (
                                                                                                                num_sample // self.batch_size) + 1
                num_group = num_batch // self.args.num_group_batch if num_batch % self.args.num_group_batch == 0 else (
                                                                                                                                  num_batch // self.args.num_group_batch) + 1

                while self.current_ind < num_group:
                    path = self.save_batch_data_path / f"{partition[:-4]}_group_{self.current_ind}.pkl"
                    idx_path = self.save_batch_data_path / f"{partition[:-4]}_group_tiles_idx_{self.current_ind}.pkl"
                    num_group_sample = min(num_sample, self.args.num_group_batch * self.batch_size)
                    if path.exists():
                        with open(path, 'rb') as f:
                            group = pickle.load(f)
                        with open(idx_path, 'rb') as f:
                            group_tiles = pickle.load(f)
                        num_group_batch = len(group) // self.batch_size if len(group) % self.batch_size == 0 else (
                                                                                                                              len(group) // self.batch_size) + 1
                        for mate_fname, tiles_idx_list in group_tiles.items():
                            self.tiles_idx[partition][mate_fname] = [item for item in
                                                                     self.tiles_idx[partition][mate_fname]
                                                                     if item not in tiles_idx_list]
                        if 'name' not in group[0].keys():
                            group = self.group_tiles_complete(group, group_tiles, tiles)

                    else:
                        if self.current_ind == num_group - 1:
                            group_tiles = self.tiles_idx[partition]
                            num_group_batch = num_batch - (num_group - 1) * self.args.num_group_batch
                        else:
                            group_tiles = self.get_group_tiles(partition, num_group_sample, self.num_sample[partition],
                                                               tiles)
                            num_group_batch = self.args.num_group_batch
                        group = self.load_group_data(group_tiles, partition)
                        with open(path, 'wb') as f:
                            pickle.dump(group, f)
                        with open(idx_path, 'wb') as f:
                            pickle.dump(group_tiles, f)
                    group_idx = []
                    for meta_fnames, tiles_idx in group_tiles.items():
                        if len(tiles_idx) == 0: continue
                        for i in range(len(tiles_idx)):
                            group_idx.append((meta_fnames, tiles_idx[i]))
                    batch_idx = 0
                    r_idx = list(range(len(group)))
                    random.shuffle(r_idx)
                    group = [group[i] for i in r_idx]
                    group_idx = [group_idx[i] for i in r_idx]
                    while batch_idx < num_group_batch:
                        example = group[batch_idx * self.batch_size: min((batch_idx + 1) * self.batch_size, len(group))]
                        example_idx = group_idx[
                                      batch_idx * self.batch_size: min((batch_idx + 1) * self.batch_size, len(group))]
                        if len(example) == 0: break
                        example = self.get_batch_data(example)
                        example = self.example_to_torch(example)
                        yield (example)
                        batch_idx += 1
                    num_sample -= num_group_sample
                    self.current_ind += 1

        return _wrapper()


class FloodForecastDataset_streaming(object):
    """On-the-fly dataset.

    Each sample in a batch is read and processed when requested. No precompute or
    large intermediate files are saved to disk.
    """

    def __init__(
        self,
        folder: Path,
        args,
        meta_fnames,
        label_sources: List[str] | None = None,
        state: str = "train",
    ):
        self.folder = folder
        self.args = args
        self.state = state
        self.batch_size = args.batch_size
        self.floodmap_path = self.folder / "rois"
        self.all_meta_fnames = meta_fnames
        self.label_sources = label_sources

        # Optional external dataset for weather features
        self.ds_weather = xr.open_dataset("data/pred_weather.nc")

        # Partition -> metas and map
        self.metas: Dict[str, List[dict]] = {}
        self.metas_map: Dict[str, Dict[str, dict]] = {}
        self.name_map: Dict[str, Dict[Path, Tuple[str, float, float, int]]] = {}

        for partition, fnames in self.all_meta_fnames.items():
            metas, metas_map = self._load_tile_metas(fnames)
            self.metas[partition] = metas
            self.metas_map[partition] = metas_map
            self.name_map[partition] = {}

        # Caches
        self._visit_tiles_cache: Dict[str, geopandas.GeoDataFrame] = {}
        self._weather_pred_cache: Dict[str, List[np.ndarray]] = {}
        self._hydroatlas_band_idxs: Tuple[int, ...] | None = None
        self._dem_nodata: float | None = None

    # --------- helpers ---------
    def _mk_context_geom(self, geom: shapely.Geometry):
        degrees = constants.CONTEXT_DEGREES / 2 if self.args.half_extent_context else constants.CONTEXT_DEGREES
        w = h = degrees
        lon, lat = shapely.get_coordinates(geom.centroid)[0]
        lonlo, latlo = lon - w / 2, lat + h / 2
        lonhi, lathi = lon + w / 2, lat - h / 2
        return shapely.box(lonlo, latlo, lonhi, lathi)

    def _load_tile_metas(self, meta_fnames: Iterable[str]) -> Tuple[List[dict], Dict[str, dict]]:
        metas: List[dict] = []
        metas_map: Dict[str, dict] = {}
        for meta_fname in meta_fnames:
            meta_fpath = self.floodmap_path / meta_fname
            if not meta_fpath.exists():
                continue
            with open(meta_fpath) as f:
                meta = json.load(f)
            floodmap_path = self.floodmap_path / meta["floodmap"]
            fpath = floodmap_path.with_name(floodmap_path.stem + "-era5-land.tif")
            if not fpath.exists():
                continue
            if self.label_sources is None or meta["type"] in self.label_sources:
                meta["meta_fname"] = meta_fname
                metas.append(meta)
                metas_map[meta_fname] = meta
        return metas, metas_map

    def _get_visit_tiles(self, meta: dict) -> geopandas.GeoDataFrame:
        p = self.floodmap_path / meta["visit_tiles"]
        key = str(p)
        if key not in self._visit_tiles_cache:
            self._visit_tiles_cache[key] = geopandas.read_file(p, use_arrow=True, engine="pyogrio")
        return self._visit_tiles_cache[key]

    def _simple_location_name(self, geom_4326: shapely.Geometry) -> Tuple[str, float, float]:
        c = geom_4326.centroid
        lat, lon = float(c.y), float(c.x)
        # Fast fallback name; avoids reverse geocoding latency
        return f"lat{lat:.3f}_lon{lon:.3f}", lat, lon

    def _load_weather_pred_single(self, meta: dict, geom_4326: shapely.Geometry) -> np.ndarray:
        pre_date = pd.to_datetime(meta["pre1_date"]).replace(tzinfo=None)
        post_date = pd.to_datetime(meta["post_date"]).replace(tzinfo=None)
        ds_subset = self.ds_weather.sel(time=slice(pre_date, post_date))

        def adjust_longitude(poly):
            coords = list(poly.exterior.coords)
            adjusted = []
            for x, y in coords:
                if x < 0:
                    x += 360
                adjusted.append((x, y))
            return Polygon(adjusted)

        geom_adjusted = adjust_longitude(geom_4326)
        minx, miny, maxx, maxy = geom_adjusted.bounds
        ds_window = ds_subset.sel(longitude=slice(minx, maxx), latitude=slice(miny, maxy))

        if len(ds_window.longitude) == 0 or len(ds_window.latitude) == 0:
            centroid = geom_adjusted.centroid
            orog_at_point = ds_subset[["u10", "v10", "cp", "tp"]].sel(
                longitude=centroid.x, latitude=centroid.y, method="nearest"
            )
            arr = orog_at_point.to_array().values.T
            arr_full = np.tile(arr[:, np.newaxis, np.newaxis, :], (1, 32, 32, 1))
            return arr_full.reshape(arr.shape[0], -1) if len(arr) > 0 else np.zeros((1, 32 * 32 * 4))
        new_lon = np.linspace(minx, maxx, 32)
        new_lat = np.linspace(miny, maxy, 32)
        ds_resampled = ds_window.interp(longitude=new_lon, latitude=new_lat, method="linear")
        ds_vars = ds_resampled[["u10", "v10", "cp", "tp"]]
        da = ds_vars.to_array(dim="variable").transpose("time", "latitude", "longitude", "variable")
        arr = da.values.reshape(len(ds_resampled.time), -1)
        return arr if len(arr) > 0 else np.zeros((1, 32 * 32 * 4))

    def _get_s1_lead_days(self, meta: dict) -> int:
        pre1_date = datetime.datetime.fromisoformat(meta["pre1_date"])
        post_date = datetime.datetime.fromisoformat(meta["post_date"])
        return (post_date - pre1_date).days

    def _ensure_hydroatlas_band_idxs(self, fpath: Path):
        if self._hydroatlas_band_idxs is None:
            with rasterio.open(fpath) as tif:
                self._hydroatlas_band_idxs = tuple(
                    [1 + tif.descriptions.index(k) for k in self.args.hydroatlas_keys]
                )

    def _ensure_dem_nodata(self, fpath: Path):
        if self._dem_nodata is None:
            with rasterio.open(fpath) as tif:
                self._dem_nodata = tif.nodata

    # --------- sample I/O ---------
    def _load_sample(self, partition: str, meta_fname: str, tile_idx: int) -> dict:
        meta = self.metas_map[partition][meta_fname]
        vt = self._get_visit_tiles(meta)
        geom = vt.geometry.iloc[tile_idx]
        geom_4326 = vt.to_crs("EPSG:4326").geometry.iloc[tile_idx]
        context_geom = self._mk_context_geom(geom_4326)
        name, lat, lon = self._simple_location_name(geom_4326)
        s1_lead_days = self._get_s1_lead_days(meta)

        # Maintain name_map lazily (used by eval for reporting)
        self.name_map[partition][Path(meta["floodmap"])] = (name, lat, lon, s1_lead_days)

        # Prepare paths and read windows on demand
        floodmap_path = self.floodmap_path / meta["floodmap"]
        fpaths = {"floodmap": floodmap_path}

        # Weather time window
        future_name = constants.KUROSIWO_S1_NAMES[-1]
        weather_end = datetime.datetime.fromisoformat(meta[f"{future_name}_date"].rstrip("Z"))
        weather_start = weather_end - datetime.timedelta(days=(self.args.weather_window - 1))

        # Targets
        targ_tif = utils.tif_data_ram(floodmap_path)
        targ_idx = utils._get_tile_uncached(targ_tif, bounds=geom.bounds, align=True)
        targ_idx = targ_idx.astype(np.int64)
        targ_idx = utils.flatten_classes(targ_idx, self.args.n_classes)

        result: Dict[str, object] = {
            "floodmap": targ_idx,
            "continent": int(str(meta.get("HYBAS_ID", meta.get("HYBAS_ID_4")))[0]),
            "crs": vt.crs,
            "geom": geom,
            "context_geom": context_geom,
            "name": name,
            "weather_pred": self._load_weather_pred_single(meta, geom_4326),
            "s1_lead_days": s1_lead_days,
            "meta_fname": meta["meta_fname"],
            "fpaths": fpaths,
        }

        # Dynamic sources
        if "era5_land" in self.args.data_sources:
            fpath = floodmap_path.with_name(floodmap_path.stem + "-era5-land.tif")
            day_strs, band_idxs = data_sources._era5_exported_band_idxs(
                fpath, weather_start, weather_end, tuple(self.args.era5_land_keys)
            )
            era5_land_tif = utils.tif_data_ram(fpath)
            data = data_sources.load_exported_era5(
                era5_land_tif, day_strs, band_idxs, context_geom, (constants.CONTEXT_RESOLUTION,) * 2, self.args.era5_land_keys, self.args.cache_context_in_ram
            )
            result["era5_land"] = np.array(data, dtype=np.float32)
            fpaths["era5_land"] = fpath

        if "era5" in self.args.data_sources:
            fpath = floodmap_path.with_name(floodmap_path.stem + "-era5.tif")
            day_strs, band_idxs = data_sources._era5_exported_band_idxs(
                fpath, weather_start, weather_end, tuple(self.args.era5_keys)
            )
            era5_tif = utils.tif_data_ram(fpath)
            data = data_sources.load_exported_era5(
                era5_tif, day_strs, band_idxs, context_geom, (constants.CONTEXT_RESOLUTION,) * 2, self.args.era5_keys, self.args.cache_context_in_ram
            )
            result["era5"] = np.array(data, dtype=np.float32)
            fpaths["era5"] = fpath

        if "glofas" in self.args.data_sources:
            d_str = weather_end.strftime("%Y-%m-%d")
            fpath = self.floodmap_path / f"{meta['key']}_{d_str}.nc"
            glofas_ds = utils.nc_data_ram(fpath)
            glofas_lon_lo, glofas_lon_hi = glofas_ds.longitude.min().item(), glofas_ds.longitude.max().item()
            start_incl_first = weather_start - datetime.timedelta(days=1)
            data = data_sources.load_glofas(
                glofas_ds,
                glofas_lon_lo,
                glofas_lon_hi,
                start_incl_first,
                context_geom,
                (constants.CONTEXT_RESOLUTION,) * 2,
                weather_end,
                bands=self.args.glofas_keys,
                cache_in_ram=self.args.cache_context_in_ram,
            )
            result["glofas"] = np.array(data, dtype=np.float32)
            fpaths["glofas"] = fpath

        if "hydroatlas_basin" in self.args.data_sources:
            fpath = floodmap_path.with_name(floodmap_path.stem + "-hydroatlas.tif")
            self._ensure_hydroatlas_band_idxs(fpath)
            hydro_tif = utils.tif_data_ram(fpath)
            data = data_sources.load_pregenerated_raster(
                hydro_tif, context_geom, (constants.CONTEXT_RESOLUTION,) * 2, self._hydroatlas_band_idxs, self.args.cache_context_in_ram
            )
            result["hydroatlas_basin"] = np.array(data, dtype=np.float32)
            fpaths["hydroatlas_basin"] = fpath

        if "dem_context" in self.args.data_sources:
            fpath = floodmap_path.with_name(floodmap_path.stem + "-dem-context.tif")
            dem_context_tif = utils.tif_data_ram(fpath)
            self._ensure_dem_nodata(fpath)
            data = data_sources.load_pregenerated_raster(
                dem_context_tif, context_geom, (constants.CONTEXT_RESOLUTION,) * 2, (1,), self.args.cache_context_in_ram
            )
            nan_mask = data == self._dem_nodata
            data = np.array(data, dtype=np.float32)
            data[nan_mask] = np.nan
            result["dem_context"] = data
            fpaths["dem_context"] = fpath

        if "dem_local" in self.args.data_sources:
            fpath = floodmap_path.with_name(floodmap_path.stem + "-dem-local.tif")
            dem_local_tif = utils.tif_data_ram(fpath)
            data = utils._get_tile_uncached(dem_local_tif, bounds=geom.bounds, align=True)
            result["dem_local"] = np.array(data, dtype=np.float32)
            fpaths["dem_local"] = fpath

        if "hand" in self.args.data_sources:
            fpath = floodmap_path.with_name(floodmap_path.stem + "-hand.tif")
            hand_tif = utils.tif_data_ram(fpath)
            data = utils._get_tile_uncached(hand_tif, bounds=geom.bounds, align=True)
            result["hand"] = np.array(data, dtype=np.float32)
            fpaths["hand"] = fpath

        if "s1" in self.args.data_sources:
            s1_stem = utils.get_s1_stem_from_meta(meta)
            s1_path = self.floodmap_path / f"{s1_stem}-s1.tif"
            s1_tif = utils.tif_data_ram(s1_path)
            data = utils._get_tile_uncached(s1_tif, bounds=geom.bounds, align=True)
            result["s1"] = np.array(data, dtype=np.float32)
            fpaths["s1"] = s1_path

        return result

    # --------- batching ---------
    @staticmethod
    def _batchify(examples: List[dict]) -> Dict[str, list]:
        keys = [
            "floodmap",
            "fpaths",
            "continent",
            "crs",
            "geom",
            "context_geom",
            "name",
            "weather_pred",
            "s1_lead_days",
            "meta_fname",
            "era5_land",
            "era5",
            "glofas",
            "hydroatlas_basin",
            "dem_context",
            "dem_local",
            "hand",
            "s1",
        ]
        out = {k: [] for k in keys}
        for e in examples:
            for k in keys:
                if k in e:
                    out[k].append(e[k])
        return out

    @staticmethod
    def _to_torch(batch: Dict[str, list]) -> Dict[str, object]:
        keep_list = {"continent", "crs", "geom", "context_geom", "fpaths", "meta_fname", "name", "weather_pred"}
        for k, v in list(batch.items()):
            if k not in keep_list:
                batch[k] = torch.as_tensor(np.asarray(v)) if len(v) > 0 and not isinstance(v[0], np.ndarray) else torch.as_tensor(np.stack(v))
        if "weather_pred" in batch:
            tensors = [torch.as_tensor(np.asarray(arr), dtype=torch.float32) for arr in batch["weather_pred"]]
            lengths = torch.tensor([t.shape[0] for t in tensors])
            lengths[lengths == 0] = 1
            padded = pad_sequence(tensors, batch_first=True, padding_value=0.0)
            if padded.shape[1] == 0:
                padded = torch.zeros([padded.shape[0], int(lengths.max().item()), padded.shape[-1]])
            batch["weather_pred"] = padded
            batch["lengths"] = lengths
        return batch

    def get_iterator(self):
        def _wrapper():
            for partition, fnames in self.all_meta_fnames.items():
                # Build flat index of (meta_fname, tile_idx)
                indices: List[Tuple[str, int]] = []
                for meta_fname in fnames:
                    meta = self.metas_map[partition].get(meta_fname)
                    if not meta:
                        continue
                    vt = self._get_visit_tiles(meta)
                    n = len(vt)
                    indices.extend([(meta_fname, i) for i in range(n)])
                if getattr(self.args, "shuffle", True):
                    random.shuffle(indices)
                # Yield batches
                for i in range(0, len(indices), self.batch_size):
                    batch_indices = indices[i : i + self.batch_size]
                    examples = [self._load_sample(partition, m, t) for (m, t) in batch_indices]
                    batch = self._batchify(examples)
                    batch = self._to_torch(batch)
                    yield batch
        return _wrapper()
