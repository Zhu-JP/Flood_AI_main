import numpy as np

KUROSIWO_CLASS_NAMES = ["background", "permanent water", "flood"]
KUROSIWO_BG_CLASS = KUROSIWO_CLASS_NAMES.index("background")
KUROSIWO_PW_CLASS = KUROSIWO_CLASS_NAMES.index("permanent water")
KUROSIWO_FLOOD_CLASS = KUROSIWO_CLASS_NAMES.index("flood")
KUROSIWO_S1_NAMES = ["pre2", "pre1", "post"]
LAST_PRE_S1_NAME = KUROSIWO_S1_NAMES[-2]
FLOODMAP_BLOCK_SIZE = 224
WORLDCOVER_TREE_CLASS = 10
WORLDCOVER_PW_CLASS = 80
GSWE_STRICTEST_CLASS = 3
# For some reason PACKBITS wasn't compressing very well.
# Disk size scaled by regions of nodata.
# Back to DEFLATE :shrug:
FLOODMAP_PROFILE_DEFAULTS = {
    "COMPRESS": "DEFLATE",
    "ZLEVEL": 1,
    "PREDICTOR": 2,
    "count": 1,
    "dtype": np.uint8,
    "nodata": 255,
    "tiled": True,
    "blockxsize": FLOODMAP_BLOCK_SIZE,
    "blockysize": FLOODMAP_BLOCK_SIZE,
    "INTERLEAVE": "PIXEL",
}
S1_PROFILE_DEFAULTS = {
    "COMPRESS": "LERC",
    "MAX_Z_ERROR": 0.0001,
    "INTERLEAVE": "BAND",  # https://github.com/OSGeo/gdal/issues/9530
    "count": 2,
    "dtype": np.float32,
    "nodata": np.nan,
    "tiled": True,
    "blockxsize": FLOODMAP_BLOCK_SIZE,
    "blockysize": FLOODMAP_BLOCK_SIZE,
}

HYDROATLAS_CONTINENT_NAMES = {
    1: "Africa",
    2: "Europe and middle east",
    3: "Russia",
    4: "Asia",
    5: "Oceania, pacific islands and south-east Asia",
    6: "South America",
    7: "North America 1",
    8: "North America 2",
    9: "Greenland",
}
HYDROATLAS_CLIMATE_ZONE_NAMES = {
    1: "Arctic 1",
    2: "Arctic 2",
    3: "Extremely cold and wet 1",
    4: "Extremely cold and wet 2",
    5: "Cold and wet",
    6: "Extremely cold and mesic",
    7: "Cold and mesic",
    8: "Cool temperate and dry",
    9: "Cool temperate and xeric",
    10: "Cool temperate and moist",
    11: "Warm temperate and mesic",
    12: "Warm temperate and xeric",
    13: "Hot and mesic",
    14: "Hot and dry",
    15: "Hot and arid",
    16: "Extremely hot and arid",
    17: "Extremely hot and xeric",
    18: "Extremely hot and moist",
}
HYDROATLAS_CLIMATE_ZONE_BAND_NAME = "clz_cl_smj"
HYDROATLAS_RASTER_FNAME = "hydroatlas_lvl12.tif"
COARSE_DEM_FNAME = "coarse_cop_dem.tif"
DFO_INCLUDE_TYPES = [
    "Cyclone/storm",
    "Heavy Rain",
    "Heavy Rain AND Cyclone/storm",
    "Heavy Rain AND Tides/Surge",
    "Tides/Surge",
]

ERA5L_FOLDER = "ERA5-Land-daily"
ERA5_FOLDER = "ERA5-daily"
ERA5L_BANDS = [
    "dewpoint_temperature_2m",
    "temperature_2m",
    "volumetric_soil_water_layer_1",
    "volumetric_soil_water_layer_2",
    "volumetric_soil_water_layer_3",
    "volumetric_soil_water_layer_4",
    "surface_net_solar_radiation_sum",
    "surface_net_thermal_radiation_sum",
    "u_component_of_wind_10m",
    "v_component_of_wind_10m",
    "surface_pressure",
    "total_precipitation_sum",
    "snow_depth_water_equivalent",
    "potential_evaporation_sum",
]
ERA5_BANDS = [
    "mean_2m_air_temperature",
    "minimum_2m_air_temperature",
    "maximum_2m_air_temperature",
    "dewpoint_2m_temperature",
    "total_precipitation",
    "surface_pressure",
    "mean_sea_level_pressure",
    "u_component_of_wind_10m",
    "v_component_of_wind_10m",
]
hydroatlas_BANDS = [
            'aet_mm_uyr',
            'ari_ix_uav',
            'cly_pc_uav',
            'cmi_ix_uyr',
            'crp_pc_use',
            'ele_mt_uav',
            'ero_kh_uav',
            'for_pc_use',
            'gdp_ud_usu',
            'gla_pc_use',
            'glc_pc_u01',
            'glc_pc_u02',
            'glc_pc_u03',
            'glc_pc_u04',
            'glc_pc_u05',
            'glc_pc_u06',
            'glc_pc_u07',
            'glc_pc_u08',
            'glc_pc_u09',
            'glc_pc_u10',
            'glc_pc_u11',
            'glc_pc_u12',
            'glc_pc_u13',
            'glc_pc_u14',
            'glc_pc_u15',
            'glc_pc_u16',
            'glc_pc_u17',
            'glc_pc_u18',
            'glc_pc_u19',
            'glc_pc_u20',
            'glc_pc_u21',
            'glc_pc_u22',
            'hft_ix_u09',
            'hft_ix_u93',
            'inu_pc_ult',
            'inu_pc_umn',
            'inu_pc_umx',
            'ire_pc_use',
            'kar_pc_use',
            'lka_pc_use',
            'lkv_mc_usu',
            'nli_ix_uav',
            'pac_pc_use',
            'pet_mm_uyr',
            'pnv_pc_u01',
            'pnv_pc_u02',
            'pnv_pc_u03',
            'pnv_pc_u04',
            'pnv_pc_u05',
            'pnv_pc_u06',
            'pnv_pc_u07',
            'pnv_pc_u08',
            'pnv_pc_u09',
            'pnv_pc_u10',
            'pnv_pc_u11',
            'pnv_pc_u12',
            'pnv_pc_u13',
            'pnv_pc_u14',
            'pnv_pc_u15',
            'pop_ct_usu',
            'ppd_pk_uav',
            'pre_mm_uyr',
            'prm_pc_use',
            'pst_pc_use',
            'rdd_mk_uav',
            'rev_mc_usu',
            'ria_ha_usu',
            'riv_tc_usu',
            'slp_dg_uav',
            'slt_pc_uav',
            'snd_pc_uav',
            'snw_pc_uyr',
            'soc_th_uav',
            'swc_pc_uyr',
            'tmp_dc_uyr',
            'urb_pc_use',
            'wet_pc_u01',
            'wet_pc_u02',
            'wet_pc_u03',
            'wet_pc_u04',
            'wet_pc_u05',
            'wet_pc_u06',
            'wet_pc_u07',
            'wet_pc_u08',
            'wet_pc_u09',
            'wet_pc_ug1',
            'wet_pc_ug2'
        ]
# The dataset is generated assuming this resolution.
# If this gets increased, then we can no longer guarantee zero overlap between sites.
# Which may lead to test set information leaking into the training set.
ERA5L_DEGREES_PER_PIXEL = 0.1
CONTEXT_RESOLUTION = 32
CONTEXT_DEGREES = CONTEXT_RESOLUTION * ERA5L_DEGREES_PER_PIXEL
LOCAL_RESOLUTION = 224

N_PARTITIONS = 5
