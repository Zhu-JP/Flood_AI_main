import argparse
from pathlib import Path
from typing import List

import constants


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Training / inference configuration for flood model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Paths
    g_paths = parser.add_argument_group("paths")
    g_paths.add_argument("--data_folder", type=str, default=r"data/gff")
    g_paths.add_argument("--hydroatlas_path", type=str, default=None, help="If None, use data_folder")
    g_paths.add_argument("--save_data_path", type=str, default=None, help="If None, use {data_folder}/processed_data/")
    g_paths.add_argument("--save_batch_data_path", type=str, default=None, help="If None, use {data_folder}/processed_batch_data/")

    # Run / loader
    g_run = parser.add_argument_group("run")
    g_run.add_argument("--is_train", action="store_true", default=True, help="Run training before evaluation")
    g_run.add_argument("--fold", type=int, default=4)
    g_run.add_argument("--seed", type=int, default=3407)
    g_run.add_argument(
        "--loader",
        type=str,
        choices=["precompute", "streaming"],
        default="precompute",
        help="Choose dataset loading strategy",
    )
    g_run.add_argument(
        "--num_group_batch", type=int, default=80, help="Used by precompute loader only"
    )
    g_run.add_argument("--shuffle", action="store_true", help="Shuffle samples per epoch (streaming)")

    # Data sources & keys
    g_data = parser.add_argument_group("data")
    g_data.add_argument(
        "--data_sources",
        nargs="+",
        default=[
            "era5",
            "era5_land",
            "glofas",
            "hydroatlas_basin",
            "dem_context",
            "dem_local",
            "hand",
            "s1",
        ],
        help="Enabled data sources",
    )
    g_data.add_argument("--hydroatlas_keys", nargs="+", default=constants.hydroatlas_BANDS)
    g_data.add_argument("--era5_keys", nargs="+", default=constants.ERA5_BANDS)
    g_data.add_argument("--era5_land_keys", nargs="+", default=constants.ERA5L_BANDS)
    g_data.add_argument("--glofas_keys", nargs="+", default=["dis24", "rowe", "swir"])
    g_data.add_argument("--double_res_context", action="store_true")
    g_data.add_argument("--half_extent_context", action="store_true")
    g_data.add_argument("--cache_local_in_ram", action="store_true")
    g_data.add_argument("--cache_context_in_ram", action="store_true")
    g_data.add_argument("--coast_buffer", type=float, default=0.1)
    g_data.add_argument("--weather_window", type=int, default=20)

    # Model / optimization
    g_model = parser.add_argument_group("model")
    g_model.add_argument("--n_classes", type=int, default=2)
    g_model.add_argument("--class_weights", nargs="+", type=float, default=[0.5, 2, 5])
    g_model.add_argument("--batch_size", type=int, default=16)
    g_model.add_argument("--base_lr", type=float, default=0.0015)
    g_model.add_argument("--lr_decay", type=float, default=0.8)
    g_model.add_argument("--epoch", type=int, default=10)
    g_model.add_argument("--epoch_begin", type=int, default=0)
    g_model.add_argument("--epsilon", type=float, default=1.0e-4)
    g_model.add_argument("--dropout", type=float, default=0.05)
    g_model.add_argument("--emb_dim", type=int, default=128)
    g_model.add_argument("--cond_dim", type=int, default=16)
    g_model.add_argument("--num_vector", type=int, default=1000)
    g_model.add_argument("--num_heads", type=int, default=2)
    g_model.add_argument("--n_layers", type=int, default=12)
    g_model.add_argument("--model_name", type=str, default="Flood_AI")
    g_model.add_argument("--output_name", type=str, default="test")

    return parser


def _defaulted_paths(args: argparse.Namespace) -> None:
    data_root = Path(args.data_folder)
    if args.hydroatlas_path is None:
        args.hydroatlas_path = str(data_root)
    if args.save_data_path is None:
        args.save_data_path = str(data_root / "processed_data") + "/"
    if args.save_batch_data_path is None:
        args.save_batch_data_path = str(data_root / "processed_batch_data") + "/"
    if args.save_miss_state_path is None:
        args.save_miss_state_path = str(data_root / "miss_state") + "/"


def get_args(argv: List[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    _defaulted_paths(args)
    return args
