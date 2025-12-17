import os
import re
import time
import json
import logging
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import geopandas
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F  # noqa: F401 (may be used by losses)
import torchmetrics
from matplotlib import pyplot as plt
from torchmetrics.classification import (
    MulticlassConfusionMatrix,
    MulticlassF1Score,
    MulticlassPrecision,
    MulticlassRecall,
)

from Hyperparameter import get_args
from loss import DeterministicCrossEntropyLoss
from model import Model
from utils import (
    compute_metrics,
    fname_is_ks,
    flatten_classes,
    get_coast_masks,
    load_dataset,
    make_metrics,
    processing_blockout_fnc,
    recursive_todevice,
    seed_packages,
    shapely_bounds_to_rasterio_window,
    tif_data_ram,
    update_metrics,
    plot_flood_map,
)
import constants
from data_sources import get_climate_zone
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# -----------------------------
# Global
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)


class Experiment:
    """Training / Evaluation runner.

    Inherits from Args so that all hyperparameters (paths, epochs, batch size, etc.)
    are available as attributes.
    """

    def __init__(self, args):
        # bring CLI args in as attributes for backward-compat
        self.__dict__.update(vars(args))

        # --- Derive identifiers and paths ---
        self.best_result = {"val_f1_b": 0.0, "val_f1_w": 0.0}
        self.run_time_log: Dict[str, float] = {}

        self.base_name = (
            f"{args.model_name}_bs_{args.batch_size}_lr_{args.base_lr}_"
            f"ed_{args.emb_dim}_cd_{args.cond_dim}"
        )
        self.fold = args.fold

        self.result_save_file = Path(f"output/{args.fold}/{self.base_name}_result")
        self.model_save_file = Path(f"output/{args.fold}/{self.base_name}_save_model")
        self.save_data_path = Path(args.save_data_path)
        self.save_batch_data_path = Path(args.save_batch_data_path)

        for p in [
            self.result_save_file,
            self.model_save_file,
            self.save_data_path,
            self.save_batch_data_path
        ]:
            p.mkdir(parents=True, exist_ok=True)

        # File logger
        self._setup_file_logger(self.result_save_file / "train.log")

        # Reproducibility
        seed_packages(args.seed)

        # --- Data & model ---
        self.data = load_dataset(args)
        model = Model(args, self.data["norms"]).to(device)

        # Optimizer & scheduler
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.base_lr, eps=self.epsilon
        )
        self.scheduler = torch.optim.lr_scheduler.MultiplicativeLR(
            self.optimizer, lambda epoch: args.lr_decay
        )

        self.model = model

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------
    @staticmethod
    def _setup_file_logger(log_path: Path) -> None:
        file_handler = logging.FileHandler(log_path)
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        )
        logging.getLogger().addHandler(file_handler)

    def _save_checkpoint(self, epoch: int, is_best: bool = False) -> None:
        ckpt = {
            "model": self.model.state_dict(),
            "optim": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "epoch": epoch,
            "meta": {
                "fold": self.fold,
                "base_name": self.base_name,
                "n_classes": self.n_classes,
            },
        }
        # Epoch checkpoint
        torch.save(ckpt, self.model_save_file / f"epoch_{epoch:03d}.ckpt")
        # Last checkpoint (overwrite)
        torch.save(ckpt, self.model_save_file / "last.ckpt")
        if is_best:
            torch.save(ckpt, self.model_save_file / "best.ckpt")

    def load_best_model(self) -> int:
        """Load the best checkpoint if present, otherwise the latest by epoch.

        Returns the loaded epoch.
        """
        candidates: List[Path] = list(self.model_save_file.glob("epoch_*.ckpt"))
        best_path = self.model_save_file / "best.ckpt"
        if best_path.exists():
            checkpoint_path = best_path
        elif candidates:
            # pick max epoch_* by number
            def _epoch_num(p: Path) -> int:
                m = re.search(r"epoch_(\d{3})\.ckpt", p.name)
                return int(m.group(1)) if m else -1

            checkpoint_path = max(candidates, key=_epoch_num)
        else:
            raise FileNotFoundError(
                f"No checkpoint found in {self.model_save_file.resolve()}"
            )

        logging.info(f"Loading checkpoint: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=device)
        self.model.load_state_dict(ckpt["model"])  # type: ignore[index]
        if "optim" in ckpt:
            self.optimizer.load_state_dict(ckpt["optim"])  # type: ignore[index]
        if "scheduler" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler"])  # type: ignore[index]
        epoch = int(ckpt.get("epoch", -1))
        self.model.to(device)
        logging.info(f"Loaded model at epoch {epoch}")
        return epoch

    # ------------------------------------------------------------------
    # Evaluation helpers
    # ------------------------------------------------------------------
    def _update_run_time(self, fnames: List[str], rt: float) -> None:
        for f in fnames:
            self.run_time_log[f] = self.run_time_log.get(f, 0.0) + rt

    def _eval_floodmaps(
        self,
        fnames: List[str],
        out_folder: Path,
        targ_path: Path,
        coast_masks: Dict[str, List[bool]] | None = None,
        extra_processing: Callable = flatten_classes,
        name_map: Dict | None = None,
        metric_device: str | torch.device = "cpu",
    ) -> Tuple[Dict, MulticlassConfusionMatrix, pd.DataFrame]:
        """Compute metrics by iterating over tiles and writing per-file logs."""
        out_plot_folder = self.result_save_file / "floodmaps"
        out_plot_folder.mkdir(exist_ok=True)
        overall_count = 0
        m = make_metrics(self.n_classes, metric_device)

        result_log: Dict[str, list] = {
            "local_name": [],
            "f_name": [],
            "latitude": [],
            "longitude": [],
            "lead_days": [],
            "run_time": [],
            "f1_b": [],
            "f1_w": [],
            "p_b": [],
            "p_w": [],
            "r_b": [],
            "r_w": [],
            "overall": [],
            "cf1_b": [],
            "cf1_w": [],
            "cp_b": [],
            "cp_w": [],
            "cr_b": [],
            "cr_w": [],
            "c_counts": [],
            "if1_b": [],
            "if1_w": [],
            "ip_b": [],
            "ip_w": [],
            "ir_b": [],
            "ir_w": [],
            "i_counts": [],
        }

        for meta_fname in geopandas.tqdm.tqdm(fnames, desc="Files") if hasattr(geopandas, 'tqdm') else fnames:  # type: ignore[attr-defined]
            m_i = make_metrics(self.n_classes, metric_device)

            meta_fpath = targ_path / meta_fname
            if not meta_fpath.exists():
                continue
            with open(meta_fpath) as f:
                meta = json.load(f)

            visit_tiles = geopandas.read_file(
                meta_fpath.parent / meta["visit_tiles"], engine="pyogrio", use_arrow=True
            )
            fmap_fname = Path(meta["floodmap"])  # original tif filename

            hybas_key = "HYBAS_ID" if "HYBAS_ID" in meta else "HYBAS_ID_4"
            continent = int(str(meta[hybas_key])[0])

            # Files
            hydroatlas_path = targ_path / f"{fmap_fname.stem}-hydroatlas.tif"
            if not hydroatlas_path.exists():
                continue

            assert name_map is not None, "name_map must be provided"
            name, la, lo, s1_lead_days = name_map[fmap_fname]

            result_log["local_name"].append(name)
            result_log["f_name"].append(fmap_fname.stem)
            result_log["run_time"].append(self.run_time_log.get(meta_fname, 0.0))
            result_log["latitude"].append(la)
            result_log["longitude"].append(lo)
            result_log["lead_days"].append(s1_lead_days)

            new_out_fmap_fpath = fmap_fname.name[:-4] + name + fmap_fname.suffix

            hydroatlas_tif = tif_data_ram(hydroatlas_path)
            pred_tif = tif_data_ram(out_folder / new_out_fmap_fpath)
            targ_tif = tif_data_ram(targ_path / fmap_fname)

            # Optional preview plot
            try:
                plot_flood_map(
                    pred_tif,
                    title="Predicted Flood Areas",
                    save_path=out_plot_folder / f"{fmap_fname.stem + name}.png",
                )
            except Exception as e:  # plotting is best-effort
                logging.warning(
                    f"Failed to plot flood map for {new_out_fmap_fpath}: {e}"
                )

            overall_count_i = 0
            for i, tile_row in visit_tiles.iterrows():
                geom = tile_row.geometry
                window = shapely_bounds_to_rasterio_window(geom.bounds, pred_tif.transform)
                pred_tile = torch.as_tensor(pred_tif.read(window=window)).to(metric_device)
                targ_tile = torch.as_tensor(targ_tif.read(window=window)).to(metric_device)
                pred_tile, targ_tile = extra_processing(
                    self.n_classes, pred_tile, targ_tile, fmap_fname, window
                )

                clim_zone = get_climate_zone(hydroatlas_tif, geom, pred_tif.crs)
                overall_count += 1
                overall_count_i += 1

                coast_mask = None if coast_masks is None else coast_masks[meta_fname][i]

                update_metrics(
                    m, pred_tile, targ_tile, self.n_classes, continent, clim_zone, coast_mask
                )
                update_metrics(
                    m_i, pred_tile, targ_tile, self.n_classes, continent, clim_zone, coast_mask
                )

            c_i = compute_metrics(m_i, overall_count_i)

            result_log["f1_b"].append(c_i["f1"]["overall"][0])
            result_log["f1_w"].append(c_i["f1"]["overall"][1])
            result_log["p_b"].append(c_i["precision"]["overall"][0])
            result_log["p_w"].append(c_i["precision"]["overall"][1])
            result_log["r_b"].append(c_i["recall"]["overall"][0])
            result_log["r_w"].append(c_i["recall"]["overall"][1])
            result_log["overall"].append(overall_count_i)

            result_log["cf1_b"].append(c_i["f1"]["coast"][0])
            result_log["cf1_w"].append(c_i["f1"]["coast"][1])
            result_log["cp_b"].append(c_i["precision"]["coast"][0])
            result_log["cp_w"].append(c_i["precision"]["coast"][1])
            result_log["cr_b"].append(c_i["recall"]["coast"][0])
            result_log["cr_w"].append(c_i["recall"]["coast"][1])
            result_log["c_counts"].append(c_i["counts"]["coast"])

            result_log["if1_b"].append(c_i["f1"]["inland"][0])
            result_log["if1_w"].append(c_i["f1"]["inland"][1])
            result_log["ip_b"].append(c_i["precision"]["inland"][0])
            result_log["ip_w"].append(c_i["precision"]["inland"][1])
            result_log["ir_b"].append(c_i["recall"]["inland"][0])
            result_log["ir_w"].append(c_i["recall"]["inland"][1])
            result_log["i_counts"].append(c_i["counts"]["inland"])

        result_df = pd.DataFrame(result_log)
        return compute_metrics(m, overall_count), m["overall_cm"], result_df

    # ------------------------------------------------------------------
    # Public API: train / eval
    # ------------------------------------------------------------------
    def train(self) -> None:
        """Train for configured number of epochs, tracking best validation F1."""
        # Loss
        cls_weight = torch.tensor(self.class_weights)[: self.n_classes]
        criterion = DeterministicCrossEntropyLoss(weight=cls_weight, ignore_index=-100).to(device)

        # Metrics (epoch-level)
        cm_labels = (
            constants.KUROSIWO_CLASS_NAMES[: self.n_classes]
            if hasattr(constants, "KUROSIWO_CLASS_NAMES")
            else [str(i) for i in range(self.n_classes)]
        )

        for epoch in range(self.epoch_begin, self.epoch):
            self.model.train()
            train_dl = self.data["train_dl"].get_iterator()

            # Running metrics
            f1_epoch = MulticlassF1Score(self.n_classes, average="none", ignore_index=-100).to(device)
            loss_epoch = torchmetrics.MeanMetric().to(device)

            for batch_idx, example_cpu in enumerate(train_dl):
                example = recursive_todevice(example_cpu, device)
                targ = example.pop("floodmap")

                self.optimizer.zero_grad()
                pred = self.model(example)
                loss = criterion(pred, targ[:, 0])
                loss.backward()
                self.optimizer.step()

                f1_epoch.update(pred, targ[:, 0])
                loss_epoch.update(loss)

            # Validation pass
            val_loss, val_f1, val_cm = self.eval(mode="val")

            # Scheduler step per epoch
            self.scheduler.step()

            # Checkpointing
            is_best = (val_f1[0] + val_f1[1]) > (
                self.best_result["val_f1_b"] + self.best_result["val_f1_w"]
            )
            if is_best:
                self.best_result["val_f1_b"], self.best_result["val_f1_w"] = val_f1[0], val_f1[1]
            self._save_checkpoint(epoch, is_best=is_best)

            # Logging
            train_loss_value = loss_epoch.compute().cpu().item()
            train_f1 = f1_epoch.compute().cpu().numpy().tolist()

            logging.info(
                "Epoch %d | train_loss=%.4f | train_f1_b=%.4f train_f1_w=%.4f | "
                "val_loss=%.4f | val_f1_b=%.4f val_f1_w=%.4f | best_b=%.4f best_w=%.4f",
                epoch,
                train_loss_value,
                float(train_f1[0]),
                float(train_f1[1]),
                float(val_loss),
                float(val_f1[0]),
                float(val_f1[1]),
                float(self.best_result["val_f1_b"]),
                float(self.best_result["val_f1_w"]),
            )

        logging.info("Training completed. Best val F1: B=%.4f, W=%.4f", self.best_result["val_f1_b"], self.best_result["val_f1_w"])

    @torch.no_grad()
    def eval(self, mode: str = "test", get_result: bool = False):
        """Evaluate on validation or test.

        For mode == "val": returns (val_loss, val_f1_list, val_confusion_matrix)
        For mode == "test": runs inference to files; if get_result=True returns
            (metrics_overall, cm_overall, metrics_ks, cm_ks)
        """
        loader = self.data[f"{mode}_dl"].get_iterator()
        self.model.eval()

        f1 = MulticlassF1Score(self.n_classes, average="none", ignore_index=-100)
        loss_all = torchmetrics.MeanMetric()
        cm = MulticlassConfusionMatrix(self.n_classes, ignore_index=-100, normalize="true")
        cls_weight = torch.tensor(self.class_weights)[: self.n_classes]
        criterion = DeterministicCrossEntropyLoss(weight=cls_weight, ignore_index=-100)
        for thing in [f1, loss_all, cm, criterion]:
            thing.to(device)

        if mode == "val":
            for _, example_cpu in enumerate(loader):
                example = recursive_todevice(example_cpu, device)
                targ = example.pop("floodmap")
                pred = self.model(example)
                loss = criterion(pred, targ[:, 0])

                f1.update(pred, targ[:, 0])
                cm.update(pred, targ[:, 0])
                loss_all.update(loss)

            return (loss_all.compute().cpu().item(), f1.compute().cpu().numpy().tolist(), cm)

        # Test-time inference to GeoTIFFs
        out_folder = self.result_save_file / "inference"
        out_folder.mkdir(exist_ok=True)

        extra_processing = processing_blockout_fnc(Path(self.data_folder) / "rois", block="worldcover-water")
        extra_processing_ks = processing_blockout_fnc(Path(self.data_folder) / "rois", block="kurosiwo-pw")

        for _, example_cpu in enumerate(loader):
            example = recursive_todevice(example_cpu, device)
            start_time = time.time()
            pred = self.model(example)
            end_time = time.time()
            run_time = (end_time - start_time) / self.batch_size
            self._update_run_time(example_cpu["meta_fname"], run_time)

            targ = example.pop("floodmap")
            pred_oh = pred.argmax(dim=1).detach().cpu().numpy()

            for i, pred_map in enumerate(pred_oh):
                pred_map = pred_map[None]
                fmap_fpath = example_cpu["fpaths"][i]["floodmap"]
                fmap_fpath = Path(self.data_folder) / "rois" / Path(fmap_fpath).name
                new_out_fmap_fpath = Path(fmap_fpath).stem + example_cpu["name"][i] + Path(fmap_fpath).suffix
                out_fmap_fpath = out_folder / new_out_fmap_fpath

                if not out_fmap_fpath.exists():
                    with rasterio.open(fmap_fpath) as lbl_tif:
                        profile = lbl_tif.profile
                    with rasterio.open(out_fmap_fpath, "w", **profile) as out_tif:
                        pass

                with rasterio.open(out_fmap_fpath, "r+") as out_tif:
                    window = shapely_bounds_to_rasterio_window(example["geom"][i].bounds, out_tif.transform)
                    out_tif.write(pred_map, window=window)

        if get_result:
            # Prepare file lists and masks
            fold_names_fpath = Path(self.data_folder) / "partitions" / f"floodmap_partition_{self.fold}.txt"
            fnames = pd.read_csv(fold_names_fpath, header=None)[0].values.tolist()
            targ_path = Path(self.data_folder) / "rois"

            coast_masks_fname = Path("tmp") / f"coast_masks_{self.fold}_{self.coast_buffer}.npy"
            coast_masks = None
            if not coast_masks_fname.exists():
                coast_masks = get_coast_masks(targ_path, fnames, self.data["basins_df"], self.data["world_coast"], self.coast_buffer)
                torch.save(coast_masks, coast_masks_fname)
            coast_masks = torch.load(coast_masks_fname)

            name_map = self.data[f"{mode}_dl"].name_map[f"floodmap_partition_{self.fold}.txt"]

            eval_results, test_cm, result_df = self._eval_floodmaps(
                fnames, out_folder, targ_path, coast_masks, extra_processing, name_map
            )
            result_df.to_csv(self.result_save_file / "result_log.csv", index=False)

            ks_fnames = [fname for fname in fnames if fname_is_ks(fname)]
            eval_results_ks, test_cm_ks, result_df_ks = self._eval_floodmaps(
                ks_fnames, out_folder, targ_path, None, extra_processing_ks, name_map
            )
            result_df_ks.to_csv(self.result_save_file / "ks_result_log.csv", index=False)

            return eval_results, test_cm, eval_results_ks, test_cm_ks

    # ------------------------------------------------------------------
    # Reporting helpers
    # ------------------------------------------------------------------
    def save_cm(self, cm: MulticlassConfusionMatrix, mode: str = "ks") -> None:
        """Save confusion matrix as PNG and EPS."""
        if mode == "ks":
            fpath = self.result_save_file / f"{self.output_name}_ks_cm"
        else:
            fpath = self.result_save_file / f"{self.output_name}_cm"

        labels = (
            constants.KUROSIWO_CLASS_NAMES[: self.n_classes]
            if hasattr(constants, "KUROSIWO_CLASS_NAMES")
            else [str(i) for i in range(self.n_classes)]
        )
        fig, ax = plt.subplots(1, 1, figsize=(7, 5))
        cm.plot(ax=ax, labels=labels)
        ax.set_title("Test")
        fig.tight_layout()
        fig.savefig(fpath.with_suffix(".png"))
        fig.savefig(fpath.with_suffix(".eps"))
        plt.close(fig)

    def save_test_results(self, eval_results: Dict, eval_results_ks: Dict) -> None:
        out_main = self.result_save_file / f"{self.output_name}_results.yml"
        out_ks = self.result_save_file / f"{self.output_name}_ks_results.yml"
        import yaml

        with open(out_main, "w") as f:
            yaml.safe_dump(eval_results, f)
        with open(out_ks, "w") as f:
            yaml.safe_dump(eval_results_ks, f)


# -----------------------------
# Entry
# -----------------------------

def main(args) -> None:
    exp = Experiment(args)
    if args.is_train:
        exp.train()
    # Load best and run final test
    try:
        exp.load_best_model()
    except FileNotFoundError:
        logging.warning("No best checkpoint found; attempting to proceed with current weights.")
    eval_results, test_cm, eval_results_ks, test_cm_ks = exp.eval(mode="test", get_result=True)
    exp.save_test_results(eval_results, eval_results_ks)
    exp.save_cm(cm=test_cm, mode="")
    exp.save_cm(cm=test_cm_ks, mode="ks")


if __name__ == "__main__":
    args = get_args()
    main(args)
