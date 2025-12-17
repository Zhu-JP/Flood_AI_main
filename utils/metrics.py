from __future__ import annotations

import torch
from torchmetrics import MeanSquaredError
from torchmetrics.classification import (
    MulticlassF1Score,
    MulticlassRecall,
    MulticlassPrecision,
    MulticlassAccuracy,
    MulticlassConfusionMatrix,
    MulticlassJaccardIndex,
)
import constants


def make_metrics(n_classes: int, device: torch.device):
    """Create a dictionary of torchmetrics objects used during evaluation."""
    return {
        "overall_f1": MulticlassF1Score(n_classes, average="none", ignore_index=-100, validate_args=False).to(device),
        "overall_precision": MulticlassPrecision(n_classes, average="none", ignore_index=-100, validate_args=False).to(device),
        "overall_recall": MulticlassRecall(n_classes, average="none", ignore_index=-100, validate_args=False).to(device),
        "overall_accuracy": MulticlassAccuracy(n_classes, average="none", ignore_index=-100, validate_args=False).to(device),
        "overall_iou": MulticlassJaccardIndex(n_classes, average="none", ignore_index=-100, validate_args=False).to(device),
        "overall_count": 0,
        "continent_f1": {
            k: MulticlassF1Score(n_classes, average="none", ignore_index=-100, validate_args=False).to(device)
            for k in constants.HYDROATLAS_CONTINENT_NAMES
        },
        "clim_zone_f1": {
            k: MulticlassF1Score(n_classes, average="none", ignore_index=-100, validate_args=False).to(device)
            for k in constants.HYDROATLAS_CLIMATE_ZONE_NAMES
        },
        "continent_counts": {k: 0 for k in constants.HYDROATLAS_CONTINENT_NAMES},
        "clim_zone_counts": {k: 0 for k in constants.HYDROATLAS_CLIMATE_ZONE_NAMES},
        "tilewise_mse": MeanSquaredError().to(device),
        "overall_cm": MulticlassConfusionMatrix(n_classes, ignore_index=-100, normalize="true", validate_args=False).to(device),
        "coast": MulticlassF1Score(n_classes, average="none", ignore_index=-100, validate_args=False).to(device),
        "inland": MulticlassF1Score(n_classes, average="none", ignore_index=-100, validate_args=False).to(device),
        "coast_pre": MulticlassPrecision(n_classes, average="none", ignore_index=-100, validate_args=False).to(device),
        "inland_pre": MulticlassPrecision(n_classes, average="none", ignore_index=-100, validate_args=False).to(device),
        "coast_recall": MulticlassRecall(n_classes, average="none", ignore_index=-100, validate_args=False).to(device),
        "inland_recall": MulticlassRecall(n_classes, average="none", ignore_index=-100, validate_args=False).to(device),
        "coast_count": 0,
    }


def _count_class(tile: torch.Tensor, cls_idx: int) -> torch.Tensor:
    return (tile == cls_idx).sum()


def update_metrics(m, pred, targ, n_classes, continent, clim_zone, coast_mask):
    """Update all running metrics for a single tile."""
    m["overall_f1"].update(pred, targ)
    m["overall_precision"].update(pred, targ)
    m["overall_recall"].update(pred, targ)
    m["overall_accuracy"].update(pred, targ)
    m["overall_iou"].update(pred, targ)
    m["overall_cm"].update(pred, targ)
    m["continent_f1"][continent].update(pred, targ)
    m["continent_counts"][continent] += 1
    if clim_zone is not None:
        m["clim_zone_f1"][clim_zone].update(pred, targ)
        m["clim_zone_counts"][clim_zone] += 1
    m["tilewise_mse"].update(_count_class(pred, n_classes - 1), _count_class(targ, n_classes - 1))
    if coast_mask is not None:
        if coast_mask:
            m["coast"].update(pred, targ)
            m["coast_pre"].update(pred, targ)
            m["coast_recall"].update(pred, targ)
            m["coast_count"] += 1
        else:
            m["inland"].update(pred, targ)
            m["inland_pre"].update(pred, targ)
            m["inland_recall"].update(pred, targ)


def compute_metrics(m, overall_count: int):
    """Compute final scalar metrics from running accumulators."""
    return {
        "f1": {
            "overall": tuple(v.item() for v in m["overall_f1"].compute()),
            "continent": {k: tuple(v.item() for v in v.compute()) for k, v in m["continent_f1"].items()},
            "clim_zone": {k: tuple(v.item() for v in v.compute()) for k, v in m["clim_zone_f1"].items()},
            "coast": tuple(v.item() for v in m["coast"].compute()),
            "inland": tuple(v.item() for v in m["inland"].compute()),
        },
        "precision": {
            "overall": tuple(v.item() for v in m["overall_precision"].compute()),
            "coast": tuple(v.item() for v in m["coast_pre"].compute()),
            "inland": tuple(v.item() for v in m["inland_pre"].compute()),
        },
        "recall": {
            "overall": tuple(v.item() for v in m["overall_recall"].compute()),
            "coast": tuple(v.item() for v in m["coast_recall"].compute()),
            "inland": tuple(v.item() for v in m["inland_recall"].compute()),
        },
        "accuracy": tuple(v.item() for v in m["overall_accuracy"].compute()),
        "iou": tuple(v.item() for v in m["overall_iou"].compute()),
        "tilewise_mse": m["tilewise_mse"].compute().item(),
        "counts": {
            "overall": overall_count,
            "continent": m["continent_counts"],
            "clim_zone": m["clim_zone_counts"],
            "coast": m["coast_count"],
            "inland": overall_count - m["coast_count"],
        },
    }
