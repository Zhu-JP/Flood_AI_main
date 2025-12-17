import numpy as np
import torch
import torch.nn as nn


class DeterministicCrossEntropyLoss:
    # https://discuss.pytorch.org/t/pytorchs-non-deterministic-cross-entropy-loss-and-the-problem-of-reproducibility/172180/9
    def __init__(self, *, reduction="mean", **kwargs):
        self.crit = nn.CrossEntropyLoss(reduction="none", **kwargs)
        self.reduction = reduction
        self.kwargs = kwargs

    def __call__(self, pred, targ):
        loss = self.crit(pred, targ)
        if self.reduction == "mean":
            loss = loss[loss != self.kwargs["ignore_index"]].mean()
        elif self.reduction != "none":
            raise NotImplementedError()
        return loss

    def to(self, device):
        self.crit = self.crit.to(device)
        return self