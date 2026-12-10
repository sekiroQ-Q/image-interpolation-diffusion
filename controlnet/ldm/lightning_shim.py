"""Minimal stand-in for pytorch_lightning (patch for this reproduction).

The vendored ldm code only subclasses ``pl.LightningModule`` for training
utilities that are never used for inference / textual inversion. Replacing it
with a plain ``nn.Module`` removes the pytorch_lightning -> torchmetrics ->
transformers import chain, which is fragile on modern Python environments.
"""
import torch.nn as nn


def rank_zero_only(fn):
    return fn


class LightningModule(nn.Module):
    @property
    def device(self):
        try:
            return next(self.parameters()).device
        except StopIteration:
            return next(self.buffers()).device

    def log(self, *args, **kwargs):
        pass

    def log_dict(self, *args, **kwargs):
        pass


class _PL:
    LightningModule = LightningModule


pl = _PL()
