"""Low-memory loader for SD2.1-base + OpenPose ControlNet (cldm.ControlLDM).

The original code builds the model in fp32 on the CPU and then loads one merged
~5 GB checkpoint (``openpose-sd21.ckpt``). That needs ~12 GB of RAM and ~7 GB
of VRAM. Here the model is constructed directly on the GPU in fp16 and the two
public checkpoints (SD2.1-base + thibaud's SD2.1 OpenPose ControlNet) are
streamed in tensor by tensor. The diffusion schedule buffers stay fp32.
"""
import os

import torch
from omegaconf import OmegaConf
from safetensors import safe_open

from . import CKPT_DIR, CONTROLNET_DIR

from ldm.util import instantiate_from_config  # noqa: E402  (path set in __init__)
from ldm.models.diffusion import ddpm as _ddpm  # noqa: E402


def _cpu_fp32(fn):
    """Run ``fn`` with CPU / float32 defaults, even inside a cuda/fp16 construction context.

    The noise schedule is computed with numpy round-trips and must be exact
    fp32 (fp16 betas would visibly change the schedule).
    """
    def wrapper(*args, **kwargs):
        prev = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)
        try:
            with torch.device("cpu"):
                return fn(*args, **kwargs)
        finally:
            torch.set_default_dtype(prev)
    wrapper.__wrapped__ = fn
    return wrapper


if not hasattr(_ddpm.LatentDiffusion.register_schedule, "__wrapped__"):
    _ddpm.LatentDiffusion.register_schedule = _cpu_fp32(_ddpm.LatentDiffusion.register_schedule)

DEFAULT_BASE = os.path.join(CKPT_DIR, "v2-1_512-ema-pruned.safetensors")
DEFAULT_CONTROL = os.path.join(CKPT_DIR, "control_v11p_sd21_openpose.safetensors")
DEFAULT_CONFIG = os.path.join(CONTROLNET_DIR, "models", "cldm_v21.yaml")

# submodules whose *weights* are cast to fp16; everything else (the noise
# schedule buffers on the LatentDiffusion object) stays fp32.
_HALF_MODULES = ("model", "control_model", "first_stage_model", "cond_stage_model")


def _stream_into(model, path, prefix_map=lambda k: k):
    """Copy tensors from a safetensors file into ``model`` one at a time."""
    own = model.state_dict(keep_vars=True)
    loaded, unexpected = set(), []
    with safe_open(path, framework="pt", device="cpu") as f:
        for key in f.keys():
            k = prefix_map(key)
            if k not in own:
                unexpected.append(key)
                continue
            src = f.get_tensor(key)
            dst = own[k]
            if dst.shape != src.shape:
                raise ValueError(f"shape mismatch for {k}: {tuple(src.shape)} vs {tuple(dst.shape)}")
            with torch.no_grad():
                dst.copy_(src.to(dtype=dst.dtype))
            loaded.add(k)
    return loaded, unexpected


def load_model(base_ckpt=DEFAULT_BASE, control_ckpt=DEFAULT_CONTROL, config=DEFAULT_CONFIG,
               device="cuda", dtype=torch.float16, verbose=True):
    cfg = OmegaConf.load(config)
    # text-encoder weights come from the SD checkpoint, not a separate download
    cfg.model.params.cond_stage_config.params.version = None
    cfg.model.params.cond_stage_config.params.device = device

    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device(device):
            model = instantiate_from_config(cfg.model)
    finally:
        torch.set_default_dtype(prev)
    model.to(device)  # moves the (CPU, fp32) schedule buffers and the text encoder

    loaded_base, unexp_base = _stream_into(model, base_ckpt)
    # thibaud's ControlNet file stores keys as "control_model.*" already; accept bare keys too
    own_keys = set(model.state_dict().keys())
    loaded_ctrl, unexp_ctrl = _stream_into(
        model, control_ckpt,
        prefix_map=lambda k: k if k in own_keys else "control_model." + k)

    missing = own_keys - loaded_base - loaded_ctrl
    # buffers that are recomputed from the config are fine to be missing
    missing = sorted(k for k in missing if not k.startswith(("logvar",)) and "." in k)
    if verbose:
        print(f"[load] base: {len(loaded_base)} tensors ({len(unexp_base)} unused), "
              f"control: {len(loaded_ctrl)} tensors ({len(unexp_ctrl)} unused)")
    if missing:
        raise RuntimeError(f"{len(missing)} weights not found in checkpoints, e.g. {missing[:8]}")

    for name in _HALF_MODULES:
        getattr(model, name).to(dtype)
    model.eval().requires_grad_(False)
    model.control_scales = [1.0] * 13
    return model
