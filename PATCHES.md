# Changes to the vendored reference code

`controlnet/` is a subset of [clintonjwang/ControlNet](https://github.com/clintonjwang/ControlNet)
(commit of 2023-08-09: `cldm/`, `ldm/`, `annotator/openpose`, `models/cldm_v21.yaml`,
`cm.py`, `sample_scripts/`). `cm.py` and `sample_scripts/` are kept untouched for reference;
the runnable port is `interp/baseline.py`.

`scripts/apply_patches.py` applies the changes below. It is idempotent, and it
stops with an error if the upstream text it expects is missing. **No patch
changes the algorithm.** They only make the 2023 code run on a current stack
(Python 3.12, torch 2.12, open_clip 4) and fit in a 6 GB GPU.

| # | file | change | why |
|---|------|--------|-----|
| 1 | `ldm/models/diffusion/ddpm.py`, `ldm/models/autoencoder.py` | `pytorch_lightning` → `ldm/lightning_shim.py` (plain `nn.Module`) | Lightning is only used for training; its import chain (`torchmetrics` → `transformers`) breaks on mismatched `huggingface_hub` versions |
| 2 | `ldm/modules/encoders/modules.py` | optional `transformers` import | only needed by the SD1.x / T5 encoders, which are unused here |
| 3 | same | `open_clip.create_model(..., pretrained=None)` | the text encoder weights are in the SD checkpoint, so this avoids a 3.9 GB ViT-H download |
| 4 | `ldm/modules/diffusionmodules/util.py` | gradient checkpointing via `torch.utils.checkpoint(use_reentrant=False)` | the custom autograd function calls `autograd.grad` on frozen params and crashes; freezing is needed so textual inversion doesn't allocate about 5 GB of weight gradients |
| 5 | `ldm/modules/attention.py` | `F.scaled_dot_product_attention` | fp32 einsum attention at 96×96 latents needs more than 3 GB; SDPA kernels still accumulate in fp32 |
| 6 | `ldm/modules/diffusionmodules/model.py` | VAE attention via SDPA; silence a print | memory |
| 7 | `annotator/openpose/*`, `annotator/util.py` | `scipy.ndimage` import; body model only; checkpoints in `./checkpoints` | `scipy.ndimage.filters` was removed; the hand model and `basicsr` are never used |
| 8 | `cldm/ddim_hacked.py` | silence the per-call prints and the tqdm bar | the sampler is called hundreds of times per sequence |
| 9 | `ldm/modules/encoders/modules.py` | no NLD↔LND permute for open_clip ≥ 3 | open_clip text transformers are now batch-first |
| 10 | `cldm/ddim_hacked.py` | optional batched cond+uncond forward (`sampler.batch_cfg`) | same maths in one pass instead of two (`--no-batch-cfg` restores two passes) |

Other runtime differences from the original setup, handled in `interp/model.py`:

* The model is built directly on the GPU in fp16, and the two public checkpoints are
  streamed in one tensor at a time. The original instead loads one merged fp32 `openpose-sd21.ckpt`,
  which needs about 12 GB of RAM. The noise-schedule buffers are still computed on the CPU in fp32.
* Inference uses fp16 weights with autocast. The original ran in fp32. This is the one
  numerical difference that can't be avoided on a 6 GB GPU.
* The text encoder is parked on the CPU between prompt encodings, which saves 0.7 GB of VRAM.
