"""Apply the compatibility / low-VRAM patches to the vendored ControlNet code.

Idempotent: every patch checks whether it was already applied. Run once after
copying clintonjwang/ControlNet into ./controlnet. None of these patches change
the algorithm; they only (a) make the 2023 code import on Python 3.12 / torch 2.x
and (b) let SD2.1 + ControlNet fit in ~6 GB of VRAM. See PATCHES.md.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1] / "controlnet"


def patch(rel, old, new, count=1):
    p = ROOT / rel
    s = p.read_text(encoding="utf-8")
    if (new and new in s) or (not new and old not in s):
        print(f"[skip] {rel}: already patched")
        return
    if s.count(old) != count:
        sys.exit(f"[FAIL] {rel}: expected {count} occurrence(s) of:\n{old}\nfound {s.count(old)}")
    p.write_text(s.replace(old, new), encoding="utf-8")
    print(f"[ok]   {rel}")


# 1. pytorch_lightning -> shim
patch("ldm/models/diffusion/ddpm.py", "import pytorch_lightning as pl\n",
      "from ldm.lightning_shim import pl  # PATCH: no pytorch_lightning\n")
patch("ldm/models/diffusion/ddpm.py", "from pytorch_lightning.utilities.distributed import rank_zero_only\n",
      "from ldm.lightning_shim import rank_zero_only  # PATCH\n")
patch("ldm/models/autoencoder.py", "import pytorch_lightning as pl\n",
      "from ldm.lightning_shim import pl  # PATCH: no pytorch_lightning\n")

# 2. transformers is only needed by unused encoders -> lazy/optional import
patch("ldm/modules/encoders/modules.py",
      "from transformers import T5Tokenizer, T5EncoderModel, CLIPTokenizer, CLIPTextModel\n",
      "try:  # PATCH: only needed by SD1.x / T5 encoders, unused here\n"
      "    from transformers import T5Tokenizer, T5EncoderModel, CLIPTokenizer, CLIPTextModel\n"
      "except Exception:\n"
      "    T5Tokenizer = T5EncoderModel = CLIPTokenizer = CLIPTextModel = None\n")

# 3. OpenCLIP text encoder: allow version=None so weights come from the SD
#    checkpoint instead of a separate 3.9 GB ViT-H download.
patch("ldm/modules/encoders/modules.py",
      "        model, _, _ = open_clip.create_model_and_transforms(arch, device=torch.device('cpu'), pretrained=version)\n"
      "        del model.visual\n",
      "        # PATCH: pretrained=None -> weights are loaded from the SD checkpoint\n"
      "        model = open_clip.create_model(arch, device=torch.device('cpu'), pretrained=version)\n"
      "        del model.visual\n")

# 4. Gradient checkpointing: the original custom autograd.Function calls
#    autograd.grad on *all* params, which fails when they are frozen (we freeze
#    them so textual inversion does not allocate 5 GB of weight grads).
patch("ldm/modules/diffusionmodules/util.py",
      "    if flag:\n        args = tuple(inputs) + tuple(params)\n        return CheckpointFunction.apply(func, len(inputs), *args)\n",
      "    if flag and torch.is_grad_enabled():  # PATCH: non-reentrant torch checkpoint\n"
      "        import torch.utils.checkpoint as _ckpt\n"
      "        return _ckpt.checkpoint(func, *inputs, use_reentrant=False)\n")

# 5. UNet cross/self attention -> PyTorch SDPA (fp32 einsum attention needs
#    >3 GB at 96x96 latents; SDPA kernels accumulate in fp32 so SD2.1 is safe).
patch("ldm/modules/attention.py",
      "        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> (b h) n d', h=h), (q, k, v))\n\n"
      "        # force cast to fp32 to avoid overflowing\n",
      "        if not exists(mask):  # PATCH: memory-efficient SDPA path\n"
      "            q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h), (q, k, v))\n"
      "            out = F.scaled_dot_product_attention(q, k, v)\n"
      "            return self.to_out(rearrange(out, 'b h n d -> b n (h d)'))\n"
      "        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> (b h) n d', h=h), (q, k, v))\n\n"
      "        # force cast to fp32 to avoid overflowing\n")

# 6. VAE mid-block attention -> SDPA
patch("ldm/modules/diffusionmodules/model.py",
      "        # compute attention\n"
      "        b,c,h,w = q.shape\n"
      "        q = q.reshape(b,c,h*w)\n"
      "        q = q.permute(0,2,1)   # b,hw,c\n"
      "        k = k.reshape(b,c,h*w) # b,c,hw\n"
      "        w_ = torch.bmm(q,k)     # b,hw,hw    w[b,i,j]=sum_c q[b,i,c]k[b,c,j]\n"
      "        w_ = w_ * (int(c)**(-0.5))\n"
      "        w_ = torch.nn.functional.softmax(w_, dim=2)\n\n"
      "        # attend to values\n"
      "        v = v.reshape(b,c,h*w)\n"
      "        w_ = w_.permute(0,2,1)   # b,hw,hw (first hw of k, second of q)\n"
      "        h_ = torch.bmm(v,w_)     # b, c,hw (hw of q) h_[b,c,j] = sum_i v[b,c,i] w_[b,i,j]\n"
      "        h_ = h_.reshape(b,c,h,w)\n",
      "        # PATCH: SDPA instead of an explicit (hw x hw) attention matrix\n"
      "        b,c,h,w = q.shape\n"
      "        q, k, v = (t.reshape(b, 1, c, h*w).transpose(-1, -2) for t in (q, k, v))\n"
      "        h_ = torch.nn.functional.scaled_dot_product_attention(q, k, v)\n"
      "        h_ = h_.transpose(-1, -2).reshape(b, c, h, w)\n")
patch("ldm/modules/diffusionmodules/model.py",
      '    print(f"making attention of type \'{attn_type}\' with {in_channels} in_channels")\n',
      "    pass  # PATCH: silenced\n")

# 7. OpenPose: scipy.ndimage.filters was removed; hand model only on demand;
#    checkpoints live in <repo>/checkpoints.
for f in ("annotator/openpose/body.py", "annotator/openpose/hand.py"):
    patch(f, "from scipy.ndimage.filters import gaussian_filter\n",
          "from scipy.ndimage import gaussian_filter  # PATCH\n")
patch("annotator/openpose/__init__.py", "from .hand import Hand\n", "")
patch("annotator/openpose/__init__.py",
      "        if not os.path.exists(hand_modelpath):\n"
      "            from basicsr.utils.download_util import load_file_from_url\n"
      "            load_file_from_url(body_model_path, model_dir=annotator_ckpts_path)\n"
      "            load_file_from_url(hand_model_path, model_dir=annotator_ckpts_path)\n\n"
      "        self.body_estimation = Body(body_modelpath)\n"
      "        self.hand_estimation = Hand(hand_modelpath)\n",
      "        # PATCH: body model only (hands are never used by the interpolation code)\n"
      "        if not os.path.exists(body_modelpath):\n"
      "            raise FileNotFoundError(f'{body_modelpath} missing: run scripts/download_weights.sh')\n"
      "        self.body_estimation = Body(body_modelpath)\n")
patch("annotator/util.py",
      "annotator_ckpts_path = os.path.join(os.path.dirname(__file__), 'ckpts')\n",
      "annotator_ckpts_path = os.environ.get('ANNOTATOR_CKPTS', os.path.join(os.path.dirname(__file__), '..', '..', 'checkpoints'))  # PATCH\n")
# 9. open_clip >= 3 text transformers are batch-first; the 2023 code permutes to
#    sequence-first (open_clip 2.0.2 layout). Only permute for old versions.
patch("ldm/modules/encoders/modules.py",
      "        x = x.permute(1, 0, 2)  # NLD -> LND\n"
      "        x = self.text_transformer_forward(x, attn_mask=self.model.attn_mask)\n"
      "        x = x.permute(1, 0, 2)  # LND -> NLD\n",
      "        lnd = int(open_clip.__version__.split('.')[0]) < 3  # PATCH: batch-first in open_clip>=3\n"
      "        if lnd: x = x.permute(1, 0, 2)  # NLD -> LND\n"
      "        x = self.text_transformer_forward(x, attn_mask=self.model.attn_mask)\n"
      "        if lnd: x = x.permute(1, 0, 2)  # LND -> NLD\n")

# 8. DDIM sampler prints a line on every call (hundreds per run) -> only if verbose
patch("cldm/ddim_hacked.py",
      "        print(f'Data shape for DDIM sampling is {size}, eta {eta}')\n",
      "        if verbose: print(f'Data shape for DDIM sampling is {size}, eta {eta}')  # PATCH\n")
patch("cldm/ddim_hacked.py",
      "        print(f\"Running DDIM Sampling with {total_steps} timesteps\")\n\n"
      "        iterator = tqdm(time_range, desc='DDIM Sampler', total=total_steps)\n",
      "        # PATCH: silenced (called hundreds of times per interpolation)\n"
      "        iterator = tqdm(time_range, desc='DDIM Sampler', total=total_steps, disable=True)\n")
# 10. Optional speed-up: evaluate cond + uncond in one batched forward pass.
#     Mathematically identical; off unless sampler.batch_cfg = True.
patch("cldm/ddim_hacked.py",
      "        b, *_, device = *x.shape, x.device\n\n"
      "        if unconditional_conditioning is None or unconditional_guidance_scale == 1.:\n"
      "            model_output = self.model.apply_model(x, t, c)\n"
      "        else:\n"
      "            model_t = self.model.apply_model(x, t, c)\n"
      "            model_uncond = self.model.apply_model(x, t, unconditional_conditioning)\n"
      "            model_output = model_uncond + unconditional_guidance_scale * (model_t - model_uncond)\n",
      "        b, *_, device = *x.shape, x.device\n\n"
      "        if unconditional_conditioning is None or unconditional_guidance_scale == 1.:\n"
      "            model_output = self.model.apply_model(x, t, c)\n"
      "        elif getattr(self, 'batch_cfg', False):  # PATCH: one batched forward for cond + uncond\n"
      "            uc = unconditional_conditioning\n"
      "            c_in = {k: (None if c[k] is None else [torch.cat([a, b]) for a, b in zip(c[k], uc[k])]) for k in c}\n"
      "            model_t, model_uncond = self.model.apply_model(torch.cat([x, x]), torch.cat([t, t]), c_in).chunk(2)\n"
      "            model_output = model_uncond + unconditional_guidance_scale * (model_t - model_uncond)\n"
      "        else:\n"
      "            model_t = self.model.apply_model(x, t, c)\n"
      "            model_uncond = self.model.apply_model(x, t, unconditional_conditioning)\n"
      "            model_output = model_uncond + unconditional_guidance_scale * (model_t - model_uncond)\n",
      count=1)
print("done")
