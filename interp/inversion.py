"""Improvement 1: DDIM inversion in place of random noise.

The baseline (``interpolate_qc``) noises each parent latent with *random*
noise, blends, and denoises, so every frame is a fresh random draw: neighbours
can drift apart and many candidates are needed for CLIP to pick from.

Here each input image is instead mapped to a noisy latent by running the
deterministic DDIM sampler backwards (DDIM inversion), with its own
conditioning. Denoising that latent with the same conditioning gives the image
back, so the endpoints are reconstructed rather than approximated. Frame ``f``
is then

    z_K(f) = slerp(inv(img1), inv(img2), f)        (K = inversion depth)
    c(f)   = slerp(c1, c2, f)                      (textual-inversion embeddings)
    frame  = DDIM_denoise(z_K(f), c(f))            (eta = 0, deterministic)

No randomness, no candidate search, and frames are computed independently, so
they can be batched.

Settings (keywords of :meth:`InvInterpolator.interpolate_inv`):
    inv_depth    fraction of the DDIM trajectory to invert (1.0 = pure noise).
                 Shallower keeps more of the input layout; deeper morphs more freely.
    inv_steps    DDIM steps for the full trajectory (inversion uses
                 ``inv_depth * inv_steps`` of them). 50 is accurate for inversion.
    inv_guide    guidance during inversion. 1 (no CFG) inverts exactly; CFG > 1
                 makes inversion drift.
    dec_guide    guidance during denoising. 1 matches the inversion, so frames
                 next to the endpoints stay close to them.
    batch        frames denoised per forward pass.

Textual inversion, pose control and ``ddim_steps``/``guide_scale`` (which only
set up textual inversion here) are shared with the baseline, so cached
embeddings from baseline runs are reused.
"""
import contextlib
import time

import numpy as np
import torch

from .attn_interp import AttnInterp
from .baseline import Interpolator, _autocast, interpolate_linear, save_image, slerp, to_uint8_tensor


class InvInterpolator(Interpolator):

    def _eps(self, x, t, cond, un_cond, guide):
        """Noise prediction with optional classifier-free guidance (batched)."""
        if guide == 1 or un_cond is None:
            return self.model.apply_model(x, t, cond)
        c_in = {k: (None if cond[k] is None else [torch.cat([a, b]) for a, b in zip(cond[k], un_cond[k])])
                for k in cond}
        e_c, e_u = self.model.apply_model(torch.cat([x, x]), torch.cat([t, t]), c_in).chunk(2)
        return e_u + guide * (e_c - e_u)

    def _alphas(self):
        s = self.sampler
        a = torch.as_tensor(np.asarray(s.ddim_alphas.cpu() if torch.is_tensor(s.ddim_alphas) else s.ddim_alphas),
                            dtype=torch.float64)
        a_prev = torch.as_tensor(np.asarray(s.ddim_alphas_prev), dtype=torch.float64)
        return a, a_prev

    @torch.no_grad()
    def ddim_invert(self, z0, cond, un_cond, n_steps, guide=1.0):
        """Run DDIM (eta=0) backwards for ``n_steps`` schedule steps. Returns x at index n_steps-1."""
        a, a_prev = self._alphas()
        ts = self.sampler.ddim_timesteps
        x = z0
        for i in range(n_steps):
            t = torch.full((x.shape[0],), int(ts[i]), device='cuda', dtype=torch.long)
            with _autocast():
                eps = self._eps(x, t, cond, un_cond, guide).float()
            # invert x_prev = sqrt(a_prev) x0 + sqrt(1-a_prev) eps  ->  x = sqrt(a) x0 + sqrt(1-a) eps
            x0 = (x - (1 - a_prev[i]).sqrt().item() * eps) / a_prev[i].sqrt().item()
            x = a[i].sqrt().item() * x0 + (1 - a[i]).sqrt().item() * eps
        return x

    @torch.no_grad()
    def ddim_denoise(self, x, cond, un_cond, n_steps, guide=1.0, step_hook=None):
        """DDIM (eta=0) from index n_steps-1 down to x_0; the exact inverse of :meth:`ddim_invert`.

        ``step_hook(k)`` is called before the k-th denoising step (k = 0 is the noisiest)."""
        a, a_prev = self._alphas()
        ts = self.sampler.ddim_timesteps
        for i in range(n_steps - 1, -1, -1):
            if step_hook is not None:
                step_hook(n_steps - 1 - i)
            t = torch.full((x.shape[0],), int(ts[i]), device='cuda', dtype=torch.long)
            with _autocast():
                eps = self._eps(x, t, cond, un_cond, guide).float()
            x0 = (x - (1 - a[i]).sqrt().item() * eps) / a[i].sqrt().item()
            x = a_prev[i].sqrt().item() * x0 + (1 - a_prev[i]).sqrt().item() * eps
        return x

    @staticmethod
    def _cond(crossattn, concat):
        return {"c_crossattn": [crossattn], "c_concat": None if concat is None else [concat]}

    def interpolate_inv(self, img1, img2, num_frames=17, controls=None, scale_control=1.5, prompt=None,
                        n_prompt=None, ddim_steps=250, guide_scale=7.5, optimize_cond=0, cond_path=None,
                        cond_lr=1e-4, cond_interp='spherical', inv_depth=0.6, inv_steps=50, inv_guide=1.0,
                        dec_guide=1.0, batch=4, attn_mix=0., attn_steps=1.0, out_dir='blend', check_recon=True,
                        **_):
        self._prepare_out(out_dir, img1, img2, num_frames)
        img1, img2 = to_uint8_tensor(img1), to_uint8_tensor(img2)
        ldm = self.model
        cond1, cond2, uncond = self._setup_conditioning(img1, img2, prompt, n_prompt, optimize_cond,
                                                        cond_path, cond_lr, ddim_steps, guide_scale)
        hw = img1.shape[-2:]
        z1 = self.encode_image(img1.float() / 127.5 - 1.0)
        z2 = self.encode_image(img2.float() / 127.5 - 1.0)
        self.sampler.make_schedule(inv_steps, ddim_eta=0., verbose=False)
        K = max(1, int(round(inv_depth * inv_steps)))
        self._dump_args(out_dir, method='interpolate_inv', prompt=prompt, n_prompt=n_prompt,
                        num_frames=num_frames, inv_depth=inv_depth, inv_steps=inv_steps, inv_guide=inv_guide,
                        dec_guide=dec_guide, cond_steps=optimize_cond, ti_ddim_steps=ddim_steps,
                        ti_guide_scale=guide_scale, scale_control=scale_control, attn_mix=attn_mix,
                        attn_steps=attn_steps,
                        use_pose=controls is not None)

        def control_for(frac):
            if controls is None:
                return None
            ldm.control_scales = [(scale_control - 2 * abs(frac - .5) * (scale_control - 1))
                                  if scale_control else 1] * 13
            return self._pose_control(controls, frac, hw)

        def cond_for(frac):
            if not optimize_cond:
                return cond1
            return interpolate_linear(cond1, cond2, frac) if cond_interp == 'linear' else slerp(cond1, cond2, frac)

        t0 = time.time()
        inv = []
        for z, frac in ((z1, 0.), (z2, 1.)):
            ctrl = control_for(frac)
            c, u = self._cond(cond_for(frac), ctrl), self._cond(uncond, ctrl)
            inv.append(self.ddim_invert(z, c, u, K, inv_guide))
        self.log(f"  inverted both images to step {K}/{inv_steps} (t={int(self.sampler.ddim_timesteps[K - 1])}) "
                 f"[{time.time() - t0:.0f}s]")

        if check_recon:  # how well does denoising the inversion give the input back?
            ctrl = control_for(0.)
            rec = self.ddim_denoise(inv[0], self._cond(cond_for(0.), ctrl), self._cond(uncond, ctrl), K, dec_guide)
            err = (self.decode(rec) - (img1.float() / 127.5 - 1.0)).abs().mean().item() * 127.5
            self.log(f"  reconstruction of image 1: mean abs error {err:.1f}/255")

        fracs = [i / (num_frames - 1) for i in range(1, num_frames - 1)]
        # control scale is one value per forward pass, so with pose go one frame at a time
        size = 1 if controls is not None else batch
        chunks = [fracs[b:b + size] for b in range(0, len(fracs), size)]
        attn = AttnInterp(ldm.model.diffusion_model, mix=attn_mix) if attn_mix > 0 else None
        n_attn = int(round(attn_steps * K))
        with attn if attn is not None else contextlib.nullcontext():
            for ch in chunks:
                # with attention interpolation the endpoints are denoised in the same batch (first two)
                fs = ([0., 1.] if attn is not None else []) + ch
                ends = [inv[0], inv[1]] if attn is not None else []
                x = torch.cat(ends + [slerp(inv[0], inv[1], f) for f in ch])
                ctrls = [control_for(f) for f in fs]
                ctrl = None if ctrls[0] is None else torch.cat(ctrls)
                c = self._cond(torch.cat([cond_for(f) for f in fs]), ctrl)
                u = self._cond(uncond.expand(len(fs), -1, -1), ctrl)

                def hook(k, ch=ch):
                    attn.alphas = ch if k < n_attn else None

                out = self.ddim_denoise(x, c, u, K, dec_guide, step_hook=hook if attn is not None else None)
                out = out[len(fs) - len(ch):]
                for j, f in enumerate(ch):
                    save_image(self.decode(out[j:j + 1]), f'{out_dir}/{round(f * (num_frames - 1)):03d}.png')
        self.log(f"  {len(fracs)} frames denoised [{time.time() - t0:.0f}s]")
