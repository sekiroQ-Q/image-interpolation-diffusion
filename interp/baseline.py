"""Faithful port of the reference implementation (clintonjwang/ControlNet, cm.py).

Method names map to the paper as follows (Sec. 5.1, Table 1):

    interpolate_naive          -> "Interpolate only"
    interpolate_then_diffuse   -> "Interpolate-denoise"
    interpolate(share_noise=True)  -> "Denoise-interpolate-denoise (DID)"
    interpolate(share_noise=False) -> "DID w/o shared noise"
    interpolate_qc             -> "Add noise-interpolate-denoise (ours)" (+ CLIP ranking)

By default every behaviour of the released code is reproduced, including
several places where it differs from the paper text. Each is controlled by a
field of :class:`Fixes` (all ``False`` = faithful):

    ddim_offset   sampler.sample(timesteps=k) starts denoising at DDIM index
                  k-2 (sometimes k-3, float rounding) although noise was added at
                  index k. Fixed: denoise from exactly index k.
    ti_full_grad  textual inversion calls ControlledUnetModel.forward, whose
                  encoder + middle block run under torch.no_grad(), so the
                  embedding only receives gradient through the decoder half.
                  Fixed: use forward_grad (full UNet).
    ti_cond_loss  the TI loss is computed on the classifier-free-*guided* eps
                  (scale 7.5) and the shared negative embedding is optimised
                  too. Fixed: plain ||eps_theta(z_t, c) - eps|| as in the paper;
                  the negative prompt embedding is left untouched.
    ti_native_res TI augmentation crops to 512x512 regardless of the working
                  resolution/aspect (e.g. 768x448). Fixed: crop to image size.
    clip_normalize  CLIP sees [-1,1] images without CLIP normalisation.

Precision: the original ran sampling in fp32. Here weights are fp16 with
autocast (needed for 6 GB GPUs); the schedule arithmetic stays fp32. The
conditional and unconditional passes are batched (``batch_cfg``), which is
mathematically identical to the original's two separate passes.
"""
import dataclasses
import os
import shutil
import time

import numpy as np
import torch
import yaml
from PIL import Image
from torchvision import transforms

from cldm.ddim_hacked import DDIMSampler

from .clip_rank import ClipRanker
from .pose import interp_poses


@dataclasses.dataclass
class Fixes:
    ddim_offset: bool = False
    ti_full_grad: bool = False
    ti_cond_loss: bool = False
    ti_native_res: bool = False
    clip_normalize: bool = False

    def ti_tag(self):
        flags = [n for n in ("ti_full_grad", "ti_cond_loss", "ti_native_res") if getattr(self, n)]
        return "faithful" if not flags else "+".join(flags)


# ----------------------------------------------------------------- helpers ---
def get_step_schedule(min_steps, max_steps, num_levels, schedule_type='convex'):
    diff = max_steps - min_steps
    if schedule_type == 'concave':
        return [0] + [int(diff * x ** .5) + min_steps for x in np.linspace(0, 1, num_levels)]
    elif schedule_type == 'convex':
        return [0] + [int(diff * x ** 2) + min_steps for x in np.linspace(0, 1, num_levels)]
    elif schedule_type == 'linear':
        return [0] + [int(x) for x in np.linspace(min_steps, max_steps, num_levels)]
    raise ValueError(schedule_type)


def interpolate_linear(p0, p1, frac):
    return p0 + (p1 - p0) * frac


@torch.no_grad()
def slerp(p0, p1, fract_mixing: float):
    """Spherical interpolation treating the whole tensor as one vector (from latentblending)."""
    recast = p0.dtype
    p0, p1 = p0.double(), p1.double()
    norm = torch.linalg.norm(p0) * torch.linalg.norm(p1)
    eps = 1e-7
    dot = (torch.sum(p0 * p1) / norm).clamp(-1 + eps, 1 - eps)
    theta_0 = torch.arccos(dot)
    sin_theta_0 = torch.sin(theta_0)
    theta_t = theta_0 * fract_mixing
    s0 = torch.sin(theta_0 - theta_t) / sin_theta_0
    s1 = torch.sin(theta_t) / sin_theta_0
    return (p0 * s0 + p1 * s1).to(recast)


def to_uint8_tensor(img, device='cuda'):
    if isinstance(img, Image.Image):
        return torch.tensor(np.array(img.convert('RGB'))).permute(2, 0, 1).unsqueeze(0).to(device)
    return img


def save_image(x_m11, path):
    x = (x_m11.permute(0, 2, 3, 1).float() * 127.5 + 127.5).cpu().numpy().clip(0, 255).astype(np.uint8)
    Image.fromarray(x[0]).save(path)


def _resolve_steps(v, ddim_steps):
    return int(ddim_steps * v) if v < 1 else int(v)


_AUTOCAST = [True]


def _autocast():
    """fp16 autocast, or a no-op when the model runs in fp32 (--precision fp32)."""
    return torch.autocast('cuda', dtype=torch.float16, enabled=_AUTOCAST[0])


# ------------------------------------------------------------- interpolator ---
class Interpolator:
    def __init__(self, model, fixes: Fixes = None, verbose=True, batch_cfg=True, autocast=True):
        _AUTOCAST[0] = autocast
        self.model = model
        self.sampler = DDIMSampler(model)
        # cond + uncond in one forward pass (patch 10); same maths, faster
        self.sampler.batch_cfg = batch_cfg
        self.fixes = fixes or Fixes()
        self.verbose = verbose
        self._ranker = None
        self._ranker_key = None

    def log(self, *a):
        if self.verbose:
            print(*a, flush=True)

    # ---- text / latents ---------------------------------------------------
    @torch.no_grad()
    def encode_text(self, prompt):
        """Encode on GPU, then park the 350M-param text encoder on the CPU again."""
        enc = self.model.cond_stage_model
        enc.to('cuda'); enc.device = 'cuda'
        with _autocast():
            c = self.model.get_learned_conditioning([prompt if prompt is not None else ""])
        enc.to('cpu'); enc.device = 'cpu'
        torch.cuda.empty_cache()
        return c.float()

    @torch.no_grad()
    def encode_image(self, x_m11):
        with _autocast():
            return self.model.get_first_stage_encoding(self.model.encode_first_stage(x_m11)).float()

    @torch.no_grad()
    def decode(self, z):
        with _autocast():
            return self.model.decode_first_stage(z).float()

    def _ranker_for(self, qc_prompts):
        key = (tuple(qc_prompts), self.fixes.clip_normalize)
        if self._ranker_key != key:
            self._ranker = None
            torch.cuda.empty_cache()
            self._ranker = ClipRanker(*qc_prompts, normalize=self.fixes.clip_normalize)
            self._ranker_key = key
        return self._ranker

    # ---- textual inversion (Sec. 4.2; cm.learn_conditioning) --------------
    def learn_conditioning(self, img1, img2, cond_base, uncond_base, ddim_steps, guide_scale,
                           num_iters=200, cond_lr=1e-4):
        fx = self.fixes
        size = tuple(img1.shape[-2:]) if fx.ti_native_res else (512, 512)
        augment = transforms.Compose([
            transforms.ColorJitter(brightness=0.1, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomResizedCrop(size=size, scale=(0.7, 1.0)),
        ])
        ldm = self.model
        cond1 = cond_base.detach().clone().requires_grad_(True)
        cond2 = cond_base.detach().clone().requires_grad_(True)
        uncond = uncond_base.detach().clone().requires_grad_(not fx.ti_cond_loss)
        params = [cond1, cond2] + ([] if fx.ti_cond_loss else [uncond])
        optimizer = torch.optim.Adam(params, lr=cond_lr)
        T = ddim_steps
        self.sampler.make_schedule(T, verbose=False)
        un_cond = {"c_crossattn": [uncond], 'c_concat': None}
        t0 = time.time()
        for it in range(num_iters):
            L1 = self.encode_image(augment(img1).float() / 127.5 - 1.0)
            L2 = self.encode_image(augment(img2).float() / 127.5 - 1.0)
            u = np.random.randint(T // 3, 2 * T // 3)
            t_u = int(self.sampler.ddim_timesteps[u])
            tu = torch.tensor([t_u], device='cuda', dtype=torch.long)
            losses = []
            for c, L in ((cond1, L1), (cond2, L2)):
                noise = torch.randn_like(L)
                x_t = ldm.sqrt_alphas_cumprod[t_u] * L + ldm.sqrt_one_minus_alphas_cumprod[t_u] * noise
                cond = {"c_crossattn": [c], 'c_concat': None}
                with _autocast():
                    if fx.ti_cond_loss:
                        eps = ldm.apply_model(x_t, tu, cond, with_grad=fx.ti_full_grad)
                    elif fx.ti_full_grad:
                        e_c = ldm.apply_model(x_t, tu, cond, with_grad=True)
                        e_u = ldm.apply_model(x_t, tu, un_cond, with_grad=True)
                        eps = e_u + guide_scale * (e_c - e_u)
                    else:  # exactly what cm.py does
                        eps = self.sampler.pred_eps(x_t, cond, tu, unconditional_guidance_scale=guide_scale,
                                                    unconditional_conditioning=un_cond)
                loss = (eps.float() - noise).pow(2).mean()
                loss.backward()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                losses.append(loss.item())
            if self.verbose and (it % 50 == 0 or it == num_iters - 1):
                self.log(f"  [TI] iter {it:4d}/{num_iters}  loss {losses[0]:.4f} {losses[1]:.4f}  "
                         f"({time.time() - t0:.0f}s)")
        return cond1.detach(), cond2.detach(), uncond.detach()

    def _setup_conditioning(self, img1, img2, prompt, n_prompt, optimize_cond, cond_path, cond_lr,
                            ddim_steps, guide_scale):
        if cond_path and os.path.exists(cond_path):
            assert optimize_cond > 0
            cond1, cond2, uncond = torch.load(cond_path, map_location='cuda')
            self.log(f"[TI] loaded cached embeddings {cond_path}")
            return cond1, cond2, uncond
        cond1 = self.encode_text(prompt)
        uncond = self.encode_text(n_prompt)
        cond2 = cond1
        if optimize_cond:
            self.log(f"[TI] optimising embeddings for {optimize_cond} iterations ({self.fixes.ti_tag()})")
            cond1, cond2, uncond = self.learn_conditioning(img1, img2, cond1, uncond, ddim_steps,
                                                           guide_scale, num_iters=optimize_cond,
                                                           cond_lr=cond_lr)
            if cond_path:
                os.makedirs(os.path.dirname(os.path.abspath(cond_path)), exist_ok=True)
                torch.save((cond1, cond2, uncond), cond_path)
        return cond1, cond2, uncond

    # ---- denoising ----------------------------------------------------------
    @torch.no_grad()
    def _denoise_from(self, x, cond, un_cond, start_index, ddim_steps, guide_scale, ddim_eta, shape):
        """Denoise a latent that was noised at DDIM index ``start_index`` down to x_0."""
        if not self.fixes.ddim_offset:  # faithful: identical call to cm.py
            with _autocast():
                samples, _ = self.sampler.sample(ddim_steps, 1, shape, cond, verbose=False, eta=ddim_eta,
                                                 x_T=x, timesteps=start_index,
                                                 unconditional_guidance_scale=guide_scale,
                                                 unconditional_conditioning=un_cond)
            return samples.float()
        self.sampler.make_schedule(ddim_steps, ddim_eta=ddim_eta, verbose=False)
        ts = self.sampler.ddim_timesteps
        for index in range(start_index, -1, -1):
            t = torch.full((1,), int(ts[index]), device='cuda', dtype=torch.long)
            with _autocast():
                x, _ = self.sampler.p_sample_ddim(x, cond, t, index=index,
                                                  unconditional_guidance_scale=guide_scale,
                                                  unconditional_conditioning=un_cond)
            x = x.float()
        return x

    def _pose_control(self, controls, frac, hw):
        pose_md1, pose_md2 = controls
        pose_img = interp_poses(pose_md1, pose_md2, alpha=frac, shape=hw).transpose(2, 0, 1)
        return torch.from_numpy(pose_img).float().cuda().unsqueeze(0) / 255.0

    @staticmethod
    def _prepare_out(out_dir, img1, img2, num_frames):
        shutil.rmtree(out_dir, ignore_errors=True)
        os.makedirs(out_dir)
        if isinstance(img1, Image.Image):
            img1.save(f'{out_dir}/{0:03d}.png')
            img2.save(f'{out_dir}/{num_frames - 1:03d}.png')

    def _dump_args(self, out_dir, **kw):
        kw['fixes'] = dataclasses.asdict(self.fixes)
        with open(f'{out_dir}/args.yaml', 'w') as f:
            yaml.safe_dump(kw, f, sort_keys=False)

    # ---- "Interpolate only" ---------------------------------------------------
    @torch.no_grad()
    def interpolate_naive(self, img1, img2, num_frames, out_dir='blend', **_):
        self._prepare_out(out_dir, img1, img2, num_frames)
        img1, img2 = to_uint8_tensor(img1), to_uint8_tensor(img2)
        L1 = self.encode_image(img1.float() / 127.5 - 1.0)
        L2 = self.encode_image(img2.float() / 127.5 - 1.0)
        for frame_ix in range(1, num_frames - 1):
            latent = slerp(L1, L2, frame_ix / (num_frames - 1))
            save_image(self.decode(latent), f'{out_dir}/{frame_ix:03d}.png')
        self._dump_args(out_dir, method='naive', num_frames=num_frames)

    # ---- latent stack with (optionally) shared noise ---------------------------
    def get_latent_stack(self, img1_m11, img2_m11, timesteps, share_noise=True):
        ldm = self.model
        latents1 = [self.encode_image(img1_m11)]
        latents2 = [self.encode_image(img2_m11)]
        t_prev = None
        for t_now in timesteps[1:]:
            noise = torch.randn_like(latents1[-1])
            latents1.append(self.add_more_noise(latents1[-1], noise, t_now, t_prev))
            if not share_noise:
                noise = torch.randn_like(latents2[-1])
            latents2.append(self.add_more_noise(latents2[-1], noise, t_now, t_prev))
            t_prev = t_now
        return latents1, latents2

    def add_more_noise(self, latents, noise, t2, t1=None):
        ldm = self.model
        if t1 is None:
            return ldm.sqrt_alphas_cumprod[t2] * latents + ldm.sqrt_one_minus_alphas_cumprod[t2] * noise
        a1, sig1 = ldm.sqrt_alphas_cumprod[t1], ldm.sqrt_one_minus_alphas_cumprod[t1]
        a2, sig2 = ldm.sqrt_alphas_cumprod[t2], ldm.sqrt_one_minus_alphas_cumprod[t2]
        scale = a2 / a1
        sigma = (sig2 ** 2 - (scale * sig1) ** 2).sqrt()
        return scale * latents + sigma * noise

    # ---- "Interpolate-denoise" -------------------------------------------------
    def interpolate_then_diffuse(self, img1, img2, num_frames, controls=None, min_steps=.25, max_steps=.5,
                                 prompt=None, n_prompt=None, ddim_steps=250, guide_scale=7.5,
                                 schedule_type='linear', optimize_cond=0, cond_path=None, cond_lr=1e-4,
                                 ddim_eta=0., out_dir='blend', **_):
        min_steps, max_steps = _resolve_steps(min_steps, ddim_steps), _resolve_steps(max_steps, ddim_steps)
        self._prepare_out(out_dir, img1, img2, num_frames)
        img1, img2 = to_uint8_tensor(img1), to_uint8_tensor(img2)
        self.model.control_scales = [1] * 13
        cond1, cond2, uncond = self._setup_conditioning(img1, img2, prompt, n_prompt, optimize_cond,
                                                        cond_path, cond_lr, ddim_steps, guide_scale)
        cond = {"c_crossattn": [cond1], 'c_concat': None}
        un_cond = {"c_crossattn": [uncond], 'c_concat': None}
        hw = img1.shape[-2:]
        img1, img2 = img1.float() / 127.5 - 1.0, img2.float() / 127.5 - 1.0
        self.sampler.make_schedule(ddim_steps, ddim_eta=ddim_eta, verbose=False)
        step_schedule = get_step_schedule(min_steps, max_steps, (num_frames + 1) // 2, schedule_type)
        timestep_schedule = [int(self.sampler.ddim_timesteps[s]) for s in step_schedule]
        latents1, latents2 = self.get_latent_stack(img1, img2, timestep_schedule)
        shape = latents1[0].shape[-3:]
        self._dump_args(out_dir, method='interpolate_then_diffuse', prompt=prompt, n_prompt=n_prompt,
                        ddim_steps=ddim_steps, guide_scale=guide_scale, step_schedule=step_schedule,
                        cond_steps=optimize_cond, ddim_eta=ddim_eta)
        for frame_ix in range(1, num_frames - 1):
            frac = frame_ix / (num_frames - 1)
            f = min(frame_ix, num_frames - frame_ix - 1)
            latent = slerp(latents1[f], latents2[f], frac)
            if controls is not None:
                cond["c_concat"] = un_cond["c_concat"] = [self._pose_control(controls, frac, hw)]
            if optimize_cond:
                cond["c_crossattn"] = [interpolate_linear(cond1, cond2, frac)]
            samples = self._denoise_from(latent, cond, un_cond, step_schedule[f], ddim_steps, guide_scale,
                                         ddim_eta, shape)
            save_image(self.decode(samples), f'{out_dir}/{frame_ix:03d}.png')

    # ---- "Denoise-interpolate-denoise" (cm.interpolate) ----------------------------
    def interpolate(self, img1, img2, controls=None, prompt=None, n_prompt=None, min_steps=.25, max_steps=.5,
                    ddim_steps=250, num_frames=17, guide_scale=7.5, schedule_type='linear', optimize_cond=0,
                    latent_interp='spherical', cond_interp='spherical', cond_path=None, cond_lr=1e-4, bias=0,
                    retroactive_interp=True, share_noise=True, ddim_eta=0., out_dir='blend', **_):
        min_steps, max_steps = _resolve_steps(min_steps, ddim_steps), _resolve_steps(max_steps, ddim_steps)
        self._prepare_out(out_dir, img1, img2, num_frames)
        img1, img2 = to_uint8_tensor(img1), to_uint8_tensor(img2)
        self.model.control_scales = [1] * 13
        cond1, cond2, uncond = self._setup_conditioning(img1, img2, prompt, n_prompt, optimize_cond,
                                                        cond_path, cond_lr, ddim_steps, guide_scale)
        cond = {"c_crossattn": [cond1], 'c_concat': None}
        un_cond = {"c_crossattn": [uncond], 'c_concat': None}
        hw = img1.shape[-2:]
        img1, img2 = img1.float() / 127.5 - 1.0, img2.float() / 127.5 - 1.0
        num_levels = int(np.log2(num_frames - 1))
        assert np.log2(num_frames - 1) % 1 < 1e-5, "num_frames must be 2^k + 1"
        self.sampler.make_schedule(ddim_steps, ddim_eta=ddim_eta, verbose=False)
        step_schedule = get_step_schedule(min_steps, max_steps, num_levels, schedule_type)
        timesteps = self.sampler.ddim_timesteps
        timestep_schedule = [int(timesteps[s]) for s in step_schedule]
        latents1, latents2 = self.get_latent_stack(img1, img2, timestep_schedule, share_noise=share_noise)
        latents = [None] * num_frames
        self._dump_args(out_dir, method='interpolate', prompt=prompt, n_prompt=n_prompt, ddim_steps=ddim_steps,
                        guide_scale=guide_scale, step_schedule=step_schedule, bias=bias,
                        retroactive_interp=retroactive_interp, share_noise=share_noise, ddim_eta=ddim_eta,
                        cond_steps=optimize_cond)
        interp_lat = interpolate_linear if latent_interp == 'linear' else slerp
        for level in range(1, num_levels + 1):
            cur_ix, prev_ix = step_schedule[-level], step_schedule[-level - 1]
            latents[0], latents[-1] = latents1[-level], latents2[-level]
            df = 2 ** (num_levels - level)
            for frame_ix in range(df, num_frames - 1, df * 2):
                frac = .5
                if frame_ix - df == 0:
                    frac -= bias
                if frame_ix + df == num_frames - 1:
                    frac += bias
                latents[frame_ix] = interp_lat(latents[frame_ix - df], latents[frame_ix + df], frac)
            if retroactive_interp:
                n = num_frames
                if level == 2:
                    latents[n // 2] = interp_lat(latents[n // 4], latents[3 * n // 4], .5)
                if level == 3:
                    latents[n // 4] = interp_lat(latents[n // 8], latents[3 * n // 8], .5)
                    latents[n // 2] = interp_lat(latents[3 * n // 8], latents[5 * n // 8], .5)
                    latents[3 * n // 4] = interp_lat(latents[5 * n // 8], latents[7 * n // 8], .5)
            for frame_ix in range(df, num_frames - 1, df):
                frac = frame_ix / (num_frames - 1)
                if controls is not None:
                    cond["c_concat"] = un_cond["c_concat"] = [self._pose_control(controls, frac, hw)]
                if optimize_cond:
                    cond["c_crossattn"] = [interpolate_linear(cond1, cond2, frac) if cond_interp == 'linear'
                                           else slerp(cond1, cond2, frac)]
                x = latents[frame_ix]
                for i, t in enumerate(np.flip(timesteps[prev_ix:cur_ix])):
                    index = cur_ix - i - 1
                    ts = torch.tensor([int(t)], device='cuda', dtype=torch.long)
                    with torch.no_grad(), _autocast():
                        x = self.sampler.p_sample_ddim(x, cond, ts, index=index,
                                                       unconditional_guidance_scale=guide_scale,
                                                       unconditional_conditioning=un_cond)[0]
                    x = x.float()
                latents[frame_ix] = x
        for frame_ix in range(1, num_frames - 1):
            save_image(self.decode(latents[frame_ix]), f'{out_dir}/{frame_ix:03d}.png')

    # ---- the paper's method (cm.interpolate_qc) ------------------------------------
    def interpolate_qc(self, img1, img2, n_choices=8, qc_prompts=None, controls=None, scale_control=1.5,
                       prompt=None, n_prompt=None, min_steps=.3, max_steps=.55, ddim_steps=250, num_frames=17,
                       guide_scale=7.5, schedule_type='linear', optimize_cond=0, latent_interp='spherical',
                       cond_interp='spherical', cond_path=None, cond_lr=1e-4, bias=0, ddim_eta=0,
                       out_dir='blend', save_candidates=False, **_):
        """Tree-structured add-noise / interpolate / denoise with CLIP selection.

        qc_prompts=None -> no ranking: the first candidate is kept (the original
        asks for a choice on stdin instead; not useful for batch runs).
        """
        min_steps, max_steps = _resolve_steps(min_steps, ddim_steps), _resolve_steps(max_steps, ddim_steps)
        self._prepare_out(out_dir, img1, img2, num_frames)
        img1, img2 = to_uint8_tensor(img1), to_uint8_tensor(img2)
        ldm = self.model
        if not scale_control:
            ldm.control_scales = [1] * 13
        cond1, cond2, uncond = self._setup_conditioning(img1, img2, prompt, n_prompt, optimize_cond,
                                                        cond_path, cond_lr, ddim_steps, guide_scale)
        cond = {"c_crossattn": [cond1], 'c_concat': None}
        un_cond = {"c_crossattn": [uncond], 'c_concat': None}
        ranker = self._ranker_for(qc_prompts) if qc_prompts is not None else None

        num_levels = int(np.log2(num_frames - 1))
        assert np.log2(num_frames - 1) % 1 < 1e-5, "num_frames must be 2^k + 1"
        self.sampler.make_schedule(ddim_steps, ddim_eta=ddim_eta, verbose=False)
        step_schedule = get_step_schedule(min_steps, max_steps, num_levels, schedule_type)
        timesteps = self.sampler.ddim_timesteps
        hw = img1.shape[-2:]
        final_latents = [None] * num_frames
        final_latents[0] = self.encode_image(img1.float() / 127.5 - 1.0)
        final_latents[-1] = self.encode_image(img2.float() / 127.5 - 1.0)
        shape = final_latents[0].shape[-3:]
        self._dump_args(out_dir, method='interpolate_qc', prompt=prompt, n_prompt=n_prompt,
                        qc_prompts=list(qc_prompts) if qc_prompts else None, n_choices=n_choices,
                        ddim_steps=ddim_steps, guide_scale=guide_scale, step_schedule=step_schedule, bias=bias,
                        ddim_eta=ddim_eta, scale_control=scale_control, cond_steps=optimize_cond,
                        use_pose=controls is not None)
        interp_lat = interpolate_linear if latent_interp == 'linear' else slerp
        t_start = time.time()
        for level in range(1, num_levels + 1):
            cur_step = step_schedule[-level]
            t = int(timesteps[cur_step])
            df = 2 ** (num_levels - level)
            for frame_ix in range(df, num_frames - 1, df * 2):
                frac = frame_ix / (num_frames - 1)
                if scale_control:  # ramps from 1 at the ends to scale_control in the middle
                    ldm.control_scales = [scale_control - 2 * abs(frac - .5) * (scale_control - 1)] * 13
                if controls is not None:
                    cond["c_concat"] = un_cond["c_concat"] = [self._pose_control(controls, frac, hw)]
                if optimize_cond:
                    cond["c_crossattn"] = [interpolate_linear(cond1, cond2, frac) if cond_interp == 'linear'
                                           else slerp(cond1, cond2, frac)]
                latent_frac = .5
                if frame_ix - df == 0:
                    latent_frac -= bias
                if frame_ix + df == num_frames - 1:
                    latent_frac += bias

                candidates, scores = [], []
                for choice_ix in range(n_choices if ranker is not None else 1):
                    noise = torch.randn_like(final_latents[0])
                    l1 = ldm.sqrt_alphas_cumprod[t] * final_latents[frame_ix - df] + \
                        ldm.sqrt_one_minus_alphas_cumprod[t] * noise
                    l2 = ldm.sqrt_alphas_cumprod[t] * final_latents[frame_ix + df] + \
                        ldm.sqrt_one_minus_alphas_cumprod[t] * noise
                    noisy_latent = interp_lat(l1, l2, latent_frac)
                    samples = self._denoise_from(noisy_latent, cond, un_cond, cur_step, ddim_steps, guide_scale,
                                                 ddim_eta, shape)
                    candidates.append(samples)
                    if ranker is not None:
                        image = self.decode(samples)
                        scores.append(ranker.score(image)[0])
                        if save_candidates:
                            save_image(image, f'{out_dir}/{frame_ix:03d}_{choice_ix}.png')
                choice = int(np.argmax(scores)) if scores else 0
                final_latents[frame_ix] = candidates[choice]
                save_image(self.decode(candidates[choice]), f'{out_dir}/{frame_ix:03d}.png')
            self.log(f"  level {level}/{num_levels}: t={t} (step {cur_step}), {len(range(df, num_frames - 1, df * 2))}"
                     f" frame(s) x {n_choices if ranker else 1} cand.  [{time.time() - t_start:.0f}s]")
            n_choices = max(n_choices - 1, 3)  # fewer candidates at finer levels
