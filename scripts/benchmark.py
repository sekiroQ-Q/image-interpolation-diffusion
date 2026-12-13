"""Measure per-operation cost on this GPU and estimate run_full.sh wall time.

usage: python scripts/benchmark.py [--precision fp32|fp16|both]

Counts the work each stage of run_full.sh does (DDIM steps, textual-inversion
iterations, VAE decodes, CLIP scores) directly from the configs, then
multiplies by measured costs.
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import interp  # noqa: E402,F401
from interp.baseline import Fixes, Interpolator, _resolve_steps, get_step_schedule  # noqa: E402
from interp.model import load_model  # noqa: E402

PAIRS = ("rock noface scar rick_morty wc pika arya bird alien gpt pentagon scream armstrong danny "
         "phoenix gandalf anakin godzilla thanos").split()


def timed(fn, n):
    fn()  # warm-up
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / n


def measure(precision, size=(768, 768)):
    dtype = torch.float16 if precision == "fp16" else torch.float32
    model = load_model(dtype=dtype, verbose=False)
    R = Interpolator(model, autocast=precision == "fp16", verbose=False)
    w, h = size
    img = torch.randint(0, 255, (1, 3, h, w), dtype=torch.uint8, device="cuda")
    c, u = R.encode_text("a photo"), R.encode_text("")
    z = R.encode_image(img.float() / 127.5 - 1)
    cond = {"c_crossattn": [c], "c_concat": None}
    un = {"c_crossattn": [u], "c_concat": None}
    R.sampler.make_schedule(200, ddim_eta=0.1, verbose=False)
    t = torch.tensor([500], device="cuda")
    from interp.baseline import _autocast

    def step():
        with torch.no_grad(), _autocast():
            R.sampler.p_sample_ddim(z, cond, t, index=100, unconditional_guidance_scale=7.5,
                                    unconditional_conditioning=un)
    pose = torch.rand(1, 3, h, w, device="cuda")
    cond_p = {"c_crossattn": [c], "c_concat": [pose]}
    un_p = {"c_crossattn": [u], "c_concat": [pose]}

    def step_pose():
        with torch.no_grad(), _autocast():
            R.sampler.p_sample_ddim(z, cond_p, t, index=100, unconditional_guidance_scale=7.5,
                                    unconditional_conditioning=un_p)
    res = {"step": timed(step, 20), "step_pose": timed(step_pose, 10),
           "decode": timed(lambda: R.decode(z), 5)}
    for tag, fx in (("ti", Fixes()), ("ti_fixed", Fixes(ti_full_grad=True, ti_cond_loss=True, ti_native_res=True))):
        R.fixes = fx
        t0 = time.time()
        R.learn_conditioning(img, img, c, u, 200, 7.5, num_iters=6)
        torch.cuda.synchronize()
        res[tag] = (time.time() - t0) / 6
    ranker = R._ranker_for(("a", "b"))
    x = torch.rand(1, 3, h, w, device="cuda") * 2 - 1
    res["clip"] = timed(lambda: ranker.score(x), 5)
    res["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    del R, model, ranker
    torch.cuda.empty_cache()
    return res


def count_qc(kw, cfg_size):
    """(ddim_steps, decodes, clip_scores) for interpolate_qc with these kwargs."""
    n, ds = kw.get("num_frames", 17), kw.get("ddim_steps", 250)
    mn, mx = _resolve_steps(kw.get("min_steps", .3), ds), _resolve_steps(kw.get("max_steps", .55), ds)
    levels = int(np.log2(n - 1))
    sched = get_step_schedule(mn, mx, levels, "linear")
    nc = kw.get("n_choices", 8)
    steps = dec = 0
    for lv in range(1, levels + 1):
        frames = len(range(2 ** (levels - lv), n - 1, 2 ** (levels - lv + 1)))
        steps += frames * nc * (sched[-lv] - 1)   # faithful sampler runs k-1 steps
        dec += frames * (nc + 1)
        nc = max(nc - 1, 3)
    return steps, dec


def workload():
    """Per stage: list of (pixels_scale, ddim_steps, decodes, clip, ti_iters, uses_pose, fixed_ti)."""
    T1 = dict(num_frames=17, ddim_steps=200, min_steps=.3, max_steps=.55, ddim_eta=.1)
    stages = {"table1": [], "table1_fixed": [], "author": []}
    for p in PAIRS:
        cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", p + ".yaml"), encoding="utf-8"))
        scale = cfg["size"][0] * cfg["size"][1] / (768 * 768)
        kw = dict(cfg["kwargs"])
        ti = kw.get("optimize_cond", 0)
        # table1: ours + interp_denoise (~1400 steps) + DID x2 (~1100 each) + naive (15 decodes)
        s, d = count_qc(dict(kw, **T1), cfg["size"])
        stages["table1"].append((scale, s + 1400 + 2 * 1100, d + 15 + 15 + 30, d - 15, ti, False, False))
        stages["table1_fixed"].append((scale, s, d, d - 15, ti, False, True))
        s, d = count_qc(kw, cfg["size"])
        stages["author"].append((scale, s, d, d - kw.get("num_frames", 17) + 2, ti, cfg["use_pose"], False))
    return stages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--precision", default="both", choices=["fp32", "fp16", "both"])
    args = ap.parse_args()
    precs = ["fp32", "fp16"] if args.precision == "both" else [args.precision]
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    work = workload()
    for prec in precs:
        r = measure(prec)
        print(f"\n[{prec}] per op at 768x768: DDIM step {r['step']*1000:.0f} ms (pose {r['step_pose']*1000:.0f} ms), "
              f"decode {r['decode']*1000:.0f} ms, CLIP {r['clip']*1000:.0f} ms, "
              f"TI iter {r['ti']:.2f} s (fixed {r['ti_fixed']:.2f} s), peak {r['peak_gib']:.1f} GiB")
        total = 0
        for st, items in work.items():
            sec = 0
            for scale, steps, dec, clip, ti, pose, fixed in items:
                sec += scale * (steps * (r["step_pose"] if pose else r["step"]) + dec * r["decode"]) \
                    + clip * r["clip"] + ti * (r["ti_fixed"] if fixed else r["ti"])
            total += sec
            print(f"  {st:<13} {len(items)} pairs  ~{sec / 3600:5.1f} h   "
                  f"({sum(i[1] for i in items) / 1e3:.0f}k DDIM steps)")
        print(f"  {'TOTAL':<13}          ~{total / 3600:5.1f} h")


if __name__ == "__main__":
    main()
