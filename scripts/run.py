"""Run the baseline on one or more pairs.

examples
  # the paper's method with the author's settings for this pair
  python scripts/run.py configs/rock.yaml

  # Table 1 ablation (all 5 schemes, settings from the comments in rock.py)
  python scripts/run.py configs/rock.yaml --method table1

  # fast smoke test (9 frames, 3 candidates, 50 TI iterations, 50 DDIM steps)
  python scripts/run.py configs/pika.yaml --quick

  # apply fixes for the code/paper discrepancies (see interp/baseline.py)
  python scripts/run.py configs/rock.yaml --fix all
  python scripts/run.py configs/rock.yaml --fix ddim_offset,clip_normalize

  # override any interpolate_qc keyword
  python scripts/run.py configs/rock.yaml --set num_frames=17 n_choices=4
"""
import argparse
import dataclasses
import os
import pickle
import sys
import time

import numpy as np
import torch
import yaml
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import interp  # noqa: E402,F401  (sets sys.path for the vendored code)
from interp.baseline import Fixes, Interpolator  # noqa: E402
from interp.model import load_model  # noqa: E402

# Table 1 settings, from the commented-out ablation calls in sample_scripts/rock.py
TABLE1 = dict(num_frames=17, ddim_steps=200, min_steps=60, max_steps=110, ddim_eta=.1)
TABLE1_METHODS = {
    "naive": ("interpolate_naive", {}),
    "interp_denoise": ("interpolate_then_diffuse", {}),
    "did": ("interpolate", dict(share_noise=True)),
    "did_noshare": ("interpolate", dict(share_noise=False)),
    "ours": ("interpolate_qc", {}),
}


def parse_value(v):
    return yaml.safe_load(v)


def load_pair(cfg, pairs_dir):
    d = os.path.join(pairs_dir, cfg["name"])
    w, h = cfg["size"]
    ims = []
    for fn in ("img1.png", "img2.png"):
        p = os.path.join(d, fn)
        if not os.path.exists(p):
            sys.exit(f"missing {p}: run scripts/extract_paper_pairs.py or put your own images there")
        ims.append(Image.open(p).convert("RGB").resize((w, h), Image.BICUBIC))
    return ims


def get_poses(cfg, img1, img2, cache_dir):
    path = os.path.join(cache_dir, f"{cfg['name']}_{cfg['size'][0]}x{cfg['size'][1]}_poses.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    from interp.pose import PoseHelper
    ph = PoseHelper()
    fl = cfg.get("pose_filter_largest", True)
    r1, p1 = ph.get_pose(img1, filter_largest=fl)
    r2, p2 = ph.get_pose(img2, filter_largest=fl)
    del ph
    Image.fromarray(r1).save(path.replace(".pkl", "_1.png"))
    Image.fromarray(r2).save(path.replace(".pkl", "_2.png"))
    pickle.dump((p1, p2), open(path, "wb"))
    print(f"[pose] {len(p1['subset'])} / {len(p2['subset'])} people detected")
    return p1, p2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--method", default="ours", choices=list(TABLE1_METHODS) + ["table1"])
    ap.add_argument("--pairs-dir", default=os.path.join(ROOT, "data", "pairs"))
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs"))
    ap.add_argument("--tag", default=None, help="output sub-folder name (default: method[+fixes])")
    ap.add_argument("--fix", default="", help="comma list of Fixes fields, or 'all'")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-pose", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-batch-cfg", action="store_true", help="separate cond/uncond passes like cm.py")
    ap.add_argument("--set", nargs="*", default=[], help="key=value overrides for the method kwargs")
    args = ap.parse_args()

    fields = [f.name for f in dataclasses.fields(Fixes)]
    chosen = fields if args.fix == "all" else [f for f in args.fix.split(",") if f]
    for f in chosen:
        if f not in fields:
            sys.exit(f"unknown fix {f!r}; choose from {fields}")
    fixes = Fixes(**{f: True for f in chosen})
    fix_tag = "" if not chosen else ("+fixed" if args.fix == "all" else "+" + "+".join(chosen))

    cache_dir = os.path.join(args.out, "_cache")
    os.makedirs(cache_dir, exist_ok=True)
    t0 = time.time()
    model = load_model()
    print(f"[load] model ready in {time.time() - t0:.0f}s, "
          f"VRAM {torch.cuda.memory_allocated() / 2**30:.2f} GiB")
    runner = Interpolator(model, fixes=fixes, batch_cfg=not args.no_batch_cfg)

    for cfg_path in args.configs:
        cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
        img1, img2 = load_pair(cfg, args.pairs_dir)
        kw = dict(cfg["kwargs"])
        kw.update(prompt=cfg["prompt"], n_prompt=cfg["n_prompt"])
        if cfg.get("qc_prompts"):
            kw["qc_prompts"] = tuple(cfg["qc_prompts"])
        if args.quick:
            kw.update(num_frames=9, n_choices=3, optimize_cond=min(kw.get("optimize_cond", 0), 50),
                      ddim_steps=50)
        for s in args.set:
            k, v = s.split("=", 1)
            kw[k] = parse_value(v)
        if cfg.get("use_pose") and not args.no_pose:
            kw["controls"] = get_poses(cfg, img1, img2, cache_dir)

        methods = list(TABLE1_METHODS) if args.method == "table1" else [args.method]
        for m in methods:
            fn_name, extra = TABLE1_METHODS[m]
            mkw = dict(kw, **extra)
            if args.method == "table1":
                mkw.update(TABLE1)
                mkw.pop("controls", None)  # Table 1 compares latent schemes only
            ti_iters = mkw.get("optimize_cond", 0)
            if ti_iters:
                w, h = cfg["size"]
                mkw["cond_path"] = os.path.join(
                    cache_dir, f"{cfg['name']}_{w}x{h}_ti{ti_iters}_s{mkw.get('ddim_steps')}"
                               f"_g{mkw.get('guide_scale', 7.5)}_{fixes.ti_tag()}_seed{args.seed}.pt")
            tag = args.tag or (m + fix_tag + ("_quick" if args.quick else ""))
            out_dir = os.path.join(args.out, cfg["name"], tag)
            torch.manual_seed(args.seed)
            np.random.seed(args.seed)
            print(f"\n=== {cfg['name']} / {m} ({fn_name}) -> {out_dir}")
            t1 = time.time()
            getattr(runner, fn_name)(img1, img2, out_dir=out_dir, **mkw)
            dt = time.time() - t1
            print(f"=== done in {dt / 60:.1f} min, peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
            with open(os.path.join(out_dir, "run.yaml"), "w") as f:
                yaml.safe_dump(dict(config=os.path.relpath(cfg_path, ROOT), method=m, seed=args.seed,
                                    quick=args.quick, overrides=args.set, minutes=round(dt / 60, 2)),
                               f, sort_keys=False)


if __name__ == "__main__":
    main()
