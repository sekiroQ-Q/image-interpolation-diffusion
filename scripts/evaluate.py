"""Paper metrics (Sec. 5.1, Table 1).

FID  between the distribution of *input* images (both endpoints of every pair)
     and the distribution of *output* images (two random intermediate frames
     from every interpolation).
PPL  "perceptual path length": sum of Inception-v3 (pool3, 2048-d) L2
     distances between adjacent frames of a sequence, endpoints included;
     reported as mean +- std over pairs.

Both use the standard FID Inception network (pytorch-fid weights).
NB: with ~20-50 samples in 2048-d the FID covariance is rank-deficient, so
absolute values are only comparable between methods evaluated the same way --
the same caveat applies to the paper's Table 1 (26 pairs).

usage: python scripts/evaluate.py outputs --methods naive interp_denoise did did_noshare ours
"""
import argparse
import glob
import os
import random
import sys

import numpy as np
import torch
from PIL import Image
from scipy import linalg
from pytorch_fid.inception import InceptionV3

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """Standard FID formula (as pytorch-fid; reimplemented because pytorch-fid passes
    a `disp` argument that SciPy >= 1.16 no longer accepts)."""
    diff = mu1 - mu2
    covmean = linalg.sqrtm(sigma1.dot(sigma2))
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    covmean = covmean.real
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean))


@torch.no_grad()
def features(model, paths, bs=16):
    out = []
    for i in range(0, len(paths), bs):
        x = [torch.from_numpy(np.array(Image.open(p).convert("RGB").resize((299, 299), Image.BICUBIC)))
             for p in paths[i:i + bs]]
        x = torch.stack(x).permute(0, 3, 1, 2).float().div(255).cuda()
        out.append(model(x)[0].squeeze(-1).squeeze(-1).cpu().double().numpy())
    return np.concatenate(out)


def frames_of(d):
    return sorted(p for p in glob.glob(os.path.join(d, "[0-9][0-9][0-9].png")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outputs", nargs="?", default=os.path.join(ROOT, "outputs"))
    ap.add_argument("--methods", nargs="+", default=["naive", "interp_denoise", "did", "did_noshare", "ours"])
    ap.add_argument("--pairs", nargs="*", default=None, help="restrict to these pair names")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--csv-dir", default=None,
                    help="also write summary.csv and per_pair_ppl.csv into this folder")
    args = ap.parse_args()

    model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).cuda().eval()
    pair_names = sorted(d for d in os.listdir(args.outputs)
                        if not d.startswith("_") and os.path.isdir(os.path.join(args.outputs, d)))
    if args.pairs:
        pair_names = [p for p in pair_names if p in args.pairs]
    # drop methods that have not been run at all yet (e.g. ours+fixed before its stage)
    present = [m for m in args.methods
               if any(len(frames_of(os.path.join(args.outputs, p, m))) >= 3 for p in pair_names)]
    for m in sorted(set(args.methods) - set(present)):
        print(f"[skip] no outputs yet for method {m!r}")
    args.methods = present
    if not args.methods:
        sys.exit("none of the requested methods has outputs")
    # only pairs that have every remaining method, so all rows use the same pairs
    pair_names = [p for p in pair_names
                  if all(len(frames_of(os.path.join(args.outputs, p, m))) >= 3 for m in args.methods)]
    if not pair_names:
        sys.exit("no pair has outputs for all requested methods")
    print(f"pairs ({len(pair_names)}): {', '.join(pair_names)}")

    inputs = []
    for p in pair_names:
        fr = frames_of(os.path.join(args.outputs, p, args.methods[0]))
        inputs += [fr[0], fr[-1]]  # endpoints are the (resized) input images
    f_in = features(model, inputs)
    mu_in, sig_in = f_in.mean(0), np.cov(f_in, rowvar=False)

    rows, per_pair = [], {}
    for m in args.methods:
        rng = random.Random(args.seed)
        sampled, ppls, shares, nfr = [], [], [], set()
        for p in pair_names:
            fr = frames_of(os.path.join(args.outputs, p, m))
            nfr.add(len(fr))
            sampled += rng.sample(fr[1:-1], 2)
            f = features(model, fr)
            steps = np.linalg.norm(f[1:] - f[:-1], axis=1)
            ppls.append(steps.sum())
            shares.append(steps.max() / steps.sum())  # 1/(frames-1) if evenly paced
            per_pair[(p, m)] = (len(fr), ppls[-1])
        f_out = features(model, sampled)
        fid = frechet_distance(mu_in, sig_in, f_out.mean(0), np.cov(f_out, rowvar=False))
        rows.append((m, fid, np.mean(ppls), np.std(ppls), sorted(nfr), np.mean(shares)))

    print(f"\n{'scheme':<16}{'FID':>8}{'PPL':>16}  max step   frames")
    for m, fid, pm, ps, nfr, sh in rows:
        print(f"{m:<16}{fid:8.0f}{pm:10.0f} ± {ps:<4.0f}{sh:8.0%}   {nfr}")
    print("max step = largest distance between adjacent frames as a share of PPL (mean over pairs);"
          " evenly paced = 1/(frames-1)")
    if args.csv_dir:
        import csv
        os.makedirs(args.csv_dir, exist_ok=True)
        with open(os.path.join(args.csv_dir, "summary.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["method", "fid", "ppl_mean", "ppl_std", "frames", "n_pairs", "max_step_share"])
            for m, fid, pm, ps, nfr, sh in rows:
                w.writerow([m, f"{fid:.1f}", f"{pm:.1f}", f"{ps:.1f}", "/".join(map(str, nfr)), len(pair_names),
                            f"{sh:.3f}"])
        with open(os.path.join(args.csv_dir, "per_pair_ppl.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["pair"] + [f"{m}_ppl" for m in args.methods] + [f"{m}_frames" for m in args.methods])
            for p in pair_names:
                w.writerow([p] + [f"{per_pair[(p, m)][1]:.1f}" for m in args.methods]
                           + [per_pair[(p, m)][0] for m in args.methods])
        print("wrote", os.path.join(args.csv_dir, "summary.csv"), "and per_pair_ppl.csv")
    print("\npaper (Table 1, 26 pairs): naive 436 / 56±8, interp-denoise 179 / 172±32, "
          "DID 169 / 144±26, DID w/o shared 199 / 133±22, ours 214 / 193±27")


if __name__ == "__main__":
    main()
