"""Render frame folders as film strips (and an animated GIF) for inspection.

usage:
  python scripts/make_strip.py outputs/rock/ours                 # one run
  python scripts/make_strip.py outputs/rock --compare            # every run of a pair, one row each,
                                                                 # plus the paper's own frames if available
"""
import argparse
import glob
import os

from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def frames_of(d):
    return sorted(glob.glob(os.path.join(d, "[0-9][0-9][0-9].png")))


def pick(frames, k):
    if len(frames) <= k:
        return frames
    return [frames[round(i * (len(frames) - 1) / (k - 1))] for i in range(k)]


def strip(paths, h, label=None, label_w=150):
    ims = [Image.open(p).convert("RGB") for p in paths]
    ims = [im.resize((round(im.width * h / im.height), h)) for im in ims]
    W = sum(im.width for im in ims) + (label_w if label else 0)
    out = Image.new("RGB", (W, h), "white")
    x = 0
    if label:
        ImageDraw.Draw(out).text((5, h // 2 - 5), label, fill="black")
        x = label_w
    for im in ims:
        out.paste(im, (x, 0))
        x += im.width
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("-k", type=int, default=9, help="frames per strip")
    ap.add_argument("--height", type=int, default=160)
    args = ap.parse_args()

    if not args.compare:
        fr = frames_of(args.path)
        strip(pick(fr, args.k), args.height).save(os.path.join(args.path, "_strip.jpg"), quality=92)
        ims = [Image.open(p).convert("RGB") for p in fr]
        ims += ims[-2:0:-1]  # ping-pong
        ims[0].save(os.path.join(args.path, "_anim.gif"), save_all=True, append_images=ims[1:],
                    duration=120, loop=0)
        print("wrote", os.path.join(args.path, "_strip.jpg"), "and _anim.gif")
        return

    name = os.path.basename(os.path.normpath(args.path))
    rows = []
    paper = sorted(glob.glob(os.path.join(ROOT, "data", "pairs", name, "paper_*.png")))
    if paper:
        rows.append(strip(paper, args.height, "paper (6 tiles)"))
    for d in sorted(os.listdir(args.path)):
        fr = frames_of(os.path.join(args.path, d))
        if len(fr) >= 3:
            rows.append(strip(pick(fr, args.k if not paper else 6), args.height, d))
    W = max(r.width for r in rows)
    out = Image.new("RGB", (W, sum(r.height + 4 for r in rows)), "white")
    y = 0
    for r in rows:
        out.paste(r, (0, y))
        y += r.height + 4
    dst = os.path.join(args.path, "_compare.jpg")
    out.save(dst, quality=92)
    print("wrote", dst)


if __name__ == "__main__":
    main()
