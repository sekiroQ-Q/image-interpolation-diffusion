"""Recover the input image pairs from the paper's figures.

The original inputs were never released (the project page is gone), but every
figure row starts and ends with the two input images. This script pulls the
embedded figure bitmaps out of the arXiv PDF, finds tile boundaries (rough
hand-measured positions refined to the strongest nearby edge) and writes

    data/pairs/<name>/img1.png, img2.png        the two inputs (~330 px wide)
    data/pairs/<name>/paper_0..5.png            the paper's six tiles (reference)
    data/pairs/_contact_sheet.jpg               for visual verification

The inputs are low resolution compared with the 768 px used in the paper, so
treat results on them as a qualitative comparison, not an exact replication.

usage: python scripts/extract_paper_pairs.py path/to/2307.12560v1.pdf
"""
import io
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from pypdf import PdfReader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "pairs")

# figure -> (pdf page index (0-based), approximate row boundaries in pixels)
FIGS = {
    "fig1": (0, [80, 305, 557, 838]),
    "figA1": (6, [110, 441, 777, 1118, 1444, 1722, 2057]),
    "figA2": (7, [0, 335, 735, 1015, 1345, 1685]),
    "figA3": (8, [0, 195, 530, 1030, 1365, 1571]),
}
# pair name (= sample script name) -> (figure, row)
PAIRS = {
    "noface": ("fig1", 0), "scar": ("fig1", 1), "rick_morty": ("fig1", 2),
    "wc": ("figA1", 0), "pika": ("figA1", 1), "arya": ("figA1", 2), "bird": ("figA1", 3),
    "alien": ("figA1", 4), "gpt": ("figA1", 5),
    "pentagon": ("figA2", 0), "scream": ("figA2", 1), "armstrong": ("figA2", 2),
    "danny": ("figA2", 3), "phoenix": ("figA2", 4),
    "gandalf": ("figA3", 0), "anakin": ("figA3", 1), "godzilla": ("figA3", 2), "thanos": ("figA3", 4),
}
N_COLS = 6
INSET = 2  # trim tile borders (thin separator lines in some figures)


def page_image(reader, page_ix):
    imgs = list(reader.pages[page_ix].images)
    big = max(imgs, key=lambda im: im.image.size[0] * im.image.size[1])
    return np.asarray(Image.open(io.BytesIO(big.data)).convert("RGB")).astype(np.float32)


def refine(profile_fn, guess, lo, hi, radius):
    if guess <= lo or guess >= hi:
        return guess
    cands = range(max(lo + 1, guess - radius), min(hi - 1, guess + radius) + 1)
    return max(cands, key=profile_fn)


def row_edges(a, guesses):
    diff = np.abs(a[1:] - a[:-1]).mean(axis=(1, 2))  # edge strength between rows y-1 and y
    return [refine(lambda y: diff[y - 1], g, 0, a.shape[0], 25) for g in guesses]


def col_edges(band):
    w = band.shape[1]
    diff = np.abs(band[:, 1:] - band[:, :-1]).mean(axis=(0, 2))
    guesses = [round(k * w / N_COLS) for k in range(N_COLS + 1)]
    return [refine(lambda x: diff[x - 1], g, 0, w, 12) for g in guesses]


def save_pair(name, tiles, sheet_rows):
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    for i, t in enumerate(tiles):
        Image.fromarray(t.astype(np.uint8)).save(os.path.join(d, f"paper_{i}.png"))
    Image.fromarray(tiles[0].astype(np.uint8)).save(os.path.join(d, "img1.png"))
    Image.fromarray(tiles[-1].astype(np.uint8)).save(os.path.join(d, "img2.png"))
    sheet_rows.append((name, tiles[0], tiles[-1]))


def main(pdf):
    reader = PdfReader(pdf)
    sheet = []
    cache = {}
    for name, (fig, row) in PAIRS.items():
        page_ix, guesses = FIGS[fig]
        if fig not in cache:
            a = page_image(reader, page_ix)
            cache[fig] = (a, row_edges(a, guesses))
        a, rows = cache[fig]
        band = a[rows[row]:rows[row + 1]]
        cols = col_edges(band)
        tiles = [band[INSET:-INSET, cols[c] + INSET:cols[c + 1] - INSET] for c in range(N_COLS)]
        save_pair(name, tiles, sheet)
        print(f"{name:11s} {fig} row {row}: y {rows[row]}-{rows[row + 1]}, tile {tiles[0].shape[1]}x{tiles[0].shape[0]}")

    # Fig. 5 (man -> mountain): two inputs side by side in the top-left block
    a = page_image(reader, 4)
    top = a[:430]
    diff_x = np.abs(top[:, 1:] - top[:, :-1]).mean(axis=(0, 2))
    x0 = refine(lambda x: diff_x[x - 1], 327, 0, a.shape[1], 15)
    xm = refine(lambda x: diff_x[x - 1], 745, 0, a.shape[1], 15)
    x1 = refine(lambda x: diff_x[x - 1], 1163, 0, a.shape[1], 15)
    diff_y = np.abs(a[1:, x0:x1] - a[:-1, x0:x1]).mean(axis=(1, 2))
    y1 = refine(lambda y: diff_y[y - 1], 422, 0, a.shape[0], 15)
    t1, t2 = a[INSET:y1 - INSET, x0 + INSET:xm - INSET], a[INSET:y1 - INSET, xm + INSET:x1 - INSET]
    d = os.path.join(OUT, "rock")
    os.makedirs(d, exist_ok=True)
    Image.fromarray(t1.astype(np.uint8)).save(os.path.join(d, "img1.png"))
    Image.fromarray(t2.astype(np.uint8)).save(os.path.join(d, "img2.png"))
    sheet.append(("rock", t1, t2))
    print(f"rock        fig5: tile {t1.shape[1]}x{t1.shape[0]}")

    # contact sheet for checking the crops
    th = 160
    rows = []
    for name, i1, i2 in sheet:
        ims = [Image.fromarray(x.astype(np.uint8)) for x in (i1, i2)]
        ims = [im.resize((round(im.width * th / im.height), th)) for im in ims]
        canvas = Image.new("RGB", (130 + sum(im.width for im in ims) + 10, th + 6), "white")
        ImageDraw.Draw(canvas).text((5, th // 2), name, fill="black")
        x = 130
        for im in ims:
            canvas.paste(im, (x, 3)); x += im.width + 10
        rows.append(canvas)
    half = (len(rows) + 1) // 2
    cols = [rows[:half], rows[half:]]
    W = sum(max(r.width for r in c) for c in cols)
    H = max(sum(r.height for r in c) for c in cols)
    sheet_im = Image.new("RGB", (W, H), "white")
    x = 0
    for c in cols:
        y = 0
        for r in c:
            sheet_im.paste(r, (x, y)); y += r.height
        x += max(r.width for r in c)
    sheet_im.save(os.path.join(OUT, "_contact_sheet.jpg"), quality=90)
    print("contact sheet:", os.path.join(OUT, "_contact_sheet.jpg"))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "2307.12560v1.pdf"))
