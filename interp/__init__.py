"""Reproduction of "Interpolating between Images with Diffusion Models" (Wang & Golland, 2023).

The vendored ControlNet fork (``./controlnet``) uses top-level package names
(``ldm``, ``cldm``, ``annotator``), so it is put on ``sys.path`` here.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONTROLNET_DIR = os.path.join(ROOT, "controlnet")
CKPT_DIR = os.path.join(ROOT, "checkpoints")

if CONTROLNET_DIR not in sys.path:
    sys.path.insert(0, CONTROLNET_DIR)
os.environ.setdefault("ANNOTATOR_CKPTS", CKPT_DIR)
