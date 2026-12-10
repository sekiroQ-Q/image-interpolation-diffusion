"""OpenPose extraction and keypoint interpolation (ported from cm.py)."""
import numpy as np
from PIL import Image

from annotator.util import HWC3
from annotator.openpose import OpenposeDetector, util


def interpolate_linear(p0, p1, frac):
    return p0 + (p1 - p0) * frac


class PoseHelper:
    def __init__(self):
        self.detector = OpenposeDetector()

    def get_pose(self, image, filter_largest=True):
        """Returns (rendered_pose_uint8, metadata). Same logic as cm.ContextManager.get_pose."""
        if isinstance(image, Image.Image):
            size_wh = image.size
            image = np.array(image)
        else:
            size_wh = image.shape[1::-1]
        pred_pose, metadata = self.detector(HWC3(image))
        if len(metadata['subset']) > 1:
            if filter_largest:  # keep the person with the largest keypoint bounding box
                sizes = []
                for ss in metadata['subset']:
                    min_x = min_y = 1000
                    max_x = max_y = 0
                    for i in range(18):
                        if ss[i] != -1:
                            x, y = metadata['candidate'][int(ss[i])][:2]
                            min_x, min_y = min(min_x, x), min(min_y, y)
                            max_x, max_y = max(max_x, x), max(max_y, y)
                    sizes.append((max_x - min_x) * (max_y - min_y))
                ix = int(np.argmax(sizes))
                metadata['subset'] = [metadata['subset'][ix]]
                pred_pose = np.zeros((size_wh[1], size_wh[0], 3), dtype=np.uint8)
                pred_pose = util.draw_bodypose(pred_pose, np.array(metadata['candidate']),
                                               np.array(metadata['subset']))
            else:  # order people left to right
                min_xs = []
                for ss in metadata['subset']:
                    min_x = 1000
                    for i in range(18):
                        if ss[i] != -1:
                            min_x = min(min_x, metadata['candidate'][int(ss[i])][0])
                    min_xs.append(min_x)
                metadata['subset'] = [metadata['subset'][ix] for ix in np.argsort(min_xs)]
        return pred_pose, metadata


def interp_poses(pose_md1, pose_md2, alpha, shape):
    """Linear interpolation of keypoints shared by both poses (cm.interp_poses).

    Faithful to the original, including its limitations: people are matched by
    index, and a keypoint missing in *either* image is dropped from *every*
    intermediate frame.
    """
    candidate, subsets = [], []
    cand_ix = 0
    n_people = min(len(pose_md1['subset']), len(pose_md2['subset']))
    for person in range(n_people):
        subset = [-1] * 20
        for i in range(18):
            j = int(pose_md1['subset'][person][i])
            k = int(pose_md2['subset'][person][i])
            if j == -1 or k == -1:
                continue
            candidate.append([
                interpolate_linear(pose_md1['candidate'][j][0], pose_md2['candidate'][k][0], alpha),
                interpolate_linear(pose_md1['candidate'][j][1], pose_md2['candidate'][k][1], alpha),
                0, cand_ix])
            subset[i] = cand_ix
            cand_ix += 1
        subsets.append(subset)
    canvas = np.zeros((*shape, 3), dtype=np.uint8)
    if candidate:
        canvas = util.draw_bodypose(canvas, np.array(candidate), np.array(subsets))
    return canvas
