"""Digitize the orange lines of building-2-scheme.jpg into the SVG frame of the school (metres).

Red well markers are matched to the SVG chains (Hungarian assignment on bounding-box-normalized coordinates),
then an affine image -> SVG transform is fitted by least squares. Orange pixels that belong to long thin
components (lines, not the orange "52-x" labels) are mapped through it.
"""

import json

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from common import RESULTS, STORE, datasets

SCHEME = STORE / "data" / "building-2-scheme.jpg"
MIN_LINE_EXTENT_PX = 40  # orange label glyphs are <= 21 px tall


def _components(mask, min_size):
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    return lab, [(i + 1, s) for i, s in enumerate(ndimage.find_objects(lab))
                 if ndimage.sum(mask, lab, i + 1) >= min_size]


def red_markers(im):
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    red = ndimage.binary_closing((r > 190) & (g < 60) & (b < 60), iterations=2)
    lab, comps = _components(red, 150)
    return np.array([ndimage.center_of_mass(red, lab, i)[::-1] for i, _ in comps])  # (x, y) image px


def orange_line_pixels(im):
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    orange = (r > 200) & (g > 100) & (g < 190) & (b < 90)
    lab, comps = _components(orange, 10)
    keep = [i for i, s in comps
            if max(s[0].stop - s[0].start, s[1].stop - s[1].start) >= MIN_LINE_EXTENT_PX]
    ys, xs = np.nonzero(np.isin(lab, keep))
    return np.column_stack([xs, ys]).astype(float), lab, keep


def fit_affine(src, dst):
    A = np.column_stack([src, np.ones(len(src))])
    M, *_ = np.linalg.lstsq(A, dst, rcond=None)
    return M  # (3, 2): dst = [x y 1] @ M


def apply_affine(M, p):
    return np.column_stack([p, np.ones(len(p))]) @ M


def digitize():
    ds = datasets()["school"]
    im = np.array(Image.open(SCHEME).convert("RGB")).astype(int)
    dots = red_markers(im)
    norm = lambda p: (p - p.min(0)) / (p.max(0) - p.min(0))
    cost = np.linalg.norm(norm(ds.xy)[:, None] - norm(dots)[None], axis=2)
    ci, di = linear_sum_assignment(cost)
    M = fit_affine(dots[di], ds.xy[ci])
    resid = np.linalg.norm(apply_affine(M, dots[di]) - ds.xy[ci], axis=1)
    px, lab, keep = orange_line_pixels(im)
    pts = apply_affine(M, px)
    # one point per ~5 cm is plenty for distances
    pts = np.unique(np.round(pts / 0.05) * 0.05, axis=0)
    segments = []
    for i in keep:
        ys, xs = np.nonzero(lab == i)
        seg = apply_affine(M, np.column_stack([xs, ys]).astype(float))
        segments.append({"component": int(i), "bbox_m": [*seg.min(0).round(2).tolist(), *seg.max(0).round(2).tolist()]})
    unmatched = [dots[j].round(1).tolist() for j in range(len(dots)) if j not in set(di)]
    out = {"image": str(SCHEME.relative_to(STORE)), "affine_img_to_m": M.tolist(),
           "match": {ds.chains[c]: dots[d].round(1).tolist() for c, d in zip(ci, di)},
           "match_residual_m": {ds.chains[c]: round(float(r), 3) for c, r in zip(ci, resid)},
           "unmatched_markers_px": unmatched, "segments": segments, "points_m": pts.round(3).tolist()}
    (RESULTS / "school-orange-lines.json").write_text(json.dumps(out, ensure_ascii=False))
    return out


def load_lines():
    path = RESULTS / "school-orange-lines.json"
    d = json.loads(path.read_text()) if path.exists() else digitize()
    return np.array(d["points_m"]), d


if __name__ == "__main__":
    d = digitize()
    print("residual, m:", d["match_residual_m"])
    print("unmatched markers:", d["unmatched_markers_px"])
    print("segments:", d["segments"], "points:", len(d["points_m"]))
