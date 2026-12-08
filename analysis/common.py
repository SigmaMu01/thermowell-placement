"""Shared loading, cleaning and geometry helpers for the thermowell interpolation study."""

import importlib.util
import json
import re
import sys

sys.dont_write_bytecode = True  # keep the user's frost-maker folder free of __pycache__
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

STORE = Path(__file__).resolve().parent.parent  # repository root
DATA = STORE / "data"
FM = DATA / "frost-maker"
MEDIA = STORE / "reports" / "media" / "interpolation"
RESULTS = STORE / "analysis" / "results"

PX_PER_M = 100.0
MISSING_VALUE = -100
EXCLUDED_CHAINS = ("23-",)  # broken wells at Zoi 68, excluded by the advisor

# Physically plausible range for soil / underfloor-surface sensors.
T_MIN, T_MAX = -45.0, 35.0
SPIKE_C = 6.0  # deviation from the chain's 5-step running median that marks a spike (depth >= 1 m)


def load_legacy_module():
    spec = importlib.util.spec_from_file_location("build_temperature_field", FM / "build-temperature-field.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@dataclass
class Dataset:
    name: str
    timestamps: list
    chains: list            # chain ids, ordered
    xy: np.ndarray          # (n_chains, 2) metres, SVG orientation (y down)
    depths: dict            # chain -> sorted array of sensor depths (m, positive down)
    temps: dict             # chain -> (n_depths, n_times) float array, NaN = missing
    outline: np.ndarray     # (k, 2) metres
    qc: dict = field(default_factory=dict)

    @property
    def nt(self):
        return len(self.timestamps)

    def all_depths(self):
        return np.array(sorted({d for c in self.chains for d in self.depths[c]}))


def parse_label(label):
    m = re.match(r"(.+?) \(([-\d.,]+)\)", label)
    return m.group(1), float(m.group(2).replace(",", "."))


def svg_geometry(svg_path):
    import xml.etree.ElementTree as ET

    root = ET.parse(svg_path).getroot()
    sensors = {}
    for g in root.findall(".//{*}g"):
        gid = g.attrib.get("id", "")
        if "_x5F_" in gid:
            c = g.find(".//{*}circle")
            if c is not None:
                sensors[gid.replace("_x5F_", "")] = (float(c.attrib["cx"]) / PX_PER_M, float(c.attrib["cy"]) / PX_PER_M)
    og = root.find(".//{*}g[@id='outline']")
    rect, poly = og.find(".//{*}rect"), og.find(".//{*}polygon")
    if rect is not None:
        x, y, w, h = (float(rect.attrib[k]) for k in ("x", "y", "width", "height"))
        outline = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
    else:
        v = [float(t) for t in poly.attrib["points"].replace(",", " ").split()]
        outline = np.array(list(zip(v[0::2], v[1::2])))
    piles = []
    pg = root.find(".//{*}g[@id='pile']")
    if pg is not None:
        for r in pg.findall(".//{*}rect"):
            piles.append([(float(r.attrib["x"]) + float(r.attrib["width"]) / 2) / PX_PER_M,
                          (float(r.attrib["y"]) + float(r.attrib["height"]) / 2) / PX_PER_M])
    return sensors, outline / PX_PER_M, np.array(piles)


def clean_series(v, depth):
    """Return cleaned copy and counts of removed values."""
    v = v.copy()
    n_sentinel = int(np.sum(np.isclose(v, MISSING_VALUE, atol=1.0)))
    v[np.isclose(v, MISSING_VALUE, atol=1.0)] = np.nan
    bad = (v < T_MIN) | (v > T_MAX)
    n_range = int(np.sum(bad))
    v[bad] = np.nan
    n_spike = 0
    if depth >= 1.0 and np.sum(~np.isnan(v)) > 10:
        pad = np.pad(v, 2, mode="edge")
        win = np.lib.stride_tricks.sliding_window_view(pad, 5)
        med = np.nanmedian(win, axis=1)
        spikes = np.abs(v - med) > SPIKE_C
        n_spike = int(np.nansum(spikes))
        v[spikes] = np.nan
    return v, n_sentinel, n_range, n_spike


def load_dataset(name, json_path, svg_path, every=1):
    with open(json_path, encoding="utf-8-sig") as f:
        d = json.load(f)
    sensors, outline, _ = svg_geometry(svg_path)
    ts = d["utcTimestamp"][::every]
    raw = {}
    for row in d["temperatureValue"]:
        c, dep = parse_label(row[0])
        if c.startswith(EXCLUDED_CHAINS) or c not in sensors:
            continue
        raw.setdefault(c, {})[dep] = np.array([np.nan if x is None else x for x in row[1:]], float)[::every]
    chains = sorted(raw, key=lambda s: [int(p) for p in s.split("-")])
    depths, temps = {}, {}
    qc = {"sentinel": 0, "range": 0, "spike": 0, "null": 0, "total": 0}
    for c in chains:
        ds = np.array(sorted(raw[c]))
        arr = []
        for dep in ds:
            v, a, b, s = clean_series(raw[c][dep], dep)
            qc["sentinel"] += a
            qc["range"] += b
            qc["spike"] += s
            arr.append(v)
        arr = np.array(arr)
        qc["total"] += arr.size
        depths[c], temps[c] = ds, arr
    qc["null"] = int(sum(np.isnan(temps[c]).sum() for c in chains)) - qc["sentinel"] - qc["range"] - qc["spike"]
    xy = np.array([sensors[c] for c in chains])
    return Dataset(name, ts, chains, xy, depths, temps, outline, qc)


def datasets():
    """The two datasets of the study: full daily year 15.12.2024–15.12.2025 for both buildings."""
    return {
        "zoi": load_dataset("Зои 68 (20 кос)", DATA / "zoi-68-full-year.json", FM / "map_building.svg"),
        "school": load_dataset("Школа, Свердлова 47а (16 кос)", FM / "monitoring_data_school.json", FM / "map_school.svg"),
    }


def point_in_polygon(pts, poly):
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), bool)
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        cross = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi)
        inside ^= cross
        j = i
    return inside


def thaw_depth(depths, profile, zmax=6.0):
    """Depth of the lower boundary of the thawed (T >= 0) zone within 0..zmax m, linear between sensors.

    Returns 0 when no sensor in 0..zmax is >= 0, NaN when the profile is unusable.
    profile: (n_depths, n_times). Returns (n_times,).
    """
    m = depths <= zmax + 1e-9
    d, p = depths[m], profile[m]
    out = np.full(p.shape[1], np.nan)
    for t in range(p.shape[1]):
        v = p[:, t]
        ok = ~np.isnan(v)
        if ok.sum() < 3:
            continue
        dd, vv = d[ok], v[ok]
        pos = np.where(vv >= 0)[0]
        if len(pos) == 0:
            out[t] = 0.0
            continue
        k = pos[-1]
        if k == len(vv) - 1:
            out[t] = dd[k]
        else:
            out[t] = dd[k] + (dd[k + 1] - dd[k]) * vv[k] / (vv[k] - vv[k + 1])
    return out
