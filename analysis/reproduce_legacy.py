"""Step 1: reproduce frost-maker's RBF field for the school and build the Zoi 68 field with the same script.

Runs the original pipeline functions from build-temperature-field.py without calling its entry point,
because that entry point overwrites the input JSON and writes into the working directory.
"""

import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import DATA, FM, MEDIA, RESULTS, load_legacy_module

bt = load_legacy_module()


def legacy_field(svg_path, json_path):
    sensors, _, bounds = bt.parse_svg(str(svg_path))
    with open(json_path, encoding="utf-8-sig") as f:
        data_json = json.load(f)
    slices = bt.build_time_slices(data_json, sensors)
    gx, gy, gz = bt.create_grid(bounds, bt.GRID_RESOLUTION)
    grids, used = [], []
    for t, samples in slices.items():
        if len(samples) < 4:
            continue
        layers = bt.build_layered_grid(samples, gx, gy)
        if len(layers) < 2:
            continue
        g = bt.interpolate_z_layers(layers, gz)
        grids.append(np.round(g, 2).astype(np.float32))
        used.append(t)
    vol = np.transpose(np.stack(grids), (0, 3, 2, 1))  # (t, z, y, x) as in the script
    return vol, used, (gx, gy, gz), sensors


def main():
    MEDIA.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = {}

    t0 = time.time()
    school, used, _, _ = legacy_field(FM / "map_school.svg", DATA / "school-sverdlova-47a.json")
    ref = np.fromfile(DATA / "school-sverdlova-47a-field.bin", "<f4").reshape(school.shape)
    diff = np.abs(school - ref)
    out["school"] = {
        "shape": list(school.shape),
        "max_abs_diff": float(diff.max()),
        "share_exact": float(np.mean(diff == 0)),
        "share_within_0.01": float(np.mean(diff <= 0.0100001)),
        "seconds": round(time.time() - t0, 1),
    }
    print("school", out["school"])

    t0 = time.time()
    zoi, used, (gx, gy, gz), sensors = legacy_field(FM / "map_building.svg", DATA / "zoi-68-full-year.json")
    path = DATA / "zoi-68-field.bin"
    zoi.astype("<f4").tofile(path)
    out["zoi"] = {
        "shape": list(zoi.shape),
        "frames": len(used),
        "first": used[0],
        "last": used[-1],
        "bytes": path.stat().st_size,
        "min": float(zoi.min()),
        "max": float(zoi.max()),
        "chains_used": sorted(sensors),
        "seconds": round(time.time() - t0, 1),
    }
    print("zoi", {k: v for k, v in out["zoi"].items() if k != "chains_used"})
    (RESULTS / "legacy.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))

    # Figure: school reproduction check + Zoi 68 slices
    fig, axs = plt.subplots(2, 2, figsize=(13, 7.5))
    z_idx = 12 - 2  # 2 m depth
    ax = axs[0, 0]
    im = ax.imshow(ref[0, z_idx], origin="upper", cmap="coolwarm", extent=[0, 58, 18.58, 0])
    ax.set_title("Школа, исходный .bin, 2 м, 08.12.2025")
    plt.colorbar(im, ax=ax, label="°C")
    ax = axs[0, 1]
    ax.hist(diff.ravel(), bins=[-0.0005, 0.0005, 0.0105, 0.0205, 0.05])
    ax.set_yscale("log")
    ax.set_title(f"|скрипт − .bin|: максимум {diff.max():.3f} °C")
    ax.set_xlabel("°C")
    t_aug = next(i for i, s in enumerate(used) if s.startswith("2025-08-15"))
    for k, (zi, ti, lab) in enumerate([(12 - 2, t_aug, "2 м, 15.08.2025"), (12 - 2, 0, "2 м, 15.12.2024")]):
        ax = axs[1, k]
        im = ax.imshow(zoi[ti, zi], origin="upper", cmap="coolwarm", extent=[0, 42, 17.33, 0], vmin=-3, vmax=3)
        xs = np.array([v for v in sensors.values()]) / 100
        ax.plot(xs[:, 0], xs[:, 1], "k.", ms=4)
        ax.set_title(f"Зои 68, новое поле, {lab}")
        plt.colorbar(im, ax=ax, label="°C")
    fig.tight_layout()
    fig.savefig(MEDIA / "legacy-reproduction.png", dpi=110)


if __name__ == "__main__":
    main()
