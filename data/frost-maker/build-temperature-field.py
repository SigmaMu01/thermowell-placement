import json
import re
from collections import defaultdict
import sys

import numpy as np
import xml.etree.ElementTree as ET
from scipy.interpolate import RBFInterpolator, PchipInterpolator


# CONFIG
GRID_RESOLUTION = (50, 30, 13)  # nx, ny, nz
Z_MIN, Z_MAX = -12.0, 0.0

Z_SCALE = 200.0  # Anisotropy scaling

RBF_KERNEL = "multiquadric"  # try also: thin_plate_spline
RBF_EPSILON = 100.0

MISSING_VALUE = -100  # Sentinel used by the data source to indicate missing measurements


def parse_svg(svg_path):
    # SVG parser

    tree = ET.parse(svg_path)
    root = tree.getroot()

    sensors = {}
    piles = []
    bounds = None

    # Sensors (circles inside groups with _x5F_)
    for g in root.findall(".//{*}g"):
        gid = g.attrib.get("id", "")

        if "_x5F_" in gid:
            clean_id = gid.replace("_x5F_", "")

            circle = g.find(".//{*}circle")
            if circle is not None:
                sensors[clean_id] = (
                    float(circle.attrib["cx"]),
                    float(circle.attrib["cy"])
                )

    # Piles (rects inside support group)
    support_group = root.find(".//{*}g[@id='pile']")
    if support_group is not None:
        for i, rect in enumerate(support_group.findall(".//{*}rect")):
            piles.append({
                "id": f"pile_{i}",
                "x": float(rect.attrib["x"]),
                "y": float(rect.attrib["y"]),
                "w": float(rect.attrib["width"]),
                "h": float(rect.attrib["height"])
            })

    # Bounds (outline) — supports both <rect> and <polygon>
    outline_group = root.find(".//{*}g[@id='outline']")
    if outline_group is not None:
        rect = outline_group.find(".//{*}rect")
        polygon = outline_group.find(".//{*}polygon")

        if rect is not None:
            bounds = {
                "x": [
                    float(rect.attrib["x"]),
                    float(rect.attrib["x"]) + float(rect.attrib["width"])
                ],
                "y": [
                    float(rect.attrib["y"]),
                    float(rect.attrib["y"]) + float(rect.attrib["height"])
                ]
            }
        elif polygon is not None:
            raw = polygon.attrib.get("points", "")
            coords = [float(v) for v in raw.replace(",", " ").split()]
            xs = coords[0::2]
            ys = coords[1::2]
            bounds = {
                "x": [min(xs), max(xs)],
                "y": [min(ys), max(ys)]
            }

    return sensors, piles, bounds


def parse_chain_label(label: str):
    """
    JSON parser.
    Supports:
    - "23-1 (9)"
    - "44-1 (0,5)"
    - "44-1 (0.5)"
    """

    match = re.match(r"(.+?) \(([-\d.,]+)\)", label)
    if not match:
        raise ValueError(f"Invalid label: {label}")

    chain_id = match.group(1)

    raw_depth = match.group(2)

    # Normalize comma → dot
    raw_depth = raw_depth.replace(",", ".")

    depth = -float(raw_depth)  # negative = underground

    return chain_id, depth


def group_by_depth(samples):
    depth_map = defaultdict(list)

    for x, y, z, temp in samples:
        if temp is None:
            continue
        depth_map[z].append((x, y, temp))

    return depth_map


def interpolate_xy_layer(points_xy, temps, grid_x, grid_y):
    points_xy = np.array(points_xy)
    temps = np.array(temps)

    rbf = RBFInterpolator(
        points_xy,
        temps,
        kernel=RBF_KERNEL,
        epsilon=RBF_EPSILON
    )

    X, Y = np.meshgrid(grid_x, grid_y, indexing='ij')
    coords = np.stack([X.ravel(), Y.ravel()], axis=-1)

    values = rbf(coords)
    return values.reshape(X.shape)


def build_layered_grid(samples, grid_x, grid_y):
    depth_map = group_by_depth(samples)

    layers = {}
    for z, pts in depth_map.items():
        if len(pts) < 3:
            continue

        xy = [(x, y) for x, y, _ in pts]
        temps = [t for _, _, t in pts]

        layer_grid = interpolate_xy_layer(xy, temps, grid_x, grid_y)
        layers[z] = layer_grid

    return layers


def interpolate_z_layers(layers, grid_z):
    """
    layers: dict[z] -> (nx, ny)
    returns: (nx, ny, nz)
    """

    sorted_depths = sorted(layers.keys())
    if len(sorted_depths) < 2:
        raise ValueError("Not enough depth layers for Z interpolation")

    nx, ny = next(iter(layers.values())).shape
    nz = len(grid_z)

    volume = np.zeros((nx, ny, nz), dtype=np.float32)

    depth_array = np.array(sorted_depths)

    for ix in range(nx):
        for iy in range(ny):
            temp_profile = np.array([
                layers[z][ix, iy] for z in sorted_depths
            ])

            # Skip invalid columns
            if np.any(np.isnan(temp_profile)):
                continue

            # PCHIP interpolation
            interp = PchipInterpolator(depth_array, temp_profile, extrapolate=True)

            volume[ix, iy, :] = interp(grid_z)

    return volume


def build_time_slices(data_json, sensors):
    timestamps = data_json["utcTimestamp"]
    temp_values = data_json["temperatureValue"]

    time_slices = {t: [] for t in timestamps}

    for row in temp_values:
        label = row[0]
        temps = row[1:]

        chain_id, depth = parse_chain_label(label)

        if chain_id not in sensors:
            continue

        x, y = sensors[chain_id]

        for i, temp in enumerate(temps):
            cleaned = None if temp == MISSING_VALUE else temp
            time_slices[timestamps[i]].append((x, y, depth, cleaned))

    return time_slices


def create_grid(bounds, resolution):
    # Grid generation

    nx, ny, nz = resolution

    grid_x = np.linspace(bounds["x"][0], bounds["x"][1], nx)
    grid_y = np.linspace(bounds["y"][0], bounds["y"][1], ny)
    grid_z = np.linspace(Z_MIN, Z_MAX, nz)
    return grid_x, grid_y, grid_z


# def interpolate_rbf(points, temps, grid_x, grid_y, grid_z):
#     # Interpolation

#     points = np.array(points)
#     temps = np.array(temps)

#     # Apply anisotropy scaling
#     points_scaled = points.copy()
#     points_scaled[:, 2] *= Z_SCALE

#     rbf = RBFInterpolator(
#         points_scaled,
#         temps,
#         kernel=RBF_KERNEL,
#         epsilon=RBF_EPSILON
#     )

#     X, Y, Z = np.meshgrid(grid_x, grid_y, grid_z, indexing='ij')

#     coords = np.stack([
#         X.ravel(),
#         Y.ravel(),
#         (Z.ravel() * Z_SCALE)
#     ], axis=-1)

#     values = rbf(coords)

#     return values.reshape(X.shape)


# =========================
# MAIN PIPELINE
# =========================

def build_temperature_field(svg_path, json_path, output_path):
    print("Parsing SVG...")
    sensors, piles, bounds = parse_svg(svg_path)

    print(f"Sensors: {len(sensors)}")
    print(f"Piles: {len(piles)}")

    if not sensors:
        raise ValueError("SVG: датчики не найдены. Ожидаются группы с id, содержащим '_x5F_'.")

    if bounds is None:
        # Show what top-level group ids are actually present to help diagnose
        import xml.etree.ElementTree as _ET
        tree = _ET.parse(svg_path)
        root = tree.getroot()
        group_ids = [g.attrib.get("id", "") for g in root.findall(".//{*}g") if g.attrib.get("id")]
        raise ValueError(
            f"SVG: не найден контур объекта — ожидается <g id='outline'> с вложенным <rect>. "
            f"Найденные group id в файле: {group_ids}"
        )

    print("Loading JSON...")
    with open(json_path, mode='r', encoding='utf-8-sig') as f:
        try:
            data_json = json.load(f)
        except json.decoder.JSONDecodeError as e:
            custom_msg = f"Make sure JSON is UTF-8 encoded"
            raise json.JSONDecodeError(custom_msg, e.doc, e.pos) from None


    print("Building time slices...")
    time_slices = build_time_slices(data_json, sensors)

    print("Creating grid...")
    grid_x, grid_y, grid_z = create_grid(bounds, GRID_RESOLUTION)

    output = {
        "meta": {
            "bounds": {
                "x": bounds["x"],
                "y": bounds["y"],
                "z": [Z_MIN, Z_MAX]
            },
            "resolution": GRID_RESOLUTION,
            "timestamps": list(time_slices.keys())
        },
        "data": []
    }

    all_grids = []

    for t, samples in time_slices.items():
        print(f"Processing time: {t}")

        if len(samples) < 4:
            print("Skipping (not enough points)")
            continue

        layers = build_layered_grid(samples, grid_x, grid_y)

        if len(layers) < 2:
            print("Skipping (not enough depth layers)")
            continue

        grid = interpolate_z_layers(layers, grid_z)
        grid = np.round(grid, 2).astype(np.float32)
        grid = np.round(grid, 2).astype(np.float32)
        # grid = np.round(grid, 2)
        all_grids.append(grid)

    if len(all_grids) == 0:
        raise ValueError(
            "Не удалось построить ни одного временного среза. "
            "Возможные причины: недостаточно точек измерений на глубинных слоях (нужно ≥3 на слой и ≥2 слоя на кадр)."
        )

    volume = np.stack(all_grids)

    print("Saving binary data...")
    volume = np.transpose(volume, (0, 3, 2, 1))  # (t, z, y, x)
    volume.tofile("temperature_field.bin")

    meta = {
        "resolution": GRID_RESOLUTION,
        # "timestamps": list(time_slices.keys()),
        # "shape": list(volume.shape)  # [nt, nx, ny, nz]
    }
    data_json.update(meta)

    print("Saving metadata...")
    # with open("temperature_meta.json", "w") as f:
    with open(json_path, mode='w') as f:
        json.dump(data_json, f)

    print("Saving debug JSON slice...")

    debug = {
        "shape": list(volume.shape),  # [nt, nx, ny, nz]
        "sample_slice_xy": volume[0, :, :, volume.shape[3] // 2].tolist(),  # middle Z slice
        "sample_slice_xz": volume[0, :, volume.shape[2] // 2, :].tolist(),
        "sample_values": volume.flatten()[:200].tolist()
    }

    with open("debug_temperature.json", "w") as f:
        json.dump(debug, f)

    print("Done.")


# =========================
# ENTRY POINT
# =========================

if __name__ == "__main__":
    match len(sys.argv):
        case 1:
            svg_path    = "map.svg"
            json_path   = "data.json"
            output_path = "temperature_field.json"
        case 3:
            svg_path    = sys.argv[1]
            json_path   = sys.argv[2]
            output_path = "temperature_field.json"
        case 4:
            svg_path    = sys.argv[1]
            json_path   = sys.argv[2]
            output_path = sys.argv[3]

    # try:
    build_temperature_field(
        svg_path=svg_path,
        json_path=json_path,
        output_path=output_path
    )
    # except:
    #     raise IndexError("Wrong arguments. Try help for info")