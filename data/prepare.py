"""Prepare HEC-RAS data."""

import argparse
from pathlib import Path

import geopandas as gpd
import h5py
import numpy as np
import rasterio
import yaml

from constants.features import (
    DYNAMIC_EDGES, DYNAMIC_NODES, EPS, INTERVAL, ROOT, STATIC_EDGES, STATIC_NODES, event_files,
)

GEOMETRY = "Geometry/2D Flow Areas/Perimeter 1"
SERIES = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series"
BOUNDARIES = (1248, 1253, 1129)  # inlet, outlets
SPIN_UP = 259200  # seconds


def terrain(directory: Path, output: Path, xy: np.ndarray) -> list[np.ndarray]:
    names = ["aspect_dem.tif", "flow_acc_dem.tif", "curvature_dem.tif"]
    if not all((directory / name).is_file() for name in names):
        from whitebox import WhiteboxTools

        tools = WhiteboxTools()
        tools.set_verbose_mode(False)
        filled = str(output / "filled_dem.tif")
        pointer = str(output / "flow_dir_dem.tif")
        tools.fill_depressions(str(directory / "DEM.tif"), filled)
        tools.aspect(filled, str(output / names[0]))
        tools.d8_pointer(filled, pointer)
        tools.d8_flow_accumulation(pointer, str(output / names[1]))
        tools.total_curvature(filled, str(output / names[2]))
        directory = output

    columns = []
    for name in names:
        with rasterio.open(directory / name) as raster:
            row, col = rasterio.transform.rowcol(raster.transform, *xy.astype("float32").T)
            if np.any((row < 0) | (col < 0) | (row >= raster.height) | (col >= raster.width)):
                raise ValueError(f"Cell outside {name}. Check geometry and coordinate system.")
            columns.append(raster.read(1)[row, col])
    return columns


def mesh(raw: Path, output: Path, geometry: h5py.Group):
    directory = raw / "GEOMETRY"
    cells = gpd.read_file(directory / "cell_centers_with_ele.shp")
    links = gpd.read_file(directory / "links_with_slope.shp")
    xy = cells[["X", "Y"]].to_numpy(dtype=np.float64)
    extent = np.ptp(xy, axis=0)
    coords = ((xy - (xy.min(0) + xy.max(0)) / 2) / (extent.max() / 2 + 1e-8)).astype("f4")
    endpoints = links[["from_node", "to_node"]].to_numpy(dtype=np.int64)
    if not np.array_equal(cells.CC_index, np.arange(len(cells))) or not np.array_equal(
        endpoints, geometry["Faces Cell Indexes"][:]
    ):
        raise ValueError("Node or face order differs from the updated Wollombi geometry.")

    ghosts = np.isnan(geometry["Cells Minimum Elevation"][:])
    n = int((~ghosts).sum())
    if not ghosts[list(BOUNDARIES)].all() or ghosts[:n].any():
        raise ValueError("Unexpected boundary node IDs or ghost cell order.")
    interior = ~ghosts[endpoints].any(1)
    boundary = np.isin(endpoints, BOUNDARIES).any(1)
    order = np.r_[np.flatnonzero(interior), np.flatnonzero(boundary)]
    pairs = endpoints[order].copy()
    for i, old in enumerate(BOUNDARIES):
        pairs[pairs == old] = n + i
    reverse = (pairs[:, 1] == n) | (pairs[:, 0] > n)
    pairs[reverse] = pairs[reverse, ::-1]
    inlet = pairs[:, 0] == n
    outlet = pairs[:, 1] > n
    if pairs.max() >= n + 3 or not inlet.any() or not outlet.any():
        raise ValueError("Unexpected endpoint mapping at the mesh boundaries.")
    np.savez(output / "boundary_condition_masks.npz", boundary_nodes_mask=np.arange(n + 3) >= n,
             boundary_edges_mask=inlet | outlet, inflow_edges_mask=inlet, outflow_edges_mask=outlet)

    aspect, accumulation, curvature = terrain(directory, output, xy)
    area = geometry["Cells Surface Area"][:].astype("f4")
    features = {
        "position_x": coords[:, 0],
        "position_y": coords[:, 1],
        "area": area,
        "elevation": cells.Elevation1,
        "aspect": aspect,
        "roughness": geometry["Cells Center Manning's n"][:],
        "flow_accumulation": accumulation,
        "curvature": curvature,
    }
    nodes = np.column_stack([features[name] for name in STATIC_NODES]).astype("f4")
    dx = coords[endpoints[:, 0]] - coords[endpoints[:, 1]]
    edges = np.column_stack((
        geometry["Faces NormalUnitVector and Length"][:, 2], links.length, links.slope, dx,
    )).astype("f4")
    nodes = np.pad(nodes[:n], ((0, 3), (0, 0)))
    edges = edges[order]
    edges[inlet | outlet] = 0
    return nodes, edges, pairs.T, (area, n, order, reverse, inlet, endpoints)


def simulation(path: Path, mapping: tuple) -> tuple[np.ndarray, np.ndarray]:
    area, n, order, reverse, inlet, endpoints = mapping
    with h5py.File(path, "r") as file:
        if not np.array_equal(file[GEOMETRY + "/Faces Cell Indexes"][:], endpoints):
            raise ValueError(f"Different mesh in {path.name}")
        series = file[SERIES]
        seconds = np.rint(series["Time"][:].astype("f8") * 86400).astype(int)
        if not np.all(np.diff(seconds) == 300):
            raise ValueError(f"Expected five-minute samples in {path.name}")
        block = series["2D Flow Areas/Perimeter 1"]
        volume = block["Cell Volume"][:, :n].astype("f4").clip(0, 100000)
        flow = block["Face Flow"][:].astype("f4")[:, order]
        flow[:, reverse] *= -1
        key = "Cell Cumulative Precipitation Depth"
        rain = np.zeros_like(volume)
        if key in block:
            cumulative = block[key][:, :n].astype("f4") / 1000 * area[:n]
            rain[:-1] = np.diff(cumulative, axis=0)

    width = INTERVAL // 300
    start = SPIN_UP // 300
    count = (len(volume) - start) // width
    if count < 8:
        raise ValueError(f"Insufficient samples after spin-up in {path.name}")

    def bins(values):
        return values[start:start + count * width].reshape(count, width, -1)

    edges = bins(flow).mean(1)
    nodes = np.zeros((count, n + 3, 3), dtype="f4")
    nodes[:, :n, 0] = bins(flow[:, inlet].sum(1)).mean(1)
    nodes[:, :n, 1] = bins(rain).sum(1)
    nodes[:, :n, 2] = bins(volume).mean(1)
    return nodes, edges[..., None]


def normalize(arrays: list[np.ndarray], names: tuple, stats: dict, fit: bool) -> None:
    for i, name in enumerate(names):
        if fit:
            values = np.concatenate([a[..., i].ravel() for a in arrays])
            stats[name] = {"mean": float(values.mean()), "std": float(values.std())}
        if name not in ("position_x", "position_y"):
            for array in arrays:
                array[..., i] = (array[..., i] - stats[name]["mean"]) / (stats[name]["std"] + EPS)
        if not all(np.isfinite(array[..., i]).all() for array in arrays):
            raise ValueError(f"Non-finite values in {name}")


def prepare(raw: Path, output: Path) -> None:
    raw, output = raw.resolve(), output.resolve()
    if output.is_relative_to(raw):
        raise ValueError("Keep processed files outside the raw input directory.")
    simulations = raw / "HEC-RAS Results"
    if not simulations.is_dir():
        simulations = raw / "HEC-RAS_Results"
    splits = event_files()
    for events in splits.values():
        for filename in events.values():
            if not (simulations / filename).is_file():
                raise FileNotFoundError(simulations / filename)
    output.mkdir(parents=True, exist_ok=False)
    with h5py.File(simulations / next(iter(splits["train"].values())), "r") as file:
        nodes, edges, index, mapping = mesh(raw, output, file[GEOMETRY])
    stats = {}
    normalize([nodes], STATIC_NODES, stats, True)
    normalize([edges], STATIC_EDGES, stats, True)
    np.savez(output / "constant_values.npz", static_nodes=nodes, static_edges=edges,
             edge_index=index, node_columns=STATIC_NODES, edge_columns=STATIC_EDGES)
    for split, events in splits.items():
        values = []
        for event, filename in events.items():
            print(f"Reading {split} event {event}", flush=True)
            values.append(simulation(simulations / filename, mapping))
        rainfall = [x[:, :, 1].copy() for x, _ in values]
        normalize([x for x, _ in values], DYNAMIC_NODES, stats, split == "train")
        normalize([a for _, a in values], DYNAMIC_EDGES, stats, split == "train")
        for event, (x, a), rain in zip(events, values, rainfall):
            np.savez(output / f"dynamic_values_event_{event}.npz", dynamic_nodes=x,
                     dynamic_edges=a, node_rainfall_per_ts=rain)
    (output / "features_stats.yaml").write_text(yaml.safe_dump(stats), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/datasets/raw")
    parser.add_argument("--out", type=Path, default=ROOT / "data/datasets/processed")
    args = parser.parse_args()
    prepare(args.raw, args.out)
