from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INTERVAL = 900  # seconds
STATIC_NODES = ("position_x", "position_y", "area", "elevation", "aspect",
                "roughness", "flow_accumulation", "curvature")
STATIC_EDGES = ("face_length", "length", "slope", "relative_position_x", "relative_position_y")
DYNAMIC_NODES = ("inflow", "rainfall", "water_volume")
DYNAMIC_EDGES = ("face_flow",)
EPS = 1e-7


def event_files() -> dict[str, dict[int, str]]:
    splits = {
        "train": [*range(17, 38), *range(42, 68)],
        "val": range(68, 73),
        "test": range(38, 42),
    }
    return {
        split: {event: f"Model_01.p{event + 5}.hdf" for event in events}
        for split, events in splits.items()
    }
