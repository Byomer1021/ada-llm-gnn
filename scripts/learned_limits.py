"""
Which limits did the agents learn?

    python scripts/learned_limits.py --models models/v2

Nobody tells the agents the numbers in config/ada_rules.yaml. They only see measured values and
yes / no answers. This script reads the numbers back out of them: take a door or a room where
everything complies, move ONE value across the limit in half-millimetre steps and note where the
answer changes. A perfect agent flips between the last failing and the first passing millimetre,
e.g. at 814.5 for a limit of "at least 815".

The doors and rooms come from freshly drawn plans (src/ada/layouts.py, a seed that is used nowhere
else). For every limit: the median flip, the range that holds 90% of the flips, and how many of the
elements flip exactly once inside the window. The route agent was never asked about a single door
or room, only whether people arrive, so its limits are read from the reachability of the last room.

Output: results/learned_limits.json
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ada.graph_builder import EDGE_FEATURES, build_graph, to_pyg  # noqa: E402
from src.ada.layouts import sample  # noqa: E402
from src.ada.rules import (DOOR_FIELD_RULE, DOOR_RULES, EXTERIOR, ROOM_FIELD, evaluate, load_rules,  # noqa: E402
                           make_labels)
from src.agents.gnn_agents import load_agents  # noqa: E402

SEED = 7700
#: How far from the limit to look, and the step (mm).
WINDOW, STEP = 40.0, 0.5
THRESHOLD_WINDOW, THRESHOLD_STEP = 8.0, 0.1


def flip(values: np.ndarray, says: np.ndarray) -> float | None:
    """The place where a row of yes / no answers changes, None unless it changes exactly once."""
    at = np.flatnonzero(says[1:] != says[:-1])
    return float((values[at[0]] + values[at[0] + 1]) / 2) if len(at) == 1 else None


def grid(limit: float, field: str) -> np.ndarray:
    window, step = (THRESHOLD_WINDOW, THRESHOLD_STEP) if field == "threshold_height_mm" else (WINDOW, STEP)
    return np.arange(limit - window, limit + window + step / 2, step)


def door_limits(R: dict) -> list[tuple[str, float]]:
    d = R["door"]
    return [("clear_width_mm", d["clear_width_min_mm"]), ("threshold_height_mm", d["threshold_max_mm"]),
            ("hardware_height_mm", d["hardware_height_mm"][0]), ("hardware_height_mm", d["hardware_height_mm"][1]),
            ("maneuvering_pull_mm", d["maneuvering_pull_min_mm"]), ("maneuvering_push_mm", d["maneuvering_push_min_mm"])]


@torch.no_grad()
def door_flips(agent, building: dict, door: int, field: str, limit: float, R: dict) -> float | None:
    """The door agent's answer for one door while one of its values moves."""
    data, values = to_pyg(build_graph(building, rules=R)), grid(limit, field)
    n, j = len(values), EDGE_FEATURES.index(field)
    data.door_index = data.door_index[:, [door]].repeat(1, n)
    data.door_attr = data.door_attr[[door]].repeat(n, 1)
    data.door_attr[:, j] = torch.tensor(values / (10.0 if field == "threshold_height_mm" else 1000.0), dtype=torch.float)
    rule = DOOR_RULES.index(DOOR_FIELD_RULE[field])
    return flip(values, (torch.sigmoid(agent(data))[:, rule] >= agent.thresholds).numpy())


@torch.no_grad()
def room_flips(agent, building: dict, room: int, limit: float, R: dict) -> float | None:
    data, values = to_pyg(build_graph(building, rules=R)), grid(limit, ROOM_FIELD)
    row = data.node_names.index(building["rooms"][room]["id"])
    data.x = data.x[[row]].repeat(len(values), 1)
    data.x[:, 2] = torch.tensor(values / 1000.0, dtype=torch.float)
    return flip(values, (torch.sigmoid(agent(data)) >= agent.thresholds).numpy())


@torch.no_grad()
def route_flips(agent, building: dict, change, values: np.ndarray, R: dict) -> float | None:
    """Is every room reached while `change(building, value)` moves one number?"""
    graphs = []
    for v in values:
        b = copy.deepcopy(building)
        change(b, float(v))
        graphs.append(to_pyg(build_graph(b, rules=R)))
    batch = Batch.from_data_list(graphs)
    here = torch.sigmoid(agent(batch)) >= agent.thresholds
    here = here | (batch.x[:, -1] > 0.5)                      # the open air counts as reached
    all_in = torch.ones(len(values), dtype=torch.int64).scatter_reduce(0, batch.batch, here.long(), reduce="amin")
    return flip(values, all_in.numpy().astype(bool))


def two_rooms(rng: np.random.Generator, R: dict, straight: bool) -> dict:
    """Entrance -> R1 -> R2, everything complies. The doors of R1 face each other or need a turn."""
    w, l = (int(rng.integers(50, 130)) * 50 for _ in range(2))
    y = int(rng.integers(700, l - 699))
    second = {"x_mm": w, "y_mm": y} if straight else {"x_mm": int(rng.integers(700, w - 699)), "y_mm": l}
    far = {"x_mm": w, "y_mm": 0} if straight else {"x_mm": 0, "y_mm": l}
    fine = {"clear_width_mm": 900, "threshold_height_mm": 5, "hardware_height_mm": 1000, "hardware_type": "Lever",
            "maneuvering_pull_mm": 2000, "maneuvering_push_mm": 1700}
    return {"rooms": [{"id": "R1", "x_mm": 0, "y_mm": 0, "width_mm": w, "length_mm": l, ROOM_FIELD: 1800},
                      {"id": "R2", **far, "width_mm": w, "length_mm": l, ROOM_FIELD: 1800}],
            "doors": [{"id": "D1", "connects": [EXTERIOR, "R1"], "x_mm": 0, "y_mm": y, **fine},
                      {"id": "D2", "connects": ["R1", "R2"], **second, **fine}]}


def summary(flips: list[float | None], truth: float) -> dict:
    found = np.array([f for f in flips if f is not None])
    out = {"true_flip": truth, "elements": len(flips), "flip_once": len(found)}
    if len(found):
        low, middle, high = np.quantile(found, [0.05, 0.5, 0.95])
        out |= {"median": round(float(middle), 1), "range90": [round(float(low), 1), round(float(high), 1)]}
    return out


def main(a) -> dict:
    R, rng = load_rules(), np.random.default_rng(SEED)
    agents = load_agents(ROOT / a.models)
    result: dict = {"models": a.models, "seed": SEED, "door": {}, "room": {}, "route": {}}

    plans = sample(4 * a.count, [2, 3, 4, 6, 8], SEED, R)
    fine_doors = []
    for b in plans:
        ok = [i for i, d in enumerate(b["doors"]) if not any(make_labels(b, R)["door_rule_fails"][d["id"]].values())]
        if ok:
            fine_doors.append((b, int(rng.choice(ok))))
    for field, limit in door_limits(R):
        # Values are whole millimetres: "at least 815" flips between 814 and 815, "at most 13" between 13 and 14.
        top = field == "threshold_height_mm" or (field == "hardware_height_mm" and limit == R["door"]["hardware_height_mm"][1])
        truth = limit + 0.5 if top else limit - 0.5
        rows = [door_flips(agents["door"], b, i, field, limit, R) for b, i in fine_doors[:a.count]]
        result["door"][f"{field} {limit:g}"] = summary(rows, truth)

        def set_entrance(b, v, field=field):
            b["doors"][0][field] = v

        rows = [route_flips(agents["route"], two_rooms(rng, R, straight=bool(k % 2)), set_entrance, grid(limit, field), R)
                for k in range(a.count // 4)]
        result["route"][f"{field} {limit:g}"] = summary(rows, truth)

    turning = R["room"]["turning_diameter_min_mm"]
    fine_rooms = [(b, int(rng.integers(len(b["rooms"])))) for b in plans]
    result["room"][f"{ROOM_FIELD} {turning}"] = summary(
        [room_flips(agents["room"], b, i, turning, R) for b, i in fine_rooms[:a.count]], turning - 0.5)

    def set_turning(b, v):
        b["rooms"][0][ROOM_FIELD] = v

    result["route"][f"{ROOM_FIELD} {turning}"] = summary(
        [route_flips(agents["route"], two_rooms(rng, R, straight=False), set_turning, grid(turning, ROOM_FIELD), R)
         for _ in range(a.count // 4)], turning - 0.5)

    # Too small to turn in, doors on opposite walls: how far may they be offset? (offset / depth)
    slant, rows = R["passage"]["straight_max_slant"], []
    for _ in range(a.count // 4):
        b = two_rooms(rng, R, straight=True)
        b["rooms"][0][ROOM_FIELD] = 1300
        b["rooms"][0]["length_mm"] = b["rooms"][1]["length_mm"] = 20000      # room to move the door along the wall
        b["doors"][0]["y_mm"] = 10000

        def move(b2, s):
            b2["doors"][1]["y_mm"] = 10000 + s * b2["rooms"][0]["width_mm"]

        rows.append(route_flips(agents["route"], b, move, np.arange(0, 0.4001, 0.005), R))
    found = np.array([r for r in rows if r is not None])
    result["route"][f"slant {slant}"] = {"true_flip": slant, "elements": len(rows), "flip_once": len(found)} | (
        {"median": round(float(np.median(found)), 3),
         "range90": [round(float(q), 3) for q in np.quantile(found, [0.05, 0.95])]} if len(found) else {})

    for agent, table in ((k, result[k]) for k in ("door", "room", "route")):
        for name, row in table.items():
            print(f"{agent:<6}{name:<32}true {row['true_flip']:<8g}learned {row.get('median', '-')!s:<8}"
                  f"90% {row.get('range90', '-')}  ({row['flip_once']} of {row['elements']} flip once)")
    if a.out:
        a.out.parent.mkdir(exist_ok=True)
        a.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(f"-> {a.out}")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="models/v2")
    ap.add_argument("--count", type=int, default=200, help="doors / rooms per limit (a quarter of it for the route agent)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "learned_limits.json")
    main(ap.parse_args())
