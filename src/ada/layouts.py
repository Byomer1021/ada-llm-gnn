"""
Floor plans with corridors and any number of rooms, drawn by code.

The LLM generator (src/llm/generate.py) writes two-room buildings, and the agents were
trained on nothing else. This module draws the bigger ones. No language model is needed
for that: the geometry has to be exact, and the values only have to cover both sides of
every ADA limit.

A plan grows from one corridor or room. Each new room is attached to a free stretch of an
existing wall, next to its neighbour if there is one, and gets a door there. Some pairs of
rooms that touch get a second door, so there are also ways round. The entrance is on a wall
that looks outside.

Then the values: most comply, about half of them close to the limit, and a few elements are
made to fail on purpose. The label is never set here. It comes from the rule engine
(rules.make_labels), like the labels of the LLM buildings.

    building = draw(rooms=8, rng=random.Random(0))
    buildings = sample(400, sizes=[2, 4, 8, 16], seed=1)     # half accessible, half not, at every size
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .rules import ACCESSIBLE, EXTERIOR, evaluate, load_rules

#: A door needs this much wall, frame and jambs included (mm).
DOOR_SPACE = 1300
ROOM_SIDE = (2500, 6500)
CORRIDOR_WIDTH, CORRIDOR_LENGTH = (1000, 2400), (5000, 18000)
#: Free depth in front of an outside door (mm), as in src/llm/generate.py.
OUTSIDE = 6000
STEP = 50
WALLS = "SNWE"


@dataclass(frozen=True)
class Rect:
    x0: int
    y0: int
    x1: int
    y1: int

    def meets(self, o: "Rect") -> bool:
        """Do the two overlap? Sharing a wall does not count."""
        return self.x0 < o.x1 and o.x0 < self.x1 and self.y0 < o.y1 and o.y0 < self.y1

    def wall(self, side: str) -> tuple[int, int, int]:
        """(fixed coordinate, from, to) of a wall."""
        return {"S": (self.y0, self.x0, self.x1), "N": (self.y1, self.x0, self.x1),
                "W": (self.x0, self.y0, self.y1), "E": (self.x1, self.y0, self.y1)}[side]


OPPOSITE = {"S": "N", "N": "S", "W": "E", "E": "W"}


def shared(a: Rect, b: Rect) -> tuple[str, int, int, int] | None:
    """The wall of `a` it shares with `b`: (side, fixed coordinate, from, to)."""
    for side in WALLS:
        c, s, t = a.wall(side)
        c2, s2, t2 = b.wall(OPPOSITE[side])
        if c == c2 and min(t, t2) - max(s, s2) >= DOOR_SPACE:
            return side, c, max(s, s2), min(t, t2)
    return None


def _snap(value: float) -> int:
    return int(round(value / STEP)) * STEP


def _size(kind: str, rng: random.Random) -> tuple[int, int]:
    """(across, along) of a new rectangle."""
    if kind == "corridor":
        return _snap(rng.uniform(*CORRIDOR_WIDTH)), _snap(rng.uniform(*CORRIDOR_LENGTH))
    return _snap(rng.uniform(*ROOM_SIDE)), _snap(rng.uniform(*ROOM_SIDE))


def _attach(base: Rect, side: str, size: tuple[int, int], start: int) -> Rect:
    """A rectangle of `size` (along the wall, away from it) that touches `side` of `base`."""
    c, _, _ = base.wall(side)
    along, away = size
    return {"S": Rect(start, c - away, start + along, c), "N": Rect(start, c, start + along, c + away),
            "W": Rect(c - away, start, c, start + along), "E": Rect(c, start, c + away, start + along)}[side]


def _place(kinds: list[str], rng: random.Random) -> tuple[list[Rect], list[tuple[int, int]]] | None:
    """Rectangles for the rooms and the pairs that got attached, or None if it ran out of space."""
    across, along = _size(kinds[0], rng)
    rects, links = [Rect(0, 0, along, across)], []
    for kind in kinds[1:]:
        for _ in range(60):
            # A corridor takes most of the rooms, otherwise any room that is already there.
            halls = [i for i in range(len(rects)) if kinds[i] == "corridor"]
            i = rng.choice(halls) if halls and rng.random() < 0.75 else rng.randrange(len(rects))
            side = rng.choice(WALLS)
            across, along = _size(kind, rng)
            size = (across, along) if kind == "corridor" else (along, across)
            _, s, t = rects[i].wall(side)
            # Start next to a neighbour on the same wall, or at the corner, now and then anywhere.
            spots = [s] + [w for r in rects for w in r.wall(OPPOSITE[side])[1:]
                           if r.wall(OPPOSITE[side])[0] == rects[i].wall(side)[0]]
            start = rng.choice(spots) if rng.random() < 0.8 else _snap(rng.uniform(s - size[0] / 2, t - size[0] / 2))
            new = _attach(rects[i], side, size, start)
            if any(new.meets(r) for r in rects) or shared(rects[i], new) is None:
                continue
            links.append((i, len(rects)))
            rects.append(new)
            break
        else:
            return None
    return rects, links


def _outside_wall(rects: list[Rect], i: int, rng: random.Random) -> tuple[str, int, int] | None:
    """(side, fixed coordinate, position) of a door from room i to the open air."""
    for side in rng.sample(WALLS, 4):
        c, s, t = rects[i].wall(side)
        if t - s < DOOR_SPACE:                              # the end of a narrow corridor
            continue
        for _ in range(8):
            at = _snap(rng.uniform(s + DOOR_SPACE / 2, t - DOOR_SPACE / 2))
            lane = _attach(rects[i], side, (DOOR_SPACE, 200_000), at - DOOR_SPACE // 2)
            if not any(lane.meets(r) for r in rects):
                return side, c, at
    return None


def _value(limit: float, sense: str, rng: random.Random, far: float, near: float = 30) -> float:
    """A value that complies: close to the limit half of the time."""
    m = rng.uniform(0, near) if rng.random() < 0.5 else rng.uniform(0, far)
    return round(limit + m if sense == "min" else limit - m)


def _break(limit: float, sense: str, rng: random.Random, far: float, near: float = 30) -> float:
    """A value that fails: just past the limit half of the time."""
    m = rng.uniform(1, near) if rng.random() < 0.5 else rng.uniform(near, far)
    return round(limit - m if sense == "min" else limit + m)


def draw(rooms: int, rng: random.Random, R: dict | None = None, faults: int | None = None) -> dict:
    """One building with this many rooms (corridors count as rooms)."""
    R = R or load_rules()
    if faults is None:
        faults = rng.choice([0, 0, 1, 1, 1, 2, 3])
    corridors = 0 if rooms < 4 else rng.randint(1, max(1, rooms // 6))
    kinds = ["corridor"] * (corridors > 0) + ["room"] * (rooms - corridors) + ["corridor"] * max(0, corridors - 1)
    if corridors > 1:                                      # the first corridor first, the others anywhere
        rest = kinds[1:]
        rng.shuffle(rest)
        kinds = kinds[:1] + rest
    while (placed := _place(kinds, rng)) is None:
        pass
    rects, links = placed

    doors: list[tuple[int | None, int, str, int, int]] = []          # (room a, room b, side of b, fixed, at)
    def fits(side: str, c: int, at: int) -> bool:
        flat = side in "SN"
        return all((s in "SN") != flat or fixed != c or abs(p - at) >= DOOR_SPACE for _, _, s, fixed, p in doors)

    def add(a: int, b: int) -> bool:
        side, c, s, t = shared(rects[a], rects[b])
        for _ in range(20):
            at = _snap(rng.uniform(s + DOOR_SPACE / 2, t - DOOR_SPACE / 2))
            if fits(side, c, at):
                doors.append((a, b, side, c, at))
                return True
        return False

    if not all(add(a, b) for a, b in links):
        return draw(rooms, rng, R, faults)
    for a in range(rooms):
        for b in range(a + 1, rooms):
            if (a, b) not in links and shared(rects[a], rects[b]) and rng.random() < 0.2:
                add(a, b)
    entrances = 0
    for i in [0] + rng.sample(range(rooms), rooms):
        spot = _outside_wall(rects, i, rng)
        if spot and fits(*spot):
            doors.append((None, i, *spot))
            entrances += 1
            if entrances == 2 or rng.random() < 0.8:
                break
    if not entrances:
        return draw(rooms, rng, R, faults)

    # ------------------------------------------------ numbering: from the entrance inwards, like the LLM buildings
    order = _walk(rooms, doors)
    name = {i: f"R{n + 1}" for n, i in enumerate(order)}
    dx, dy = min(r.x0 for r in rects), min(r.y0 for r in rects)
    doors.sort(key=lambda d: (d[0] is not None, max(order.index(x) for x in d[:2] if x is not None)))

    turning = R["room"]["turning_diameter_min_mm"]
    out_rooms = []
    for i in order:
        r = rects[i]
        w, l = r.x1 - r.x0, r.y1 - r.y0
        free = min(w, l)                                    # an empty corridor: its width
        if kinds[i] == "room":
            free = min(free, _value(turning, "min", rng, 900))
        out_rooms.append({"id": name[i], "x_mm": r.x0 - dx, "y_mm": r.y0 - dy, "width_mm": w, "length_mm": l,
                          "turning_space_diameter_mm": free})

    d_rules = R["door"]
    low, high = d_rules["hardware_height_mm"]
    out_doors = []
    for n, (a, b, side, c, at) in enumerate(doors):
        deep = []
        for k in (a, b):
            deep.append(OUTSIDE if k is None else (rects[k].y1 - rects[k].y0) if side in "SN" else rects[k].x1 - rects[k].x0)
        pull_room, push_room = max(deep), min(deep)         # the door opens into the deeper room
        x, y = (at, c) if side in "SN" else (c, at)
        out_doors.append({
            "id": f"D{n + 1}", "connects": [EXTERIOR if a is None else name[a], name[b]],
            "x_mm": x - dx, "y_mm": y - dy,
            "clear_width_mm": _value(d_rules["clear_width_min_mm"], "min", rng, 250),
            "threshold_height_mm": round(rng.uniform(0, d_rules["threshold_max_mm"])),
            "hardware_height_mm": round(rng.uniform(low, high)) if rng.random() < 0.7
            else rng.choice([_value(low, "min", rng, 30), _value(high, "max", rng, 30)]),
            "hardware_type": rng.choice(["Lever", "Pull handle", "Push bar"]),
            "maneuvering_pull_mm": min(pull_room, _value(d_rules["maneuvering_pull_min_mm"], "min", rng, 1200)),
            "maneuvering_push_mm": min(push_room, _value(d_rules["maneuvering_push_min_mm"], "min", rng, 1200)),
        })

    for _ in range(faults):
        if rng.random() < 0.25:
            room = rng.choice(out_rooms)
            room["turning_space_diameter_mm"] = min(room["turning_space_diameter_mm"], _break(turning, "min", rng, 400))
            continue
        door = rng.choice(out_doors)
        field = rng.choice(["clear_width_mm", "threshold_height_mm", "hardware_height_mm",
                            "maneuvering_pull_mm", "maneuvering_push_mm"])
        if field == "clear_width_mm":
            door[field] = _break(d_rules["clear_width_min_mm"], "min", rng, 165)
        elif field == "threshold_height_mm":
            door[field] = _break(d_rules["threshold_max_mm"], "max", rng, 30, near=3)
        elif field == "hardware_height_mm":
            door[field] = _break(low, "min", rng, 150) if rng.random() < 0.5 else _break(high, "max", rng, 150)
        else:
            limit = d_rules["maneuvering_pull_min_mm" if field.endswith("pull_mm") else "maneuvering_push_min_mm"]
            door[field] = min(door[field], _break(limit, "min", rng, 400))
    return {"rooms": out_rooms, "doors": out_doors}


def _walk(rooms: int, doors: list) -> list[int]:
    """Room indices in the order a visitor meets them."""
    seen = [b for a, b, *_ in doors if a is None][:1]
    for i in seen:
        for a, b, *_ in doors:
            if a is not None and i in (a, b):
                j = b if i == a else a
                if j not in seen:
                    seen.append(j)
    return seen + [i for i in range(rooms) if i not in seen]


def sample(count: int, sizes: list[int], seed: int, R: dict | None = None) -> list[dict]:
    """`count` buildings, the sizes in turn, half accessible and half not at every size."""
    R = R or load_rules()
    rng = random.Random(seed)
    out: list[dict] = []
    for k in range(count):
        rooms, want = sizes[k % len(sizes)], (k // len(sizes)) % 2 == 0
        while True:
            b = draw(rooms, rng, R)
            if (evaluate(b, R)["verdict"]["label"] == ACCESSIBLE) == want:
                break
        out.append({**b, "building_id": f"plan_{seed}_{k:05d}"})
    return out
