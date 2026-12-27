"""
Agents for buildings of any size (version 2).

Version 1 trained on two-room buildings only. On larger plans its verdict fell to the level of
always giving the same answer (docs/bigger-buildings.md). Three things were behind it:

- A door agent that is wrong on one door in twenty is fine in a building with two doors and
  useless in one with twenty. The values sit within a few millimetres of the limits, and a plain
  network draws a soft line there. `Limits` gives it steps whose place and sharpness are learned.
- Four rounds of message passing see four rooms far, however long the building is. `RouteAgent`
  repeats ONE learned step until nothing changes any more: a room is reached if some neighbour
  is reached, the door between them is passable and the neighbour can be crossed. That is how a
  person would walk through the plan with a pencil, and it does not care about the number of rooms.
- The training loss counts the rare answer "fails" up to twenty times (train.pos_weight). For a value
  that is not in the file the agent then says 0.5 where it means one in twenty. Two such guesses do
  little harm, forty of them condemn every building. `Agent.unweight` takes the factor out again.

Nothing here knows the ADA limits. What the agents took them to be can be read off afterwards
(scripts/learned_limits.py).

Same input (graph_builder.to_pyg) and output (logits) as the agents in models.py.
"""
from __future__ import annotations

import torch
from torch import nn

from src.ada.graph_builder import EDGE_FEATURES, NODE_FEATURES, SIDES
from src.ada.rules import DOOR_RULES

DOOR, ROOM, WALL = len(EDGE_FEATURES), len(NODE_FEATURES), len(SIDES)
#: pairs of SIDES on opposite walls, and the axis along which such doors are compared (0 = x, 1 = y)
FACING = {(0, 1): 0, (1, 0): 0, (2, 3): 1, (3, 2): 1}


class Scale(nn.Module):
    """Mean and standard deviation of the training split. Values outside its range are clamped to it,
    a missing value (0 and its flag) becomes the mean."""

    def __init__(self, n: int):
        super().__init__()
        self.n = n
        for name, value in (("mean", 0.0), ("std", 1.0), ("low", -1e9), ("high", 1e9)):
            self.register_buffer(name, torch.full((n,), value))

    @torch.no_grad()
    def fit(self, t: torch.Tensor) -> None:
        for j in range(self.n):
            v = t[t[:, self.n + j] == 0, j]
            self.mean[j], self.std[j], self.low[j], self.high[j] = v.mean(), v.std().clamp(min=1e-3), v.min(), v.max()

    def forward(self, t):
        v = (torch.minimum(torch.maximum(t[:, :self.n], self.low), self.high) - self.mean) / self.std
        return torch.cat([v * (1 - t[:, self.n:2 * self.n]), t[:, self.n:2 * self.n]], 1)


class Agent(nn.Module):
    """An agent whose probabilities mean what they say."""

    def __init__(self, outputs: int = 1):
        super().__init__()
        self.register_buffer("shift", torch.zeros(outputs))

    def unweight(self, pos_weight: torch.Tensor) -> None:
        """Undo the class weight of the finished training: a weighted loss moves the best logit by
        log(weight), whatever the input. A measured value hardly notices, its answer is near 0 or 1."""
        self.shift.copy_(torch.log(pos_weight).view_as(self.shift))


class Limits(nn.Module):
    """Soft steps at learned places. The network can put one exactly on a limit and make it steep."""

    def __init__(self, values: int, steps: int = 8):
        super().__init__()
        self.at = nn.Parameter(torch.linspace(-1.6, 1.6, steps).repeat(values, 1))
        self.steep = nn.Parameter(torch.full((values, steps), 2.0))
        self.values, self.out = values, values * steps

    def forward(self, t):
        gap = t[:, :self.values].unsqueeze(-1) - self.at
        return torch.cat([torch.sigmoid(gap * self.steep.exp()).flatten(1), t], 1)


def head(limits: Limits, extra: int, hidden: int, out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(limits.out + 2 * limits.values + extra, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out))


class DoorAgent(Agent):
    """Per door: does it fail 404.2.3 / 404.2.5 / 404.2.7 / 404.2.4? The rooms on both sides are
    part of the input, their size says something about a clearance that is not in the file."""

    def __init__(self, hidden: int = 64):
        super().__init__(len(DOOR_RULES))
        self.door, self.room = Scale(DOOR), Scale(ROOM)
        self.limits = Limits(DOOR)
        self.head = head(self.limits, 2 * (2 * ROOM + 1), hidden, len(DOOR_RULES))

    def fit(self, graphs) -> None:
        self.door.fit(torch.cat([g.door_attr for g in graphs]))
        self.room.fit(torch.cat([g.x[g.x[:, -1] == 0] for g in graphs]))

    def forward(self, data):
        rooms = torch.cat([self.room(data.x), data.x[:, -1:]], 1)
        a, b = rooms[data.door_index[0]], rooms[data.door_index[1]]
        return self.head(torch.cat([self.limits(self.door(data.door_attr)), a + b, (a - b).abs()], 1)) - self.shift


class RoomAgent(Agent):
    """Per room: is there too little space to turn around (304.3.1)?"""

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.room = Scale(ROOM)
        self.limits = Limits(ROOM)
        self.head = head(self.limits, 0, hidden, 1)

    def fit(self, graphs) -> None:
        self.room.fit(torch.cat([g.x[g.x[:, -1] == 0] for g in graphs]))

    def forward(self, data):
        return self.head(self.limits(self.room(data.x))).squeeze(-1) - self.shift


def crossings(data):
    """Every way of crossing a room: in through one door, out through another.

    Returns (first, second, room, slant, facing). `first` and `second` are directed doors (columns of
    edge_index), `slant` is the offset of the two doors divided by the depth of the room if they are on
    opposite walls, else 0."""
    src, dst = data.edge_index
    door = torch.arange(len(src), device=src.device) // 2           # both directions follow each other
    outside = data.x[:, -1] > 0.5
    pair = (dst.unsqueeze(1) == src.unsqueeze(0)) & (door.unsqueeze(1) != door.unsqueeze(0))
    pair &= ~outside[dst].unsqueeze(1) & ~outside[dst].unsqueeze(0)
    first, second = pair.nonzero(as_tuple=True)
    room = dst[first]
    walls = data.edge_attr[:, 2 * DOOR:]                             # wall in the source room, in the target room
    side_in, side_out = walls[first, WALL:].argmax(1), walls[second, :WALL].argmax(1)
    slant, facing = torch.zeros(len(first)), torch.zeros(len(first))
    for (a, b), axis in FACING.items():
        hit = (side_in == a) & (side_out == b)
        off = (data.door_pos[door[first[hit]], axis] - data.door_pos[door[second[hit]], axis]).abs()
        slant[hit] = off / data.x[room[hit], 1 - axis].clamp(min=0.1)     # depth: the length for S / N, the width for W / E
        facing[hit] = 1.0
    return first, second, room, slant, facing


class RouteAgent(Agent):
    """Per room: can it be reached from the entrance? One learned step, repeated to the end."""

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.door, self.room, self.way = Scale(DOOR), Scale(ROOM), Limits(1, 8)
        self.door_limits, self.room_limits = Limits(DOOR), Limits(ROOM)
        self.passable = head(self.door_limits, 0, hidden, 1)
        self.crossable = head(self.room_limits, self.way.out + 3, hidden, 1)

    def fit(self, graphs) -> None:
        self.door.fit(torch.cat([g.door_attr for g in graphs]))
        self.room.fit(torch.cat([g.x[g.x[:, -1] == 0] for g in graphs]))

    def forward(self, data):
        src, dst = data.edge_index
        opens = torch.sigmoid(self.passable(self.door_limits(self.door(data.door_attr)))).squeeze(-1)
        opens = opens.repeat_interleave(2)
        first, second, room, slant, facing = crossings(data)
        zero = torch.zeros_like(slant)
        shape = torch.cat([self.way(torch.stack([slant * 4 - 1, zero], 1)), facing.unsqueeze(1)], 1)
        crosses = torch.sigmoid(self.crossable(torch.cat([self.room_limits(self.room(data.x))[room], shape], 1))).squeeze(-1)

        start = opens * (data.x[src, -1] > 0.5)
        step = crosses * opens[second]
        came = start                                       # how sure we are to stand behind each directed door
        for _ in range(len(src)):
            new = start.scatter_reduce(0, second, came[first] * step, reduce="amax", include_self=True)
            if torch.equal(new, came):
                break
            came = new
        reached = torch.zeros(len(data.x)).scatter_reduce(0, dst, came, reduce="amax", include_self=True)
        return torch.logit(reached.clamp(1e-6, 1 - 1e-6)) - self.shift


AGENTS = {"door": DoorAgent, "room": RoomAgent, "route": RouteAgent}
