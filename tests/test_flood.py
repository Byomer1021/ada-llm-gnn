"""Version 2 agents (src/agents/flood.py): shapes, batching, and what the repeated step can and cannot do."""
import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from torch_geometric.loader import DataLoader  # noqa: E402

from src.ada.graph_builder import build_graph, to_pyg  # noqa: E402
from src.ada.layouts import draw, sample  # noqa: E402
from src.ada.rules import load_rules, make_labels  # noqa: E402
from src.agents.flood import crossings  # noqa: E402
from src.agents.models import FLOOD, build_agent, fit_inputs, targets  # noqa: E402

RULES = load_rules()


def graph(b):
    return to_pyg(build_graph(b, make_labels(b, RULES), RULES))


@pytest.fixture(scope="module")
def graphs():
    return [graph(b) for b in sample(24, sizes=[2, 4, 7, 12], seed=11)]


@pytest.mark.parametrize("agent", ["door", "room", "route"])
def test_a_batch_gives_the_same_answers_as_one_by_one(graphs, agent):
    torch.manual_seed(0)
    model = build_agent(agent, FLOOD)
    fit_inputs(model, graphs)
    model.eval()
    with torch.no_grad():
        batch = next(iter(DataLoader(graphs, batch_size=len(graphs))))
        assert model(batch).shape == targets(agent, batch)[0].shape
        assert torch.allclose(model(batch), torch.cat([model(g) for g in graphs]), atol=1e-4)


def test_every_crossing_uses_two_doors_of_one_room(graphs):
    for g in graphs:
        first, second, room, slant, facing = crossings(g)
        assert torch.equal(g.edge_index[1][first], room) and torch.equal(g.edge_index[0][second], room)
        assert not (first // 2 == second // 2).any() and not (g.x[room, -1] > 0.5).any()
        assert ((slant == 0) | (facing == 1)).all()
        # In through any door, out through any other one that leads to a room (nobody walks back out).
        outside = g.x[:, -1] > 0.5
        doors = torch.bincount(g.edge_index[0], minlength=len(g.x))
        onward = torch.bincount(g.edge_index[0][~outside[g.edge_index[1]]], minlength=len(g.x))
        assert len(room) == int((onward * (doors - 1))[~outside].sum())


def test_the_step_repeats_until_the_last_room():
    """With every door passable and every room crossable, the route agent reaches rooms any number of doors away."""
    for rooms in (3, 10, 25):
        g = graph(draw(rooms, random.Random(rooms), RULES))
        model = build_agent("route", FLOOD)
        for net in (model.passable, model.crossable):
            torch.nn.init.zeros_(net[-1].weight)
            torch.nn.init.constant_(net[-1].bias, 12.0)
        with torch.no_grad():
            reached = torch.sigmoid(model(g))[g.x[:, -1] == 0]
        assert len(reached) == rooms and (reached > 0.99).all()


def test_nothing_behind_a_closed_door_is_reached():
    g = graph(draw(8, random.Random(1), RULES))
    model = build_agent("route", FLOOD)
    torch.nn.init.zeros_(model.passable[-1].weight)
    torch.nn.init.constant_(model.passable[-1].bias, -12.0)
    with torch.no_grad():
        assert (torch.sigmoid(model(g)) < 0.01).all()


@pytest.mark.parametrize("agent", ["door", "room", "route"])
def test_unweight_turns_the_answers_into_probabilities(graphs, agent):
    """The best answer to a loss that counts "yes" w times is q = w p / (w p + 1 - p). Asked afterwards: p."""
    torch.manual_seed(0)
    model = build_agent(agent, FLOOD)
    fit_inputs(model, graphs)
    w = torch.tensor([20.0, 20.0, 5.0, 9.0] if agent == "door" else [0.5])
    with torch.no_grad():
        q = torch.sigmoid(model(graphs[0]))
        model.unweight(w)
        p = torch.sigmoid(model(graphs[0]))
    assert torch.allclose(w * p / (w * p + 1 - p), q, atol=1e-4)
    assert ((p < q) == (w > 1)).all() or torch.allclose(p, q, atol=1e-4)
