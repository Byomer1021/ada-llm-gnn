# ADA accessibility checking of IFC buildings with LLM-generated data and GNN agents

[![tests](https://github.com/Byomer1021/ada-llm-gnn/actions/workflows/tests.yml/badge.svg)](https://github.com/Byomer1021/ada-llm-gnn/actions/workflows/tests.yml)

**Is this building accessible to a wheelchair user, and if not, which element breaks which rule of the 2010 ADA
Standards?** Given an IFC file, three graph neural network agents check the doors, the rooms and the route from
the entrance, and a main agent gives the verdict, names the violated rule and writes a report.

There was no labelled training data, so the project makes its own. A large LLM describes buildings, code writes
them to IFC, a rule engine verifies and labels every one, and a 7B model fine-tuned on the teacher's answers
writes most of the two-room buildings. Larger plans with corridors are drawn by code.

Live demo: [huggingface.co/spaces/byomer1021/ada-llm-gnn](https://huggingface.co/spaces/byomer1021/ada-llm-gnn)
(CPU, no language model, pick a building or upload an IFC file). Paper about version 1:
[docs/paper/main.pdf](docs/paper/main.pdf) (IEEE conference format, 6 pages).

| Drawn building with 20 rooms | Public IFC model (FZK-Haus, ground floor) |
|---|---|
| ![](docs/figures/plan_20_rooms.png) | ![](docs/paper/figures/fzk_house.png) |
| D5 fails ADA 404.2.4: 1378 mm on the pull side, 1525 needed. It is the only way into the room behind it | Three inner doors fail on an **estimated** clear width of 745 mm |

## Results

**The verdict no longer depends on the size of the building.** Macro F1 on 400 freshly drawn buildings per size,
half of them accessible. The agents were trained on 2 to 8 rooms and have never seen a larger building. Always
giving the same answer scores 0.33.

| Rooms | 2 | 3 | 4 | 6 | 8 | 12 | 16 | 20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Version 1 | 0.725 | 0.672 | 0.785 | 0.658 | 0.599 | 0.492 | 0.411 | 0.390 |
| **Version 2** | 0.993 | 0.987 | 0.990 | 1.000 | 1.000 | 0.993 | 0.995 | 0.995 |
| Version 2, 30% of the values missing | 0.857 | 0.876 | 0.927 | 0.922 | 0.940 | 0.930 | 0.932 | 0.935 |

Version 1 was trained on two-room buildings only and its README said so. Asked about larger ones, it called
nearly all of them inaccessible. Three reasons were in the networks and one in the graph, which silently dropped
the second of two doors between the same rooms. [docs/bigger-buildings.md](docs/bigger-buildings.md) has the
full tables, the causes and what is still missing.

**The agents were never told a limit, and they found all of them.** They see measured values and yes or no
answers. Read back from the trained networks, the smallest clear width of a door is 814.2 mm (ADA: 815) and the
smallest turning space 1523.2 mm (ADA: 1525).

### On the test buildings of the paper

336 two-room buildings that no model saw in training. The first four rows are from the paper, with 225
inaccessible and 111 accessible buildings. One rule became stricter since (straight passages), so the last row
counts 229 and 107.

| | Result |
|---|---|
| Teacher LLM (Nemotron 3 Ultra): valid buildings | 231 / 231 |
| Student (Qwen2.5-7B + LoRA) vs. the same model untuned | **81%** vs. 4% of attempts valid, 2,013 buildings |
| Building verdict, macro F1, version 1 | 0.938 (target 0.90, majority class 0.40) |
| Same, fine-tuned 7B LLM as the main agent | 0.921 (not significantly different, p = 0.23) |
| Same, untuned 7B LLM, zero-shot / few-shot | 0.569 / 0.566 |
| **Building verdict, macro F1, version 2** | **0.993** (334 of 336 right, version 1 with today's labels: 0.937) |

**With gaps in the file version 2 no longer guesses.** The paper says that version 1, when it may guess, misses
only 3 of the inaccessible buildings after 30% of the values were deleted. True, but in the same runs it also
condemned 58 of the accessible ones. Version 2 answers "not checked" instead. It condemns none and misses 73, as
many as a rule engine that skips unknown values (72). A gap in the file stays a gap in the answer.

## How it works

```
GENERATION                                              CHECK
teacher LLM -> JSON -> IFC writer -> rule engine       IFC file -> reader (+ estimates) -> room-door graph
   (verify + label) -> student LLM (LoRA) -> 2,244     -> door / room / route GNN agents (parallel)
   labelled IFC buildings                              -> main agent -> verdict + violated rule + report
layout generator -> rule engine -> 4,000 larger plans
```

- **The LLM never writes IFC.** It describes the building as JSON and our code writes the file (IfcOpenShell).
  Code, not the model, fixes the layout and the values near each ADA limit, because independent requests make a
  model return the same values every time.
- **The rule engine only labels.** It verifies the generated buildings and writes the labels. The check itself
  runs on the agents.
- **The route agent repeats one step.** A room is reached if a neighbour is reached, the door between them is
  passable and the neighbour can be crossed. Whether a room that is too small to turn in can be crossed depends
  on the walls and the offset of the two doors. What "passable" and "crossable" mean is learned. The step is
  repeated until nothing changes, so a building may have any number of rooms.
- **Missing values.** The agents are trained with deleted values and with whole properties left out. A rule
  whose value is not in the file is reported as not checked, unless the rest of the building already gives the
  failure away.

Rules checked: door clear width (404.2.3), threshold (404.2.5), hardware height (404.2.7), maneuvering clearance
(404.2.4, simplified), turning space (304.3.1) and straight passage width (403.5.1). The limits live in
[config/ada_rules.yaml](config/ada_rules.yaml).

## Quick start

Python 3.10+.

```bash
python -m venv .venv
.venv\Scripts\activate                 # Mac/Linux: source .venv/bin/activate
pip install "torch<2.16" --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python -m pytest                       # 214 tests
python scripts/by_size.py              # version 2's rows above, a few minutes on a CPU
streamlit run app/streamlit_app.py     # web UI: an example building or an uploaded IFC file
```

torch 2.16 dropped `torch.jit.script`, and torch_geometric 2.8.1 still calls it when it is imported. `requirements-lock.txt`
has the exact versions behind the numbers.

The trained agents of version 2 are in the repository ([models/v2](models/v2), 140 KB), so all three work right
after a clone. The tests score the agents on buildings with 24 rooms at every change.

The live demo is this UI with `ADA_DEMO=1` (no settings, no LLM) in a Docker Space. `space/` holds its
Dockerfile and card, `python scripts/make_demo_examples.py` picks the example buildings and
`python scripts/deploy_space.py` uploads the code, the agents and the examples.

## Reproduce

| Step | Command | Needs |
|---|---|---|
| Teacher buildings | `python -m src.llm.generate --role teacher --provider nemotron --n 200 --write-ifc` | NVIDIA API key |
| Student training data | `python -m src.llm.generate --export-sft` | |
| Student (LoRA) + 2,000 buildings | [notebooks/student_colab.ipynb](notebooks/student_colab.ipynb) | GPU (A100 / L4) |
| Graph data set (split by building) | `python -m src.agents.dataset --plans 4000` | |
| Agents | `python -m src.agents.train --agent door --conv flood --drop-frac 0.2 --drop-exports 0.3 --models-dir models/v2` (also `room` and `route`) | CPU, about an hour |
| Verdict by building size | `python scripts/by_size.py` | |
| The limits the agents learned | `python scripts/learned_limits.py` | |
| The 336 buildings of the paper | `python scripts/evaluate.py --provider rule` | the LLM buildings |
| Missing values | `python scripts/missing_data.py` | the LLM buildings |
| The tables of this page | `python scripts/tables.py` | |
| Fine-tuned LLM main agent | [notebooks/main_agent_sft_colab.ipynb](notebooks/main_agent_sft_colab.ipynb) | GPU |
| Public IFC models | `python scripts/test_real_ifc.py --folder data/real --provider rule` | IFC files, e.g. [ifc-bench](https://huggingface.co/datasets/sylvainHellin/ifc-bench) |

The LLM buildings are not in the repository (size). Without them `python -m src.agents.dataset --plans 4000`
still builds a data set, from the drawn plans alone. `python -m src.llm.generate --dry-run --n 50 --write-ifc`
runs the whole LLM chain without an API on fake answers, written to separate files.

## What it cannot do

- **Synthetic, single-storey buildings only.** Every building in training and testing was written by a language
  model or drawn by one program. Rooms are rectangles and there are no open-plan areas.
- **The labels come from my own rule engine**, so the agents learn my reading of the rules. Doors on adjacent
  walls need a turn, doors on opposite walls have to face each other, ADA 404.2.4 is simplified to a front
  approach, and maneuvering clearance is bounded by the room depth. No architect has reviewed these readings.
- **On real files the verdicts are not validated.** Real exports carry no accessibility properties. Estimated
  door widths depend on what `OverallWidth` means in each exporter: the leaf in Revit 2011, the frame-inclusive
  width in Revit 2024. On 20 public models all 18 that could be checked came out inaccessible, mostly on
  estimated widths, and two files with no `IfcSpace` cannot be checked at all.
- **The fine-tuned LLM writes wrong explanations at times**, e.g. "clear width 824 mm < 815 mm". The rule-based
  path tracing is as accurate and always consistent with its explanation. The LLM was not retrained for larger
  buildings.
- **The fine-tuned LLM needs a GPU.** Without one, the UI uses the rule-based main agent and says so.

## Layout

```
config/       ADA limits, estimates for real files, agent / main-agent settings, LoRA settings
prompts/      generation prompts, main-agent prompt, worked examples
src/ada/      rule engine, layout generator, IFC writer / reader, graph builder, report
src/llm/      teacher / student generation and verification, student training
src/agents/   data set, GNN agents (flood.py: version 2), training, main agent, its training data
models/v2/    the trained agents
scripts/      demo, evaluation, building sizes, learned limits, missing data, real files
results/      the numbers behind the tables above
app/          Streamlit UI          tools/   3D view of an IFC file
notebooks/    Colab: student, LLM main agent, fine-tuned main agent
docs/         bigger-buildings.md (version 2), paper/ (version 1, LaTeX + PDF)
tests/        214 tests
```

## License

MIT, see [LICENSE](LICENSE). The public IFC models used in the real-file test are not included and keep their
own licenses.
