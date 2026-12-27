---
title: ADA accessibility check
emoji: ♿
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8501
pinned: false
license: mit
short_description: Is an IFC building wheelchair accessible? GNN agents
---

# ADA accessibility check

Upload an IFC file, or pick an example. Three GNN agents check the doors, the rooms and the route from
the entrance, and a main agent decides whether the storey is accessible to a wheelchair user under the
2010 ADA Standards, and which door or room fails which rule.

Code, method and results: [github.com/Byomer1021/ada-llm-gnn](https://github.com/Byomer1021/ada-llm-gnn)
· [version 2: buildings of any size](https://github.com/Byomer1021/ada-llm-gnn/blob/main/docs/bigger-buildings.md)
· [paper about version 1](https://github.com/Byomer1021/ada-llm-gnn/blob/main/docs/paper/main.pdf)

## What runs here

- IFC file -> graph (rooms = nodes, doors = edges) -> door, room and route GNN agents (CPU) -> main
  agent -> report and a 3D view of the checked storey.
- The main agent is the rule-based path search over the agents' findings. On 336 held-out two-room
  buildings the verdict is right on 334, on 400 fresh plans with 20 rooms on 398. The LLM main agents
  need a GPU and are not part of this demo.
- The agents were trained on two-room buildings described by LLMs and on plans with corridors and 2 to 8
  rooms drawn by code. Real files lack most of the values the rules need: door clear widths are
  estimated from the door's overall width, hardware heights cannot be checked. Results on real files
  are a demonstration, not an assessment.

## Example files

- Synthetic buildings: from the project's test split (MIT, as the code).
- `app/examples/real/fzk_house.ifc`: FZK-Haus, Institute for Automation and Applied Informatics (IAI) /
  Karlsruhe Institute of Technology (KIT); unrestricted use. Terms: `fzk_house.license.txt`.
- `app/examples/real/duplex.ifc`: BSI (2020) "Duplex Apartment Test Files", buildingSMART International;
  CC BY 4.0. Terms: `duplex.license.txt`.

Both real files via [IFC-Bench](https://huggingface.co/datasets/sylvainHellin/ifc-bench).
