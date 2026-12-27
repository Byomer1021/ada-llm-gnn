# Version 2: buildings with more than two rooms

Version 1 was trained and tested on two-room buildings, and its README said that larger ones were untested. This
page is what happened when they were tested, what had to change, and what is still missing. The
[paper](paper/main.pdf) describes version 1.

## The question

The LLM pipeline only writes two-room buildings, so the larger ones are drawn by code
([src/ada/layouts.py](../src/ada/layouts.py)). A plan grows from a corridor or a room. New rooms are attached to
a free stretch of wall, some neighbours get a second door, and one or two entrances look outside. Most values
comply, many of them only just, and up to three are made to fail. The label comes from the same rule engine as
before. At every size half of the buildings are accessible.

The agents were trained on the LLM buildings and on 4,000 plans with 2 to 8 rooms. They have never seen 12, 16
or 20.

## The verdict, by size of the building

Macro F1 of the verdict on 400 fresh buildings per size. Always giving the same answer scores 0.33.

| Rooms | 2 | 3 | 4 | 6 | 8 | 12 | 16 | 20 | Wrong, of 3,200 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Version 1 | 0.725 | 0.672 | 0.785 | 0.658 | 0.599 | 0.492 | 0.411 | 0.390 | 1,163 |
| Version 1's networks, trained on the new buildings | 0.905 | 0.922 | 0.952 | 0.945 | 0.952 | 0.950 | 0.947 | 0.965 | 184 |
| **Version 2** | 0.993 | 0.987 | 0.990 | 1.000 | 1.000 | 0.993 | 0.995 | 0.995 | 19 |
| Version 1's route agent alone, trained on the new buildings | 0.892 | 0.872 | 0.930 | 0.927 | 0.892 | 0.816 | 0.714 | 0.597 | 520 |
| Version 2's route agent alone | 0.993 | 0.993 | 0.995 | 0.998 | 0.998 | 0.998 | 0.998 | 0.995 | 14 |

```bash
python scripts/by_size.py --agent-sets v1=models/missing old_design=models/old_design v2=models/v2 \
    --out results/by_size.json
```

Only `models/v2` is in the repository. The other two sets come out of `src/agents/train.py` with `--conv gine`
for the doors and rooms and `--conv transit` for the route. Version 1 was trained with `--drop-frac 0.2` on the
LLM buildings alone, the second row with the options and the data of version 2.

The second row answers an obvious question: would it have been enough to train the old networks on the new
buildings? For most of the way, yes. Out of 3,200 verdicts version 1 gets 1,163 wrong, the same networks trained
on the new buildings 184, and version 2 gets 19 wrong. Those 19 are failures it missed, it condemned none of the
accessible buildings. What new data alone does not repair is the route agent. Beyond the sizes it was trained on
the old one falls apart, from 0.892 at eight rooms to 0.597 at twenty.

## What was wrong

**The limits were soft.** The values sit within a few millimetres of the ADA limits on purpose, and a plain
network draws a soft line there. A door agent that is wrong on one door in twenty is fine in a building with two
doors and useless in one with twenty. The new agents have steps whose place and steepness are learned (`Limits`
in [src/agents/flood.py](../src/agents/flood.py)).

**The route agent could only see four rooms far.** Four rounds of message passing reach four rooms, however long
the building is. The new route agent repeats one learned step until nothing changes any more: a room is reached
if a neighbour is reached, the door between them is passable and the neighbour can be crossed. That is how a
person walks through a plan with a pencil. The number of rooms does not matter to it. More rounds were not the
answer: in a first trial on 1,400 plans an old agent with twelve rounds got 35% of the plans with twenty rooms
completely right, one with four got 27%, and the new agent 94%.

**Guesses piled up.** The training loss counts the rare answer "fails" up to twenty times. For a value that is
not in the file the agent then says 0.5 where it means one in twenty. Two such guesses do little harm in a
two-room building. In a building with twenty rooms there are around forty, and it was always condemned. The
weight is now taken out of the finished network again (`Agent.unweight`), which is one subtraction and changes
nothing else. The route agent on its own still adds small doubts up. With 30% of the values missing it condemns
40 of 200 accessible buildings with twenty rooms. That is why the verdict comes from the doors and rooms, one by
one, and the route agent is a second opinion.

**A second door between the same two rooms was lost.** The graph kept one edge per pair of rooms. In the public
building models 65 of 473 doors never reached the agents. The graph is a multigraph now.

**"Straight through" was too generous.** A room that is too small to turn in can still be crossed in a straight
line. Version 1 only asked whether the two doors are on opposite walls. In a two-room building they nearly
always face each other. Along a corridor they can be metres apart. Now the offset may be at most a fifth of the
depth of the room, which is the angle at which a wheelchair still fits through the narrowest legal door
([config/ada_rules.yaml](../config/ada_rules.yaml)). This is my reading, the standard gives no number. It
changed the labels of 28 of the 2,244 LLM buildings.

## Which limits did the agents learn?

Nobody tells them the numbers. They see measured values and yes or no answers. To read the limits back, take a
door where everything complies, move one value in half-millimetre steps and note where the answer changes.

| Limit (mm) | Exact answer changes at | Door or room agent | Route agent |
| --- | --- | --- | --- |
| Door, clear width at least 815 | 814.5 | 814.2 (813.8 to 814.2) | 813.8 (813.8 to 813.8) |
| Door, threshold at most 13 | 13.5 | 13.5 (13.4 to 13.5) | 13.6 (13.6 to 13.6) |
| Door, handle not lower than 865 | 864.5 | 863.0 (862.2 to 863.8) | 861.2 (861.2 to 861.2) |
| Door, handle not higher than 1220 | 1220.5 | 1222.8 (1220.8 to 1224.8) | 1221.8 (1221.8 to 1221.8) |
| Door, clearance on the pull side at least 1525 | 1524.5 | 1520.8 (1518.2 to 1522.2) | 1522.8 (1522.8 to 1522.8) |
| Door, clearance on the push side at least 1220 | 1219.5 | 1213.8 (1210.7 to 1216.2) | 1217.2 (1217.2 to 1217.2) |
| Room, turning space at least 1525 | 1524.5 | 1523.2 (1522.8 to 1524.2) | 1522.8 (1522.2 to 1523.8) |

```bash
python scripts/learned_limits.py
```

Each cell is the median over 200 doors or rooms (50 for the route agent), with the range that holds 90% of them
in brackets. No limit is off by more than six millimetres. The training data has many values close to each
limit, and that is why this works. With values spread evenly over the whole range the lines would be softer.

## When values are missing

The same buildings with 30% of the measured values deleted. The truth stays that of the complete building.

| Rooms | 2 | 3 | 4 | 6 | 8 | 12 | 16 | 20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Version 1 | 0.669 | 0.644 | 0.692 | 0.622 | 0.601 | 0.481 | 0.395 | 0.365 |
| **Version 2** | 0.857 | 0.876 | 0.927 | 0.922 | 0.940 | 0.930 | 0.932 | 0.935 |
| Rule engine, skips what it cannot check | 0.862 | 0.886 | 0.902 | 0.902 | 0.927 | 0.922 | 0.912 | 0.919 |
| Rule engine, counts it as a failure | 0.366 | 0.344 | 0.333 | 0.333 | 0.333 | 0.333 | 0.333 | 0.333 |
| Version 2: missed / false alarms | 56 / 0 | 49 / 0 | 29 / 0 | 31 / 0 | 24 / 0 | 28 / 0 | 26 / 1 | 25 / 1 |

This is where the agents gain the least. With two or three rooms they do slightly worse than a rule engine that
simply skips what it cannot check, and in larger buildings one to three points better. Neither can know a number
that is not in the file. What is missed here is missed because the failing value itself was deleted.

So a value that cannot be checked is listed as such in the report. There is one exception. When the rest of the
building gives the failure away, the agent's answer counts: the room is too narrow to turn in, or the other
clearance of the same door is too small.

The [paper](paper/main.pdf) says that version 1 misses only 3 of 225 inaccessible buildings when it may guess
the missing values. That is true, and the table below shows what the sentence leaves out. The same guesses
condemned more than half of the accessible buildings.

| 30% of the values deleted | Macro F1 | Missed, of 229 | False alarms, of 107 |
| --- | --- | --- | --- |
| Version 1, skips the rule | 0.728 | 76 | 13 |
| Version 1, guesses | 0.749 | 3 | 58 |
| **Version 2** | 0.777 | 73 | 0 |
| Rule engine, skips the rule | 0.780 | 72 | 0 |
| Rule engine, counts it as a failure | 0.428 | 0 | 105 |

These are the 336 two-room buildings of the paper with today's labels, which is why there are 229 and not 225.

### A property that a file never contains

In training, single values were deleted at random. Real files are different. A CAD program writes a property for
every door or for none, and not one of the public models below has a handle height. The first agents of version
2 answered "handle at the wrong height" for 70 of their doors. The test buildings had not shown it, because
every one of them had at least some handle heights.

Since then a third of the training buildings lack whole properties, and a missing value only leads to a failure
where something else in the building can give it away. A handle height cannot be worked out from anything, so it
is never guessed. The 70 answers are gone.

## Public building models

20 models from [ifc-bench](https://huggingface.co/datasets/sylvainHellin/ifc-bench), the storey with the
entrance. Two of them contain no rooms at all. For the other 18 nobody knows the truth, so this only compares
the agents with the rule engine on the same values, most of them estimates.

|  | Version 1 | Version 2 |
| --- | --- | --- |
| Same verdict as the rule engine | 18 of 18 | 18 of 18 |
| Same answer about a door rule | 811 of 862 | 850 of 863 |
| Same answer about a room | 419 of 428 | 424 of 428 |

The verdict says little here, one narrow door is enough and every model has one. The 13 door rules on which
version 2 and the rule engine differ are close to a limit: five doors of 825 mm were called too narrow (the
limit is 815), seven clearances of 1523.8 mm were accepted (the limit is 1525), and one clearance that is not in
the file was called too small.

## What it still cannot do

- **Every large plan here was drawn by one program.** Rooms are rectangles, corridors are straight, there are no
  open-plan areas and no stairs. A real floor plan will find gaps that these do not have.
- **The labels are my reading of the rules**, as in version 1. No architect has checked it.
- **One storey.** Lifts and ramps are out of scope.
- **At most three elements fail in a drawn building, whatever its size.** So a missing value in a large building
  is less likely to hide a failure than one in a small building, and the agents do not know that. They judge
  each value on its own, and that is why the report gives no overall probability.
- **The language model as main agent was not retrained.** It learned from version 1's findings in two-room
  buildings. The default main agent is the path search.
