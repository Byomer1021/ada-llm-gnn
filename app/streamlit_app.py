"""
Web UI: an IFC file (uploaded, or one of the examples) -> accessible or not + the failing ADA rule
(+ report, 3D picture).

    streamlit run app/streamlit_app.py
    ADA_DEMO=1 streamlit run app/streamlit_app.py     # the public demo (Hugging Face Space): GNN agents +
                                                      # rule main agent only, no settings, no LLM

Examples: app/examples/ (scripts/make_demo_examples.py).
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from src.ada.ifc_reader import read_ifc  # noqa: E402
from src.ada.report import _limit, _value  # noqa: E402
from src.agents.main_agent import load_config  # noqa: E402
from src.pipeline import check_building  # noqa: E402

DEMO = os.environ.get("ADA_DEMO") == "1"
EXAMPLES = ROOT / "app" / "examples"
REPO = "https://github.com/Byomer1021/ada-llm-gnn"
# The system the demo runs: scripts/evaluate.py --provider rule, and results/by_size.json
TEST_RESULT = "On all 336 test buildings the verdict and the failing rules are right on 334."
PLAN_RESULT = ("Drawn by code, with more rooms than any building the agents were trained on (8 at most). Not picked by "
               "result. On 400 fresh buildings of each size the verdict is right on 397 (12 rooms) and 398 (20 rooms).")

st.set_page_config(page_title="ADA accessibility check", layout="wide")
cfg = load_config()
models_ready = all((ROOT / cfg["agents"]["models_dir"] / f"{a}.pt").exists() for a in ("door", "room", "route"))


def load_examples() -> list[dict]:
    f = EXAMPLES / "examples.json"
    if not f.exists():
        return []
    return [e for e in json.loads(f.read_text(encoding="utf-8")) if (EXAMPLES / e["file"]).exists()]


def verdict_text(v: dict) -> str:
    label = "accessible" if v["label"] == "accessible" else "not accessible"
    rules = ", ".join(f"{f['element']} {f['rule']}" for f in v["failing_rules"])
    return f"{label} ({rules})" if rules else label


@st.cache_data(max_entries=32, show_spinner=False)
def analyse(data: bytes, name: str, agents: str, provider: str) -> dict:
    """Read the file, run the check and draw the 3D picture. Cached: every click on the page reruns the script."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        path.write_bytes(data)
        b = read_ifc(str(path))
        b["building_id"] = path.stem
        res = check_building(b, agents=agents, provider=provider, cfg=cfg, rule_fallback=True)
        try:
            from render_3d import render
            png = Path(tmp) / "view.png"
            render(str(path), str(png), failing={f["element"] for f in res["decision"]["failing_rules"]}, building=b)
            res["png"] = png.read_bytes()
        except Exception as e:  # geometry the renderer cannot handle
            res["png_error"] = e.__class__.__name__
    return res


st.title("ADA accessibility check")
st.caption("Is this storey accessible to a wheelchair user under the 2010 ADA Standards, and if not, which door or "
           "room fails which rule? Three GNN agents check the doors, the rooms and the route from the entrance; "
           "the main agent gives the verdict. In a multi-storey file the entrance storey is checked.")

with st.sidebar:
    if DEMO:
        provider, agents = "rule", "gnn"
        st.header("About this demo")
        st.markdown(
            "**Rules:** door clear width (404.2.3), threshold (404.2.5), hardware height (404.2.7), maneuvering "
            "clearance (404.2.4), turning space (304.3.1), straight passage through a room (403.5.1).\n\n"
            "**How:** the IFC file becomes a graph (rooms = nodes, doors = edges). Three GNN agents read it in "
            "parallel. The main agent traces the path from the entrance over their findings. The rule engine "
            "that labelled the training data is not part of the check.\n\n"
            "**Data:** 2,244 two-room buildings described by LLMs (a 550B teacher, then a Qwen 7B student fine-tuned "
            "on its answers) and 4,000 plans with corridors and 2 to 8 rooms drawn by code. The rule engine checked "
            "and labelled them all.\n\n"
            "**Main agent here:** rule-based path search. The language models tried in its place were not more "
            "accurate (see the paper), and they need a GPU.\n\n"
            "**Limits:** one storey; doorless openings do not connect rooms; real files lack most of the values "
            "(estimated or not checked, see each result).\n\n"
            f"[Code]({REPO}) · [Paper]({REPO}/blob/main/docs/paper/main.pdf)")
    else:
        st.header("Settings")
        provider = st.selectbox("Main agent", ["auto", "local", "openai", "rule"],
                                index=["auto", "local", "openai", "rule"].index(cfg["main_agent"]["provider"]),
                                on_change=lambda: st.session_state.pop("llm_down", None),
                                help="auto = local Qwen 7B, then GPT-4.1-mini. rule = no LLM: traces the path over "
                                     "the agents' findings. If no LLM can be reached, the rule main agent decides "
                                     "(and the result says so).")
        agents = st.radio("Agents", ["gnn", "oracle"], index=0 if models_ready else 1,
                          help="oracle = rule engine in place of the GNNs; ONLY for testing before training.")
        if not models_ready:
            st.warning(f"Trained GNN agents not found in {cfg['agents']['models_dir']}/. Using the oracle "
                       f"(testing only).")

if DEMO and not models_ready:
    st.error("The trained agents are missing from this deployment.")
    st.stop()

examples = load_examples()
example, name, data = None, None, None
source = st.radio("Building", ["Example", "Upload an IFC file"], horizontal=True, label_visibility="collapsed") \
    if examples else "Upload an IFC file"
if source == "Example":
    example = st.selectbox("Example building", examples,
                           format_func=lambda e: ("Real file · " if e["kind"] == "real" else "Synthetic · ") + e["title"])
    name, data = Path(example["file"]).name, (EXAMPLES / example["file"]).read_bytes()
    if example["kind"] == "real":
        st.caption(f"{example['credit']} No ground truth. Most values the agents need are not in such files: door "
                   f"clear widths are estimated from the door's overall width, so the result depends on that "
                   f"estimate, and hardware heights cannot be checked. Read it as a demonstration of reading a real "
                   f"file, not as an assessment of the building.")
    elif example["scenario"] == "plan":
        st.caption(PLAN_RESULT)
    else:
        st.caption(f"Synthetic two-room building from the test split: the agents never saw it. The examples were "
                   f"picked by result: for each scenario the first test building the system gets right, plus the "
                   f"first one it gets wrong. {TEST_RESULT}")
else:
    up = st.file_uploader("IFC file", type=["ifc"])
    if up:
        name, data = up.name, up.getvalue()

if data:
    # an LLM that could not be reached earlier in this session is not tried again (each try waits ~10-15 s);
    # changing the main agent setting, or reloading the page, retries it
    down = st.session_state.get("llm_down")
    use = "rule" if down and down[0] == provider else provider
    try:
        with st.spinner("Reading the IFC file and running the agents..."):
            res = analyse(data, name, agents, use)
    except Exception as e:
        st.error(f"The check failed: {e}")
        st.stop()
    b, d, fnd = res["building"], res["decision"], res["findings"]
    if d.get("fallback_reason") and d["provider"].startswith("rule") and use != "rule":
        st.session_state["llm_down"] = (provider, d["fallback_reason"])
    elif use != provider:
        d["fallback_reason"] = f"Not tried again in this session: {down[1]}"
    storey = b.get("storey", {})
    left, right = st.columns([3, 2])
    with left:
        if d.get("fallback_reason"):
            st.warning(f"Main agent: {d['provider']} (fallback). {d['fallback_reason']}")
        if d["label"] == "accessible":
            st.success("ACCESSIBLE")
        else:
            st.error("NOT ACCESSIBLE")
        if example and example.get("truth"):
            t = example["truth"]
            same = d["label"] == t["label"] and \
                {(f["element"], f["rule"]) for f in d["failing_rules"]} == {(f["element"], f["rule"]) for f in t["failing_rules"]}
            st.markdown(f"**Expected:** {verdict_text(t)}. " + ("Matches." if same else "**The system differs.**"))
            st.caption("Expected = the label the rule engine wrote when the building was generated.")
        if storey.get("storeys_in_file", 1) > 1:
            st.caption(f"Checked storey: {storey['name']} ({storey['how']}; {storey['storeys_in_file']} "
                       f"storeys in the file)")
        if d.get("explanation"):
            st.write(d["explanation"])
        if d.get("not_checked"):
            st.info(f"The result holds for the rules that could be checked: {len(d['not_checked'])} rule checks "
                    f"had no value in the file (see 'Not checked').")
        if d["failing_rules"]:
            st.subheader("Failing ADA rules")
            st.table([{"Element": f["element"], "ADA rule": f["rule"], "Requirement": _limit(f["rule"]),
                       "Value (mm)": _value(fnd, f["element"], f["rule"])} for f in d["failing_rules"]])
        if d.get("warnings"):
            st.subheader("Warnings")
            for w in d["warnings"]:
                st.write("- " + w)
        if d.get("not_checked"):
            with st.expander(f"Not checked: value not in the file ({len(d['not_checked'])})"):
                st.table([{"Element": x["element"], "ADA rule": x["rule"], "Requirement": _limit(x["rule"])}
                          for x in d["not_checked"]])
        est = [{"Element": e["id"], "Value": k.replace("_mm", ""), "mm": round(e["values"][k]) if e["values"].get(k)
                is not None else None, "How": how}
               for e in fnd["doors"] + fnd["rooms"] for k, how in e.get("estimated", {}).items()]
        if est:
            with st.expander(f"Estimated values: not in the file, estimated from its geometry ({len(est)})"):
                st.table(est)
        if fnd.get("data_issues"):
            with st.expander(f"Data issues in the file ({len(fnd['data_issues'])})"):
                for i in fnd["data_issues"]:
                    st.write("- " + i)
        st.caption(f"Agents: {fnd['source']} · main agent: {d.get('provider')} · {res['seconds']} s")
        st.download_button("Download report (.md)", res["report"], file_name=f"{Path(name).stem}_report.md")
    with right:
        if res.get("png"):
            st.image(res["png"], caption="Failing doors in red")
        else:
            st.info(f"No 3D picture for this file ({res.get('png_error')}).")
    with st.expander("What each agent found"):
        st.markdown(res["report"].split("## What the agents found", 1)[-1])
