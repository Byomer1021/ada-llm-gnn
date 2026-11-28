"""
Upload the web UI to a Hugging Face Space (Docker SDK) as one commit.

The Space gets: space/ (Dockerfile, README, requirements) at its root, the code the UI imports, the configs,
the main agent's system prompt, the trained agents (config/pipeline.yaml: agents.models_dir), the examples
(app/examples/; the real ones from data/real/ with their license text) and LICENSE. Files in the Space that
are not in this list are deleted, so the Space mirrors the repo.

    pip install huggingface_hub && hf auth login      # once
    python scripts/make_demo_examples.py              # if the examples or the agents changed
    python scripts/deploy_space.py --dry-run          # list what would be uploaded
    python scripts/deploy_space.py                    # byomer1021/ada-llm-gnn (public)

Uses only the standard library + huggingface_hub, so any Python with huggingface_hub runs it.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ["src/__init__.py", "src/pipeline.py", "src/ada/*.py", "src/agents/*.py", "tools/render_3d.py",
        "app/streamlit_app.py", "config/ada_rules.yaml", "config/derive.yaml", "config/pipeline.yaml",
        "prompts/main_agent_system.txt", "prompts/main_agent_examples.json", "LICENSE"]


def models_dir() -> str:
    # read without PyYAML: this script runs outside the project venv
    text = (ROOT / "config/pipeline.yaml").read_text(encoding="utf-8")
    return re.search(r"^\s*models_dir:\s*(\S+)", text, re.M).group(1)


def files() -> dict[str, Path]:
    """path in the Space -> local file"""
    out = {p.name: p for p in (ROOT / "space").iterdir() if p.is_file()}
    for pattern in CODE:
        for p in sorted(ROOT.glob(pattern)):
            out[p.relative_to(ROOT).as_posix()] = p
    md = models_dir()
    for agent in ("door", "room", "route"):
        out[f"{md}/{agent}.pt"] = ROOT / md / f"{agent}.pt"
    examples = json.loads((ROOT / "app/examples/examples.json").read_text(encoding="utf-8"))
    out["app/examples/examples.json"] = ROOT / "app/examples/examples.json"
    for e in examples:
        dest = f"app/examples/{e['file']}"
        if e["kind"] == "real":
            out[dest] = ROOT / e["source_path"]
            out[dest[:-len(".ifc")] + ".license.txt"] = ROOT / e["license_path"]
        else:
            out[dest] = ROOT / "app/examples" / e["file"]
    missing = [str(p) for p in out.values() if not p.exists()]
    if missing:
        raise SystemExit(f"missing files: {missing}")
    return out


def git_version() -> str:
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return sha + ("+local changes" if dirty else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="byomer1021/ada-llm-gnn", help="Space id (user/name)")
    ap.add_argument("--private", action="store_true", help="create the Space private (only on creation)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    fs = files()
    total = sum(p.stat().st_size for p in fs.values())
    for dest, p in sorted(fs.items()):
        print(f"{p.stat().st_size / 1024:9.0f} KB  {dest}")
    print(f"{len(fs)} files, {total / 1e6:.1f} MB; code at {git_version()}")
    if a.dry_run:
        return

    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
    api = HfApi()
    api.create_repo(a.repo, repo_type="space", space_sdk="docker", private=a.private, exist_ok=True)
    present = set(api.list_repo_files(a.repo, repo_type="space"))
    ops = [CommitOperationAdd(path_in_repo=dest, path_or_fileobj=str(p)) for dest, p in sorted(fs.items())]
    ops += [CommitOperationDelete(path_in_repo=f) for f in sorted(present - set(fs) - {".gitattributes"})]
    info = api.create_commit(a.repo, repo_type="space", operations=ops,
                             commit_message=f"Deploy {git_version()}")
    print(f"{info.commit_url}\nhttps://huggingface.co/spaces/{a.repo}")


if __name__ == "__main__":
    main()
