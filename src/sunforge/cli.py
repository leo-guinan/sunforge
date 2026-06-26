from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from .io import load_jsonl, write_json
from .pipeline import build_solar_system

TEMPLATE = Path(__file__).resolve().parents[2] / "templates" / "index.html"


def build_cmd(args: argparse.Namespace) -> None:
    docs = load_jsonl(args.input)
    system = build_solar_system(docs, user_id=args.user, max_planets=args.max_planets, require_umap=args.require_umap)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "sun.json", system.to_dict())
    shutil.copyfile(TEMPLATE, out / "index.html")
    (out / "README.md").write_text(_sun_readme(system.to_dict(), args.user))
    (out / ".gitignore").write_text(".DS_Store\n__pycache__/\n*.pyc\n")
    print(json.dumps({"out": str(out), "planets": len(system.planets), "reducer": system.provenance["reducer"]}, indent=2))


def init_git_cmd(args: argparse.Namespace) -> None:
    path = Path(args.path).resolve()
    _run(["git", "init", "-b", "main"], cwd=path)
    _run(["git", "add", "."], cwd=path)
    _run(["git", "commit", "-m", "Initial proof-of-search sun"], cwd=path)


def register_cmd(args: argparse.Namespace) -> None:
    manifest = json.loads(Path(args.manifest).read_text())
    title = f"Register sun: {args.user}"
    body = _registration_body(args.sun_repo, args.user, manifest)
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False) as f:
        f.write(body)
        body_path = f.name
    cmd = ["gh", "issue", "create", "--repo", args.root_repo, "--title", title, "--body-file", body_path]
    out = _run(cmd)
    print(out.strip())


def _registration_body(sun_repo: str, user: str, manifest: dict) -> str:
    sun = manifest["sun"]
    planets = manifest.get("planets", [])
    lines = [
        "## Sun registration",
        "",
        f"- User: `{user}`",
        f"- Sun repo: {sun_repo}",
        f"- Sun id: `{sun['id']}`",
        f"- Documents: {sun['document_count']}",
        f"- Words: {sun['word_count']}",
        f"- Active days: {sun['active_days']}",
        f"- Reducer: `{manifest['provenance'].get('reducer')}`",
        f"- Clusterer: `{manifest['provenance'].get('clusterer')}`",
        "",
        "## Planets",
    ]
    for p in planets:
        lines.append(f"- `{p['id']}` — **{p['name']}**: {p['artifact_count'] if 'artifact_count' in p else len(p.get('artifacts', []))} artifacts, receipt `{p['receipt_id']}`")
    lines += [
        "",
        "## Registration claim",
        "",
        "This issue is a public broadcast that the sun exists and can be visited. The claim is intentionally narrow: a repository was generated from a public-safe corpus, clustered into UMAP planets, and published with quote-backed artifacts.",
        "",
        "Falsifiers:",
        "- The linked repo is inaccessible.",
        "- `sun.json` is missing or malformed.",
        "- Planets have no quote-backed artifacts.",
        "- Private/non-public data was committed.",
    ]
    return "\n".join(lines) + "\n"


def _sun_readme(system: dict, user: str) -> str:
    planets = "\n".join(f"- {p['name']} — {len(p.get('artifacts', []))} artifacts, receipt `{p['receipt_id']}`" for p in system.get("planets", []))
    return f"""# {system['museum_copy']['title']}

A generated proof-of-search sun repo for `{user}`.

Boundary: generated sun repos are only as complete as the public-safe input corpus. If the source is a seed excerpt rather than a full archive, this proves the creation/registration loop, not comprehensive reputation.

Open `index.html` or serve locally:

```bash
python3 -m http.server 8899
```

## Planets

{planets}

## Provenance

- Embedding: `{system['provenance']['embedding']}`
- Reducer: `{system['provenance']['reducer']}`
- Clusterer: `{system['provenance']['clusterer']}`

This is not an authority claim. It is a visitable receipt map.
"""


def _run(cmd: list[str], cwd: Path | None = None) -> str:
    proc = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, check=True)
    return proc.stdout


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sunforge")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("input")
    b.add_argument("--user", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--max-planets", type=int, default=7)
    b.add_argument("--require-umap", action="store_true")
    b.set_defaults(func=build_cmd)

    g = sub.add_parser("init-git")
    g.add_argument("path")
    g.set_defaults(func=init_git_cmd)

    r = sub.add_parser("register")
    r.add_argument("--root-repo", required=True)
    r.add_argument("--sun-repo", required=True)
    r.add_argument("--user", required=True)
    r.add_argument("--manifest", required=True)
    r.set_defaults(func=register_cmd)
    return p


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
