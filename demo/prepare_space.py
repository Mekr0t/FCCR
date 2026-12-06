"""Stage a clean folder for the Hugging Face Docker Space repo (stdlib only).

    python demo/prepare_space.py --out <empty dir outside the git repo> [--title "..."]

The staged folder has Dockerfile (copy of demo/Dockerfile + DEMO_TRUST_PROXY=1), Dockerfile.dockerignore,
README.md (Space YAML header) and demo/ without node_modules, dist, caches and the local Dockerfile copy.
In a Space repo the build context is the repo root, so the COPY paths of the Dockerfile (demo/...) work as is.
It contains no data: the assets come from the private dataset repo at runtime.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO = REPO_ROOT / "demo"
GITHUB_URL = "https://github.com/Mekr0t/FCCR"
DEFAULT_TITLE = "Vyhľadávanie overených tvrdení"
IGNORE = shutil.ignore_patterns("node_modules", "dist", "__pycache__", ".pytest_cache", "*.pyc",
                                "Dockerfile", "Dockerfile.dockerignore", "prepare_space.py")

README = """---
title: {title}
emoji: 🔎
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# {title}

Demo of the SemEval-2025 Task 7 course project (NLP): paste a claim or a social-media post in any language
and get the 10 most similar already fact-checked claims (rank, cosine score, date, language and a link to the
public fact-check).

**Data and licence.** The app serves no dataset text. It knows only fact-check ids, embeddings, dates, public
fact-check URLs and language codes; the embeddings are kept in a private dataset repo and are loaded at start-up.
Queries are not stored or logged. The Space is a temporary demo for course grading and will be taken down afterwards.

**Contact / source code:** {github}
"""


def inside_git_repo(path: Path) -> bool:
    """True if `path` is this repository or lies under any directory that has a .git entry."""
    path = path.resolve()
    if path == REPO_ROOT or REPO_ROOT in path.parents:
        return True
    return any((p / ".git").exists() for p in (path, *path.parents))


def stage(out: Path, title: str = DEFAULT_TITLE) -> Path:
    out = out.resolve()
    if inside_git_repo(out):
        raise SystemExit(f"refusing: {out} is inside a git repository (the Space repo must be separate)")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise SystemExit(f"refusing: {out} exists and is not an empty directory")
    if not (DEMO / "backend").is_dir() or not (DEMO / "Dockerfile").is_file():
        raise SystemExit("demo/ sources not found next to this script")
    out.mkdir(parents=True, exist_ok=True)

    dockerfile = (DEMO / "Dockerfile").read_text(encoding="utf-8")
    if "\nEXPOSE 7860" not in dockerfile:
        raise SystemExit("demo/Dockerfile has no EXPOSE 7860 line to put DEMO_TRUST_PROXY before")
    dockerfile = dockerfile.replace(
        "\nEXPOSE 7860",
        "\n# Space only: behind the Hugging Face proxy the client is the right-most X-Forwarded-For entry\n"
        "ENV DEMO_TRUST_PROXY=1\nEXPOSE 7860", 1)
    (out / "Dockerfile").write_text(dockerfile, encoding="utf-8", newline="\n")
    shutil.copyfile(DEMO / "Dockerfile.dockerignore", out / "Dockerfile.dockerignore")
    shutil.copytree(DEMO, out / "demo", ignore=IGNORE)
    (out / "README.md").write_text(README.format(title=title, github=GITHUB_URL), encoding="utf-8", newline="\n")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, type=Path, help="new or empty directory outside the git repository")
    ap.add_argument("--title", default=DEFAULT_TITLE, help="Space title (README header)")
    args = ap.parse_args(argv)
    out = stage(args.out, args.title)
    files = sum(1 for p in out.rglob("*") if p.is_file())
    print(f"staged {files} files in {out}")
    print("next (after `hf auth login` and `hf repos create <user>/fccr-demo --repo-type space --space-sdk docker`):")
    print(f'  hf upload <user>/fccr-demo "{out}" . --repo-type space')
    return 0


if __name__ == "__main__":
    sys.exit(main())
