#!/usr/bin/env python
"""Upload a staged release to Hugging Face, one commit per logical change.

    python scripts/publish_hf.py --release v1 --dataset STAGE/dataset --model STAGE/model [--dry-run]
    python scripts/publish_hf.py --release v1.2 --model STAGE/model [--dry-run]

Files that only work together travel together (weights, ONNX, config and front
end), and each card goes last because it describes what the commits before it
added. The repositories a release touches are tagged with its name afterwards
(v1 first tagged the revisions it replaced v0). Re-running after an
interruption skips what is already on the Hub.
"""
import argparse
from fnmatch import fnmatch
from pathlib import Path

REPO = "brenorb/tiny-broca"
RELEASES = {
    "v1": {
        "before": ("v0", "v0 release (118k steps)"),
        "message": "v1 release",
        "commits": (
            ("dataset", ("batch4/*",), "Data: batch4, new coverage"),
            ("dataset", ("batch5/*", "v1_superseded.txt"), "Data: batch5, v0 sentences regenerated from spoken forms"),
            ("dataset", ("annotations-v1/*",), "Data: v1 annotations"),
            ("dataset", ("references/voices.json",), "Data: credit F1 to its own source clip"),
            ("dataset", ("generation/*",), "Scripts: v1 corpus and generation"),
            ("dataset", ("README.md",), "Card: v1 dataset"),
            ("model", ("tiny-broca.pt", "onnx/*", "config.json", "text.py"), "Model: v1 weights, ONNX, config and front end"),
            ("model", ("samples/*",), "Samples: v1 audio"),
            ("model", ("README.md", "LICENSE.md"), "Card: v1 results"),
        ),
    },
    "v1.2": {
        "message": "v1.2 release: mixed voiced excitation, v1 weights",
        "commits": (
            ("model", ("tiny-broca.pt", "onnx/*", "config.json"), "Model v1.2: mixed voiced excitation, same weights"),
            ("model", ("samples/*",), "Samples: v1.2 audio"),
            ("model", ("README.md",), "Card: v1.2"),
        ),
    },
}


def plan(stages, commits):
    """The commits with their files. Stops if a staged file is in none or in two."""
    missing = {kind for kind, _, _ in commits} - set(stages)
    if missing:
        raise SystemExit(f"no staged folder for: {sorted(missing)}")
    staged = {kind: {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
              for kind, root in stages.items()}
    planned, claimed = [], {kind: set() for kind in stages}
    for kind, patterns, message in commits:
        files = sorted(f for f in staged[kind] if any(fnmatch(f, pattern) for pattern in patterns))
        if not files:
            raise SystemExit(f"nothing staged for {kind} commit: {message}")
        if claimed[kind] & set(files):
            raise SystemExit(f"{kind} files in two commits: {sorted(claimed[kind] & set(files))}")
        claimed[kind].update(files)
        planned.append((kind, patterns, message, files))
    left = {kind: sorted(staged[kind] - claimed[kind]) for kind in stages if staged[kind] - claimed[kind]}
    if left:
        raise SystemExit(f"staged files in no commit: {left}")
    return planned


def tag(api, kinds, name, message):
    for kind in kinds:
        api.create_tag(REPO, tag=name, repo_type=kind, tag_message=message, exist_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", choices=sorted(RELEASES), required=True)
    ap.add_argument("--dataset", type=Path)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--dry-run", action="store_true", help="check and print the commits, upload nothing")
    args = ap.parse_args()
    release = RELEASES[args.release]
    stages = {kind: root for kind, root in (("dataset", args.dataset), ("model", args.model)) if root}
    commits = plan(stages, release["commits"])
    for kind, _, message, files in commits:
        megabytes = sum((stages[kind] / f).stat().st_size for f in files) / 1e6
        print(f"{kind:7s} {message} ({len(files)} files, {megabytes:.1f} MB)")
    if args.dry_run:
        return

    from huggingface_hub import HfApi
    api = HfApi()
    kinds = sorted({kind for kind, _, _, _ in commits})
    if "before" in release:
        tag(api, kinds, *release["before"])  # before the first commit moves main
    for kind, patterns, message, _ in commits:
        api.upload_folder(repo_id=REPO, repo_type=kind, folder_path=stages[kind],
                          allow_patterns=list(patterns), commit_message=message)
    tag(api, kinds, args.release, release["message"])


if __name__ == "__main__":
    main()
