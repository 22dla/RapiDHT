#!/usr/bin/env python3
"""B-603: get and check the data sets listed in experiments/datasets.toml.

    python3 tools/fetch_data.py list [--root DIR]
    python3 tools/fetch_data.py verify NAME [--path DIR]
    python3 tools/fetch_data.py fetch NAME [--path DIR] [--src DIR]

The root is --root, else $RAPIDHT_DATA, else ~/data; a data set lives in <root>/<dir>,
or wherever --path says (the author's Imperial copies are in hno-porous/data/rocks).

list    every data set with how many of its files are present and how many checked.
verify  the size and SHA-256 of every file present, against the manifest. Exit 1 if any
        differs or is missing.
fetch   downloads each missing file that has a `url` (to <file>.part, checked, then
        renamed: a failed or wrong download never leaves a file under the real name);
        for one without, prints where to get it (`page`, `note`) or, for a derived file,
        the recipe that makes it ({src} from --src, {out} the target path). Then verifies.

Only the standard library: tomllib needs Python 3.11 or later.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import pathlib
import sys
import urllib.request

import tomllib

REPO = pathlib.Path(__file__).resolve().parent.parent
MANIFEST = REPO / "experiments" / "datasets.toml"
CHUNK = 1 << 20


def load(manifest: pathlib.Path = MANIFEST) -> dict:
    with open(manifest, "rb") as f:
        return tomllib.load(f)


def data_root(root: str | None) -> pathlib.Path:
    return pathlib.Path(root or os.environ.get("RAPIDHT_DATA") or pathlib.Path.home() / "data").expanduser()


def sha256_of(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def check(path: pathlib.Path, entry: dict) -> str:
    """'ok', 'missing', or what is wrong with the file."""
    if not path.is_file():
        return "missing"
    size = path.stat().st_size
    if "bytes" in entry and size != entry["bytes"]:
        return f"size {size}, expected {entry['bytes']}"
    digest = sha256_of(path)
    if digest != entry["sha256"]:
        return f"sha256 {digest[:16]}..., expected {entry['sha256'][:16]}..."
    return "ok"


def download(url: str, target: pathlib.Path, entry: dict) -> str:
    """Downloads to target.part, checks it, renames it. Returns 'ok' or the problem."""
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    try:
        with urllib.request.urlopen(url) as response, open(part, "wb") as out:
            while block := response.read(CHUNK):
                out.write(block)
    except OSError as error:
        part.unlink(missing_ok=True)
        return f"download failed: {error}"
    status = check(part, entry)
    if status != "ok":
        part.unlink(missing_ok=True)
        return f"downloaded file rejected: {status}"
    part.replace(target)
    return "ok"


def verify(name: str, spec: dict, folder: pathlib.Path) -> bool:
    good = True
    for entry in spec["files"]:
        status = check(folder / entry["path"], entry)
        print(f"  {status:>8}  {entry['path']}" if status in ("ok", "missing") else f"  WRONG     {entry['path']}: {status}")
        good &= status == "ok"
    print(f"{name}: {'all files present and correct' if good else 'incomplete or wrong'} ({folder})")
    return good


def fetch(name: str, spec: dict, folder: pathlib.Path, src: str | None) -> bool:
    explained = False
    for entry in spec["files"]:
        target = folder / entry["path"]
        if check(target, entry) == "ok":
            continue
        if entry.get("url"):
            print(f"  downloading {entry['path']}")
            status = download(entry["url"], target, entry)
            if status != "ok":
                print(f"  {entry['path']}: {status}")
        elif entry.get("recipe"):
            command = entry["recipe"].format(src=src or "<source folder>", out=target)
            print(f"  make {entry['path']}:\n      {command}")
        elif not explained:
            print(f"{name}: no direct link for scripts. Get the files from\n  {spec.get('page', '?')}")
            if spec.get("note"):
                print("  " + spec["note"])
            print(f"and put them under {folder} as listed:")
            explained = True
        if explained and not entry.get("url") and not entry.get("recipe"):
            print(f"      {entry['path']}")
    return verify(name, spec, folder)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("list", "verify", "fetch"))
    parser.add_argument("name", nargs="?", help="data set (all for list)")
    parser.add_argument("--root", help="data root (default $RAPIDHT_DATA or ~/data)")
    parser.add_argument("--path", help="this data set's folder, instead of <root>/<dir>")
    parser.add_argument("--src", help="for derived files: the source folder of the recipes")
    parser.add_argument("--manifest", type=pathlib.Path, default=MANIFEST)
    args = parser.parse_args(argv)

    sets = load(args.manifest)
    root = data_root(args.root)

    def folder(name: str) -> pathlib.Path:
        return pathlib.Path(args.path).expanduser() if args.path else root / sets[name]["dir"]

    if args.command == "list":
        for name, spec in sets.items():
            present = sum((folder(name) / e["path"]).is_file() for e in spec["files"])
            print(f"{name:14} {present:>3} / {len(spec['files']):<3} files  {spec['access']:8} {spec['title']}")
            print(f"{'':14} {folder(name)}")
        return 0
    if args.name not in sets:
        parser.error(f"unknown data set {args.name!r}; known: {', '.join(sets)}")
    spec = sets[args.name]
    ok = verify(args.name, spec, folder(args.name)) if args.command == "verify" else fetch(
        args.name, spec, folder(args.name), args.src
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
