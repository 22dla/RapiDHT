#!/usr/bin/env python3
"""B-603: run an experiment from its config and keep its output with everything needed to repeat it.

    python3 tools/run_experiment.py experiments/b204_miles.toml [--set seed=2] [--out DIR] [--dry-run]

A config (experiments/*.toml) names the script and its arguments, seed included:

    [experiment]
    script = "tools/b204_miles.py"   # relative to the repository
    backlog = ["B-204"]              # optional: the tasks it belongs to
    needs = ["rapidht"]              # optional: modules whose versions are recorded
    datasets = ["korneev"]           # optional: checked with tools/fetch_data.py first
    deterministic = true             # optional: no randomness, so no seed to state

    [args]                           # --key value for each; true is a bare --key
    reps = 8
    seed = 1

--set key=value overrides an argument for this run (the override is recorded). The output
goes to the console and to <out>/<date>_<host>_<name>.txt, default experiments/results/;
beside it <...>.meta.json holds the command, the effective arguments, the git commit (and
whether tracked files had uncommitted changes, both as the run starts), the script's own SHA-256, Python and module
versions, whether rapidht sees
a GPU, the host, the start time, the duration, the exit code and the output's SHA-256.
Run it with the interpreter that has rapidht installed, e.g. hno-porous/.venv/bin/python.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib
import json
import pathlib
import platform
import socket
import subprocess
import sys
import time
from importlib import metadata

import tomllib

REPO = pathlib.Path(__file__).resolve().parent.parent


def command_line(script: pathlib.Path, args: dict) -> list[str]:
    cmd = [sys.executable, str(script)]
    for key, value in args.items():
        flag = "--" + key  # as the script's argparse spells it
        if value is True:
            cmd.append(flag)
        elif value is False or value is None:
            continue
        elif isinstance(value, list):
            cmd += [flag, *map(str, value)]
        else:
            cmd += [flag, str(value)]
    return cmd


def parse_override(text: str) -> tuple[str, object]:
    key, _, raw = text.partition("=")
    if not key or not _:
        raise argparse.ArgumentTypeError(f"--set needs key=value, got {text!r}")
    try:
        value = tomllib.loads(f"v = {raw}")["v"]  # numbers, booleans, quoted strings
    except tomllib.TOMLDecodeError:
        value = raw  # a bare word
    return key, value


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


# Import name -> distribution name, where they differ.
DISTRIBUTIONS = {"skimage": "scikit-image"}


def versions(modules: list[str]) -> dict[str, str]:
    out = {"python": platform.python_version()}
    for name in ["numpy", *modules]:
        try:
            module = importlib.import_module(name)
        except ImportError:
            out[name] = "missing"
            continue
        try:
            out[name] = metadata.version(DISTRIBUTIONS.get(name, name))
        except metadata.PackageNotFoundError:
            out[name] = str(getattr(module, "__version__", "present"))
    return out


def gpu() -> bool | None:
    try:
        import rapidht

        return bool(rapidht.cuda_available())
    except (ImportError, AttributeError):
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("config", type=pathlib.Path)
    parser.add_argument("--set", dest="overrides", action="append", default=[], type=parse_override, metavar="KEY=VALUE")
    parser.add_argument("--out", type=pathlib.Path, default=REPO / "experiments" / "results")
    parser.add_argument("--dry-run", action="store_true", help="print the command and stop")
    opts = parser.parse_args(argv)

    with open(opts.config, "rb") as f:
        config = tomllib.load(f)
    experiment = config["experiment"]
    args = dict(config.get("args", {}))
    unknown = [k for k, _ in opts.overrides if k not in args]
    if unknown:
        parser.error(f"--set {', '.join(unknown)}: not an argument of {opts.config.name} ({', '.join(args)})")
    args.update(dict(opts.overrides))
    script = (REPO / experiment["script"]).resolve()
    if not script.is_file():
        parser.error(f"{experiment['script']}: no such script")
    cmd = command_line(script, args)
    if opts.dry_run:
        print(" ".join(cmd))
        return 0

    for name in experiment.get("datasets", []):
        fetch = [sys.executable, str(REPO / "tools" / "fetch_data.py"), "verify", name]
        if subprocess.run(fetch, cwd=REPO, check=False).returncode != 0:
            print(f"data set {name} is not complete: python3 tools/fetch_data.py fetch {name}", file=sys.stderr)
            return 2

    # The tree as the run starts: an edit made while it runs is not part of it.
    commit = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    started = dt.datetime.now().astimezone()
    host = socket.gethostname()
    name = opts.config.stem
    opts.out.mkdir(parents=True, exist_ok=True)
    stem = opts.out / f"{started:%Y-%m-%d}_{host}_{name}"
    log = stem.with_suffix(".txt")
    digest = hashlib.sha256()
    t0 = time.monotonic()
    with open(log, "w", encoding="utf-8") as out:
        process = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()  # a redirected stdout is block-buffered: the log lagged the run (B-709)
            out.write(line)
            digest.update(line.encode("utf-8"))
        code = process.wait()
    meta = {
        "config": str(opts.config),
        "experiment": experiment,
        "args": args,
        "overrides": dict(opts.overrides),
        "command": cmd[1:],  # without the interpreter's path, which is per machine
        "git_commit": commit,
        "git_dirty": dirty,
        "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "versions": versions(list(experiment.get("needs", []))),
        "rapidht_gpu": gpu(),
        "host": host,
        "platform": platform.platform(),
        "started": started.isoformat(timespec="seconds"),
        "seconds": round(time.monotonic() - t0, 2),
        "exit_code": code,
        "output_sha256": digest.hexdigest(),
    }
    stem.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n-> {log.relative_to(REPO) if log.is_relative_to(REPO) else log} (+ .meta.json), exit {code}")
    return code


if __name__ == "__main__":
    sys.exit(main())
