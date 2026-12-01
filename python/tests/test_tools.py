"""B-603: the data manifest, tools/fetch_data.py and tools/run_experiment.py.

No network: downloads go through file:// URLs to files made here.
"""

import hashlib
import importlib.util
import json
import pathlib
import re
import subprocess
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fetch_data = load_tool("fetch_data")
run_experiment = load_tool("run_experiment")


def test_manifest_lists_sizes_and_checksums_and_how_to_get_each_file():
    sets = fetch_data.load()
    assert set(sets) >= {"imperial2015", "korneev"}
    for name, spec in sets.items():
        assert spec["access"] in ("url", "manual", "derived"), name
        assert spec["title"] and spec["dir"] and spec["files"], name
        for entry in spec["files"]:
            assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]), entry["path"]
            assert entry["bytes"] > 0, entry["path"]
            if spec["access"] == "url":
                assert entry.get("url"), entry["path"]
            if spec["access"] == "derived":
                assert "{out}" in entry["recipe"], entry["path"]


def write_manifest(tmp_path, payload, url=None):
    src = tmp_path / "source.bin"
    src.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    lines = [
        "[demo]",
        'title = "demo"',
        'access = "url"',
        'dir = "demo"',
        "[[demo.files]]",
        'path = "sub/file.bin"',
        f"bytes = {len(payload)}",
        f'sha256 = "{digest}"',
        f'url = "{url or src.as_uri()}"',
    ]
    manifest = tmp_path / "datasets.toml"
    manifest.write_text("\n".join(lines) + "\n")
    return manifest


def test_fetch_downloads_checks_and_verify_catches_corruption(tmp_path, capsys):
    manifest = write_manifest(tmp_path, b"hartley" * 1000)
    root = tmp_path / "root"
    args = ["--manifest", str(manifest), "--root", str(root)]
    assert fetch_data.main(["verify", "demo", *args]) == 1  # nothing yet
    assert fetch_data.main(["fetch", "demo", *args]) == 0
    target = root / "demo" / "sub" / "file.bin"
    assert target.read_bytes() == b"hartley" * 1000
    assert not target.with_name("file.bin.part").exists()
    assert fetch_data.main(["verify", "demo", *args]) == 0
    target.write_bytes(b"hartlez" * 1000)  # same size, other content
    assert fetch_data.main(["verify", "demo", *args]) == 1
    assert "WRONG" in capsys.readouterr().out


def test_a_wrong_download_never_lands_under_the_real_name(tmp_path):
    manifest = write_manifest(tmp_path, b"expected")
    other = tmp_path / "other.bin"
    other.write_bytes(b"tampered")  # same length, other bytes
    text = manifest.read_text().replace((tmp_path / "source.bin").as_uri(), other.as_uri())
    manifest.write_text(text)
    root = tmp_path / "root"
    assert fetch_data.main(["fetch", "demo", "--manifest", str(manifest), "--root", str(root)]) == 1
    assert not (root / "demo" / "sub").exists() or not any((root / "demo" / "sub").iterdir())


def test_every_experiment_config_matches_its_script():
    configs = sorted((REPO / "experiments").glob("*.toml"))
    configs = [c for c in configs if c.name != "datasets.toml"]
    assert configs
    for config in configs:
        with open(config, "rb") as f:
            spec = run_experiment.tomllib.load(f)
        script = REPO / spec["experiment"]["script"]
        assert script.is_file(), config.name
        deterministic = spec["experiment"].get("deterministic", False)
        assert deterministic or "seed" in spec["args"], f"{config.name}: an experiment states its seed"
        source = script.read_text()
        for key in spec["args"]:
            assert f'"--{key}"' in source, f"{config.name}: {script.name} takes no --{key}"


def test_runner_records_the_run_and_its_output(tmp_path):
    script = tmp_path / "echo_seed.py"
    script.write_text(
        "import argparse\n"
        "p = argparse.ArgumentParser(); p.add_argument('--seed', type=int); p.add_argument('--n', type=int)\n"
        "a = p.parse_args(); print('seed', a.seed, 'n', a.n)\n"
    )
    config = tmp_path / "demo.toml"
    config.write_text(f'[experiment]\nscript = "{script}"\n[args]\nseed = 3\nn = 5\n')
    out = tmp_path / "results"
    assert run_experiment.main([str(config), "--set", "n=7", "--out", str(out)]) == 0
    (log,) = out.glob("*_demo.txt")
    assert log.read_text() == "seed 3 n 7\n"
    meta = json.loads(log.with_suffix(".meta.json").read_text())
    assert meta["args"] == {"seed": 3, "n": 7} and meta["overrides"] == {"n": 7}
    assert meta["exit_code"] == 0
    assert meta["output_sha256"] == hashlib.sha256(b"seed 3 n 7\n").hexdigest()
    assert meta["script_sha256"] == hashlib.sha256(script.read_bytes()).hexdigest()
    assert re.fullmatch(r"[0-9a-f]{40}", meta["git_commit"])
    with pytest.raises(SystemExit):
        run_experiment.main([str(config), "--set", "nope=1"])


def test_runner_dry_run_prints_the_command(tmp_path):
    result = subprocess.run(
        [sys.executable, str(REPO / "tools" / "run_experiment.py"), str(REPO / "experiments" / "b204_miles.toml"),
         "--dry-run", "--set", "seed=5"],
        capture_output=True, text=True, check=True,
    )
    assert result.stdout.rstrip().endswith("b204_miles.py --reps 8 --seed 5")
