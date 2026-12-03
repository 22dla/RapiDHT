# Experiments and data (B-603)

Every numerical experiment of this repository that draws random numbers has a config
here with its arguments and its seed; `tools/run_experiment.py` runs it and keeps the
output together with what is needed to repeat it. The data sets the experiments read are
listed, with sizes and SHA-256, in `datasets.toml`; `tools/fetch_data.py` gets and
checks them.

```bash
# an experiment: output to the console and to results/<date>_<host>_<name>.txt + .meta.json
~/projects/hno-porous/.venv/bin/python tools/run_experiment.py experiments/b107_boundary_shift.toml
python3 tools/run_experiment.py experiments/b204_miles.toml --set seed=2 --set reps=16
python3 tools/run_experiment.py experiments/b204_miles.toml --dry-run      # the command only

# data: under $RAPIDHT_DATA (default ~/data), one folder per data set
python3 tools/fetch_data.py list
python3 tools/fetch_data.py fetch korneev               # prints the recipe of each missing file
python3 tools/fetch_data.py verify korneev
```

| Config | Script | Seed | What it shows | Time (desktop) |
| --- | --- | ---: | --- | ---: |
| `b204_miles.toml` | `tools/b204_miles.py` | 1 | Minkowski functionals of a Boolean model against Miles; digital χ against the exact χ of the nerve (B-204, B-206) | 174 s |
| `b107_boundary_shift.toml` | `tools/b107_boundary_shift.py` | 7 | How filtering before thresholding moves boundaries and induces anisotropy on thick slices (B-107) | 61 s |
| `r3_camels.toml` | `tools/r3_camels.py` | 0 | Local Minkowski fields as CNN channels vs a CNN on CAMELS maps vs global Minkowski curves (R-3); needs the `camels` data set and a GPU | 24 min |

The `.meta.json` beside an output records the command and the effective arguments, the
git commit and whether tracked files had uncommitted changes, the script's SHA-256,
Python and module versions, whether rapidht saw a GPU, the host, the start time, the
duration, the exit code and the output's SHA-256. Two runs of the same config on the same
machine give the same output byte for byte (checked for both on 2026-11-30).

The first recorded runs, `results/2026-11-30_*` (commits 5f73e1a and 8cc0218):

- B-107 reproduces the table in its docstring (2026-11-28) to the last printed digit.
- B-204 has no recorded earlier output to compare with -- the reason for this folder.
  The ranges in `docs/BACKLOG.md` hold for chi with all three adjacencies and for S
  (1.29-1.61 against "1.30-1.55" written), but not for V everywhere: at R = 4,
  phi = 0.05 the run gives V / Miles = 0.891 +- 0.036, three standard errors low, where
  the backlog says "within 1-2 standard errors at every R and phi". Fifty balls in a
  64^3 box; whether more realisations close it is open.

Randomness elsewhere is fixed too: the C++ tests and benchmarks use formulas
(`MakeSignal`) or seeded `std::mt19937`, `tools/r4_factored_emu.py` a seeded generator,
the Python tests seeded `default_rng`. The hno-porous experiments keep their own seeds in
their YAML configs.

| Data set | Access | Files | Used by |
| --- | --- | ---: | --- |
| `korneev` — Hanford columns C6197A, C6203A, uint16 crops | derived from TIFF slices that are not openly published; recipes in the manifest | 6, 6.9 GB | R-5 accuracy on real tomograms |

A file that gets a `url` in the manifest is downloaded by `fetch` (to `.part`, checked,
then renamed, so a wrong download never takes the real name).

The Imperial College 2015 rocks, used only by hno-porous, moved to its own manifest
(`configs/datasets.toml`, `scripts/fetch_data.py` there) on 2026-12-01.
