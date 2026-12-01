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
python3 tools/fetch_data.py fetch imperial2015          # explains where to get it
python3 tools/fetch_data.py verify korneev
python3 tools/fetch_data.py verify imperial2015 --path ~/projects/hno-porous/data/rocks
```

| Config | Script | Seed | What it shows | Time (desktop) |
| --- | --- | ---: | --- | ---: |
| `b204_miles.toml` | `tools/b204_miles.py` | 1 | Minkowski functionals of a Boolean model against Miles; digital χ against the exact χ of the nerve (B-204, B-206) | 174 s |
| `b107_boundary_shift.toml` | `tools/b107_boundary_shift.py` | 7 | How filtering before thresholding moves boundaries and induces anisotropy on thick slices (B-107) | 61 s |
| `b301_table6.toml` | `tools/b301_table6.py` | — (deterministic) | Table 6 of the dissertation recomputed from its sheet and saved segmentations (B-301); needs the dissertation's archive | 11 s |
| `b302_segmentation.toml` | `tools/b302_segmentation.py` | 3 | The synthetic samples segmented again from standardised Minkowski fields, K by BIC (B-302); needs the archive | 25 min |
| `b401_anisotropy.toml` | `tools/b401_anisotropy.py` | 11 | Whether k33/k11 ≈ 3 of the dissertation is the rock's: its LBM ported, converged LBM, isotropic resampling (B-401); needs the archive and a GPU | 31 min |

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
| `imperial2015` — Bentheimer, Doddington, Estaillades, Ketton, 1000³ segmented | manual: the Imperial College site refuses scripts; download in a browser | 8, 79 MB | hno-porous, real rocks for R-1 |
| `korneev` — Hanford columns C6197A, C6203A, uint16 crops | derived from TIFF slices that are not openly published; recipes in the manifest | 6, 6.9 GB | R-5 accuracy on real tomograms |

A file that gets a `url` in the manifest is downloaded by `fetch` (to `.part`, checked,
then renamed, so a wrong download never takes the real name).
