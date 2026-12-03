"""B-106 lane width on the desktop: 32 lanes against 64 / sizeof(T) (16 in float, 8 in double).

Median real time over rounds per row and width, the ratio to 32 lanes, and the
spread of each width over rounds ((max - min) / median). Run from anywhere:

    python3 analyze.py

It reads the t6_<width>_r<round>.json files next to it.
"""

import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

here = Path(__file__).resolve().parent
times = defaultdict(list)  # (name, width) -> real times, ms
for path in sorted(here.glob("t6_*_r*.json")):
    width = re.match(r"t6_(\w+?)_r\d+\.json", path.name).group(1)
    for b in json.loads(path.read_text())["benchmarks"]:
        scale = {"ns": 1e-6, "us": 1e-3, "ms": 1.0, "s": 1e3}[b["time_unit"]]
        times[(b["name"], width)].append(b["real_time"] * scale)


def spread(values):
    return (max(values) - min(values)) / statistics.median(values)


print(f"{'row':34} {'32, ms':>9} {'64/sizeof(T)':>13} {'ratio':>6} {'spread 32':>10} {'spread T':>9} rounds")
for name in sorted({n for n, _ in times}, key=lambda n: (n.split("/")[0], n.split("/")[1], n)):
    a, b = times[(name, "w32")], times[(name, "wT")]
    ma, mb = statistics.median(a), statistics.median(b)
    print(f"{name:34} {ma:9.3f} {mb:13.3f} {mb / ma:6.2f} {spread(a):10.1%} {spread(b):9.1%} {len(a)}/{len(b)}")
