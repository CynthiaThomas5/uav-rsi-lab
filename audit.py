"""Offline audit of the published logs using only the Python standard library."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def audit(root):
    def read(name):
        with (root / (name + ".csv")).open(encoding="utf-8") as f:
            return list(csv.DictReader(f))

    splits = json.loads((root / "split.json").read_text())["splits"]
    names = [s for counts in splits.values() for s in counts]
    assert len(names) == len(set(names)) == 82
    log = read("iterations")
    history = {}
    frozen = set()
    for r in log:
        k = (r["seed"], r["arm"])
        assert r["parent"] == history.get(k, r["parent"])
        assert sum(int(r[a]) for a in ["last", "half", "keep", "stop"]) == int(r["decisions"])
        win = int(r["after"]) > int(r["before"])
        assert int(win) == int(r["accepted"])
        assert r["selected"] == r["proposal" if win else "parent"]
        assert r["retained"] == r["after" if win else "before"]
        if r["arm"] == "full":
            assert r["actor"] == r["teacher"] == r["parent"]
        if r["arm"] == "fixed":
            frozen.add((r["states"], r["returns"]))
        history[k] = r["selected"]
    assert len(frozen) == 1 and len(history) == 30 and len(log) == 180
    full = [r for r in log if r["arm"] == "full"]
    print("Training episodes:", sum(splits["train"].values()))
    print("Full loop:", len(full), "proposals,", sum(int(r["accepted"]) for r in full), "accepted")
    for r in full:
        if r["seed"] == "29":
            print(
                "seed 29, step",
                r["step"],
                r["before"],
                "->",
                r["after"],
                "kept",
                r["retained"],
                "parent",
                r["parent"][:6],
                "feedback",
                r["returns"][:6],
            )
    totals = defaultdict(lambda: [0, 0, 0, 0])
    for r in read("group_scores"):
        split = "test" if r["condition"] != "transfer" else "transfer"
        assert r["group"] in splits[split]
        k = (r["condition"], r["method"])
        for i, f in enumerate(("hits", "trials", "perfect", "episodes")):
            totals[k][i] += int(r[f])
    for r in read("summary"):
        h, n, f, m = totals[r["condition"], r["method"]]
        assert abs(100 * h / n - float(r["accuracy"])) < 0.000051
        assert abs(100 * f / m - float(r["all_six"])) < 0.000051
        if r["condition"] == "main":
            print(f"{r['method']:18s}  hits {h:5d}/{n}   {100 * h / n:.2f}%")
    print("Log and aggregate consistency checks passed. This does not retrain the model.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, nargs="?", default=Path("reference"))
    audit(parser.parse_args().root)
