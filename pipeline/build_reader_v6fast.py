#!/usr/bin/env python3
"""Build the v6 fast reader files: reader-v6fast/ang/<N>.json and reader-v6fast/bani/<id>.json.

    python3 pipeline/build_reader_v6fast.py

Same slim shapes as pipeline/build_reader_data.py (the Reader's V4 files in
reader/), with the word timings taken from the v6 fast dataset:
  data/backup/v6fast/ang<N>.v6fast.json          (Angs)
  data/backup/v6fast/banis/<file>.v6fast.json    (Banis, the Checker's sectioned layout)
Audio segments, locations and durations come from reader/ unchanged. An item
the v6 fast run has no file for keeps its V4 timings from reader/; those are
listed in reader-v6fast/index.json ("v4": [...]), so nothing is silently mixed.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_reader_data import ROOT, BANIS, slim_line, groups_of, dump, num

V6 = os.path.join(ROOT, "data", "backup", "v6fast")
OLD = os.path.join(ROOT, "reader")
OUT = os.path.join(ROOT, "reader-v6fast")


def main():
    kept_v4, n = [], 0
    for a in range(1, 1431):
        old = json.load(open(os.path.join(OLD, "ang", f"{a}.json"), encoding="utf-8"))
        f = os.path.join(V6, f"ang{a}.v6fast.json")
        if os.path.exists(f):
            j = json.load(open(f, encoding="utf-8"))
            lines = [slim_line(l) for l in j["lines"]]
            if len(lines) != len(old["l"]):
                sys.exit(f"Ang {a}: {len(lines)} lines in v6 fast, {len(old['l'])} in reader/")
            obj = {"d": old["d"], "l": lines}
        else:
            obj, _ = old, kept_v4.append(f"a:{a}")
        n += dump(os.path.join(OUT, "ang", f"{a}.json"), obj)
    for bid, folder, file in BANIS:
        old = json.load(open(os.path.join(OLD, "bani", bid + ".json"), encoding="utf-8"))
        f = os.path.join(V6, "banis", file + ".v6fast.json")
        if os.path.exists(f):
            g = groups_of(json.load(open(f, encoding="utf-8")))
            if [len(x[1]) for x in g] != [len(x[1]) for x in old["g"]]:
                sys.exit(f"{bid}: v6 fast groups differ from reader/")
            obj = dict(old, g=g)
        else:
            obj, _ = old, kept_v4.append(f"b:{bid}")
        n += dump(os.path.join(OUT, "bani", bid + ".json"), obj)
    dump(os.path.join(OUT, "index.json"), {"dataset": "v6fast", "v4": kept_v4})
    print(f"reader-v6fast: {n} files changed; kept V4 timings for {kept_v4 or 'nothing'}")


if __name__ == "__main__":
    main()
