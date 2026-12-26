#!/usr/bin/env python3
"""Build the slim per-item files the Gurbani Reader loads.

    python3 pipeline/build_reader_data.py

Reads the canonical data in this repo (chunks/*.json for the Angs,
data/<bani>/<bani>.json + data/<bani>/chunks/chunks.json for the Banis) and
writes reader/ang/<N>.json and reader/bani/<id>.json. Nothing in them is new:
only the fields the Reader uses, in a compact shape. Re-run after any change
to the Ang chunks or Bani files, and commit the result with it.

Shapes (all times in seconds into that item's audio, as in the source):
  ang:  {"d": duration, "l": [[start, end, text, [[word, start, end], ...]], ...]}
  bani: {"d": duration, "loc": "...", "seg": [[file, start, duration], ...],
         "g": [[groupTitle, [line, ...]], ...]}       line as above
  seg files are relative to data/<folder>/ ; one seg = the whole joined mp3.
"""
import glob, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "reader")

BANIS = [  # id, folder, file  (names stay exactly as in the source data)
    ("japji", "japji-sahib", "japji_sahib"),
    ("jaap", "jaap-sahib", "jaap_sahib"),
    ("tav", "tav-prasad-savaiye", "tav_prasad_savaiye"),
    ("chaupai", "chaupai-sahib", "chaupai_sahib"),
    ("anand", "anand-sahib", "anand_sahib"),
    ("rehraas", "rehraas-sahib", "rehraas_sahib"),
    ("sohila", "kirtan-sohila", "kirtan_sohila"),
    ("sukhmani", "sukhmani-sahib", "sukhmani_sahib"),
    ("asa", "asa-di-vaar", "asa_di_vaar"),
]


def num(x):
    try:
        return round(float(x), 3)
    except (TypeError, ValueError):
        return 0.0


def slim_line(l):
    # a 4th element is the sung form where it differs from the written word
    # (੫ → ਪੰਜਵਾ; a verse marker's refrain or repeated line), for Follow me
    # a 5th element is the time a sung small foot number starts (ਤਿਪਦੇ₁₅, Ang 327; reader t93 §2.1c),
    # with 0 in the 4th place when there is no sung form
    words = [[str(w["word"]), num(w.get("start")), num(w.get("end"))]
             + ([str(w["sung"])] if w.get("sung") else ([0] if w.get("num") is not None else []))
             + ([num(w["num"])] if w.get("num") is not None else [])
             for w in (l.get("words") or []) if w and w.get("word") is not None]
    text = str(l.get("text") or " ".join(w[0] for w in words))
    start = num(l["start"]) if l.get("start") is not None else (words[0][1] if words else 0.0)
    end = num(l["end"]) if l.get("end") is not None else (words[-1][2] if words else start)
    return [start, end, text, words]


def dump(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    s = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    old = open(path, encoding="utf-8").read() if os.path.exists(path) else None
    if old != s:
        open(path, "w", encoding="utf-8").write(s)
        return 1
    return 0


def build_angs():
    seen, changed = set(), 0
    for f in sorted(glob.glob(os.path.join(ROOT, "chunks", "chunk-*.json"))):
        chunk = json.load(open(f, encoding="utf-8"))
        for k, a in chunk["angs"].items():
            lines = [slim_line(l) for l in a.get("lines") or []]
            if not lines:
                sys.exit(f"Ang {k} has no lines in {os.path.basename(f)}")
            dur = num(a.get("duration")) or lines[-1][1]
            changed += dump(os.path.join(OUT, "ang", f"{int(k)}.json"), {"d": dur, "l": lines})
            seen.add(int(k))
    missing = sorted(set(range(1, 1431)) - seen)
    if missing:
        sys.exit(f"Angs missing from chunks: {missing[:20]}")
    return len(seen), changed


def groups_of(j):
    g = []
    def push(title, lines):
        if lines:
            g.append([title or "", [slim_line(l) for l in lines]])
    push("", j.get("head_lines"))
    for s in j.get("sections") or []:
        push(s.get("section") or s.get("title") or "", s.get("lines"))
    for p in j.get("paudis") or []:
        t = p.get("paudi")
        t = "" if t is None else (f"Paudi {t}" if str(t).isdigit() else str(t))
        push(t, p.get("lines"))
    if not g:
        push("", j.get("lines"))
    return g


def build_banis():
    changed = 0
    for bid, folder, file in BANIS:
        base = os.path.join(ROOT, "data", folder)
        j = json.load(open(os.path.join(base, file + ".json"), encoding="utf-8"))
        g = groups_of(j)
        n = sum(len(x[1]) for x in g)
        if n != j.get("total_lines", n):
            sys.exit(f"{bid}: {n} lines built, source says {j['total_lines']}")
        man = os.path.join(base, "chunks", "chunks.json")
        if os.path.exists(man):
            m = json.load(open(man, encoding="utf-8"))
            seg = [["chunks/" + c["file"], num(c["global_start"]), num(c["duration"])] for c in m["chunks"]]
        else:
            seg = [[file + ".mp3", 0.0, num(j.get("duration"))]]
        changed += dump(os.path.join(OUT, "bani", bid + ".json"),
                        {"d": num(j.get("duration")), "loc": j.get("location") or "", "seg": seg, "g": g})
    return len(BANIS), changed


if __name__ == "__main__":
    a, ac = build_angs()
    b, bc = build_banis()
    print(f"angs {a} ({ac} changed), banis {b} ({bc} changed) -> reader/")
