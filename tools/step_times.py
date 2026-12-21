#!/usr/bin/env python3
"""Print real per-step training times from an ai-toolkit run, for comparing runs.

tqdm's "s/it" is a smoothed instant rate and can be well off the true average. ai-toolkit
records a timestamp per step in <output dir>/loss_log.db; this reads it.

Usage: step_times.py OUTPUT_DIR_OR_loss_log.db [...] [--gap SECONDS]
Gaps longer than --gap (default 60 s: sample rounds, pauses, restarts) are left out of the
step statistics and reported separately. Needs only the Python standard library.
"""
import argparse
import sqlite3
import statistics
from pathlib import Path


def pct(xs, p):
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))]


def report(path, gap):
    db = Path(path)
    if db.is_dir():
        db = db / "loss_log.db"
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute("SELECT step, wall_time FROM steps ORDER BY step").fetchall()
    con.close()
    deltas, skipped = [], []
    for (s0, t0), (s1, t1) in zip(rows, rows[1:]):
        if s1 != s0 + 1:
            continue
        (skipped if t1 - t0 > gap else deltas).append(t1 - t0)
    print(f"== {db}")
    if not deltas:
        print("   not enough consecutive steps")
        return
    d = sorted(deltas)
    print(f"   steps {rows[0][0]}-{rows[-1][0]}, {len(d)} intervals")
    print(f"   mean {statistics.mean(d):.2f} s/step, median {statistics.median(d):.2f}, "
          f"p10 {pct(d, 10):.2f}, p90 {pct(d, 90):.2f}")
    print(f"   time in steps {sum(d) / 3600:.2f} h; "
          f"{len(skipped)} gaps > {gap:g} s totalling {sum(skipped) / 3600:.2f} h (samples/pauses)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--gap", type=float, default=60.0)
    a = ap.parse_args()
    for p in a.paths:
        report(p, a.gap)


if __name__ == "__main__":
    main()
