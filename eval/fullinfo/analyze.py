"""Summarise fullinfo_job.py results: per driver x track tables, gap to the oracle, where the time goes.

    python cloud_job/fullinfo/analyze.py sweep DIR                 # oracle sweep table
    python cloud_job/fullinfo/analyze.py compare --oracle TAG DIR... [--md OUT.md] [--json OUT.json] [--mlflow]
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

TRACKS = ["Spielberg", "Silverstone", "Spa", "Zandvoort"]
CAP_SPEED = 7.6  # m/s: an oracle bin at or above this is "straight" (at the 8 m/s cap or accelerating to it)


def load(dirs):
    runs = defaultdict(lambda: defaultdict(list))  # tag -> track -> [result]
    for d in dirs:
        for f in sorted(Path(d).glob("*.json")):
            r = json.loads(f.read_text())
            tag = f.stem.rsplit("_", 2)[0]
            if "error" in r:
                print("ERROR in", f.name, r["error"][-300:], file=sys.stderr)
                continue
            runs[tag][r["track"]].append(r)
    return runs


def agg(rs):
    fly = [x for r in rs for x in r["flying_laps_s"]]
    return {
        "n": len(rs),
        "finished": all(r["finished"] for r in rs),
        "lap1_s": float(np.mean([r["lap_times_s"][0] for r in rs if r["lap_times_s"]])) if rs else None,
        "flying_mean_s": float(np.mean(fly)) if fly else None,
        "flying_best_s": float(np.min(fly)) if fly else None,
        "total_s": float(np.mean([r["race_time_s"] for r in rs])) if all(r["race_time_s"] for r in rs) else None,
        "strikes": int(sum(r["track_limit_strikes"] for r in rs)),
        "walls": int(sum(r["wall_strikes"] for r in rs)),
        "off_track_s": float(sum(r["off_track_s"] for r in rs)),
        "mean_speed": float(np.mean([r["mean_speed_mps"] for r in rs])),
        "max_speed": float(np.max([r["max_speed_mps"] for r in rs])),
        "lat_p99": float(np.max([r["latency_ms"]["p99"] for r in rs])),
        "compound": "/".join(sorted({r["compounds_used"][0] for r in rs})),
    }


def bin_times(rs):
    """Mean time per 1 m bin over all flying laps of these runs."""
    laps = [np.diff(np.asarray(lap)) for r in rs for lap in r["flying_time_at_m"]]
    n = min(len(x) for x in laps)
    return np.mean([x[:n] for x in laps], axis=0)


def f(x, p=2):
    return "–" if x is None else f"{x:.{p}f}"


def sweep(dirs):
    runs = load(dirs)
    print("| config | " + " | ".join(f"{t} fly (strikes/walls)" for t in TRACKS) + " | sum fly | clean |")
    print("|---|" + "---|" * (len(TRACKS) + 2))
    rows = []
    for tag, by_track in runs.items():
        cells, total, clean = [], 0.0, True
        for t in TRACKS:
            a = agg(by_track.get(t, []))  if by_track.get(t) else None
            if a is None or a["flying_mean_s"] is None:
                cells.append("–"); clean = False; total = float("nan"); continue
            cells.append(f"{a['flying_mean_s']:.2f} ({a['strikes']}/{a['walls']})")
            total += a["flying_mean_s"]
            clean &= a["strikes"] == 0 and a["walls"] == 0 and a["finished"]
        rows.append((total, tag, cells, clean))
    for total, tag, cells, clean in sorted(rows, key=lambda r: (not r[3], r[0])):
        print(f"| {tag} | " + " | ".join(cells) + f" | {total:.2f} | {'yes' if clean else 'no'} |")


def compare(oracle_tag, dirs, md_out, json_out, log_mlflow, prefix="fullinfo-vs-vision"):
    runs = load(dirs)
    oracle = runs[oracle_tag]
    summary = {"oracle": oracle_tag, "drivers": {}}
    lines = []
    tags = [oracle_tag] + sorted(t for t in runs if t != oracle_tag)
    lines.append("| driver | track | lap 1 s | flying mean s | flying best s | gap % (flying mean) | total s | strikes | "
                 "wall hits | off-track s | mean / max m/s | p99 ms | compound |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for tag in tags:
        summary["drivers"][tag] = {}
        for t in TRACKS:
            if not runs[tag].get(t):
                continue
            a = agg(runs[tag][t])
            o = agg(oracle[t]) if oracle.get(t) else None
            gap = None
            if o and a["flying_mean_s"] and o["flying_mean_s"]:
                gap = 100 * (a["flying_mean_s"] / o["flying_mean_s"] - 1)
            a["gap_pct"] = gap
            if tag != oracle_tag and oracle.get(t):
                bo, bv = bin_times(oracle[t]), bin_times(runs[tag][t])
                n = min(len(bo), len(bv))
                bo, bv = bo[:n], bv[:n]
                straight = (1.0 / np.maximum(bo, 1e-6)) >= CAP_SPEED
                loss = bv - bo
                a["loss_straight_s"] = float(loss[straight].sum())
                a["loss_corner_s"] = float(loss[~straight].sum())
                a["straight_frac_m"] = float(straight.mean())
                sectors = np.array_split(loss, 10)
                a["loss_sectors_s"] = [round(float(s.sum()), 2) for s in sectors]
                a["oracle_sector_speed"] = [round(float(len(s) / bo_s.sum()), 2) for s, bo_s in
                                            zip(sectors, np.array_split(bo, 10))]
                a["vision_sector_speed"] = [round(float(len(s) / bv_s.sum()), 2) for s, bv_s in
                                            zip(sectors, np.array_split(bv, 10))]
            summary["drivers"][tag][t] = a
            lines.append(
                f"| {tag} | {t} | {f(a['lap1_s'])} | {f(a['flying_mean_s'])} | {f(a['flying_best_s'])} | "
                f"{'–' if gap is None else f'{gap:+.1f}'} | {f(a['total_s'])} | {a['strikes']} | {a['walls']} | "
                f"{f(a['off_track_s'], 1)} | {a['mean_speed']:.2f} / {a['max_speed']:.2f} | {a['lat_p99']:.1f} | "
                f"{a['compound']} |")
    lines.append("")
    lines.append("Time lost per flying lap vs the oracle (mean over laps 2–3 and seeds), split by where the oracle "
                 f"is at ≥{CAP_SPEED} m/s ('straight') or below ('corner/braking'):")
    lines.append("")
    lines.append("| driver | track | loss total s | on straights s | in corners s | straight share of lap length | "
                 "loss per tenth of the lap s (sector 1..10) |")
    lines.append("|---|---|---|---|---|---|---|")
    for tag in tags[1:]:
        for t in TRACKS:
            a = summary["drivers"][tag].get(t)
            if not a or "loss_corner_s" not in a:
                continue
            lines.append(f"| {tag} | {t} | {a['loss_straight_s'] + a['loss_corner_s']:.2f} | "
                         f"{a['loss_straight_s']:.2f} | {a['loss_corner_s']:.2f} | {100 * a['straight_frac_m']:.0f}% | "
                         + " ".join(f"{x:.1f}" for x in a["loss_sectors_s"]) + " |")
    text = "\n".join(lines)
    print(text)
    if md_out:
        Path(md_out).write_text(text + "\n")
    if json_out:
        Path(json_out).write_text(json.dumps(summary, indent=1))
    if log_mlflow:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
        import mlflow
        import tracking

        for tag, by_track in summary["drivers"].items():
            with tracking.run_for(f"{prefix}/{tag}", kind="racesim-solo", experiment=prefix):
                for t, a in by_track.items():
                    for k in ("lap1_s", "flying_mean_s", "flying_best_s", "total_s", "strikes", "walls",
                              "off_track_s", "mean_speed", "max_speed", "lat_p99", "gap_pct", "loss_straight_s",
                              "loss_corner_s"):
                        if a.get(k) is not None:
                            mlflow.log_metric(f"racesim/{t}/{k}", a[k])
                mlflow.log_dict(by_track, "racesim_summary.json")
                print("mlflow logged", tag)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sweep")
    s.add_argument("dirs", nargs="+")
    c = sub.add_parser("compare")
    c.add_argument("--oracle", required=True)
    c.add_argument("dirs", nargs="+")
    c.add_argument("--md")
    c.add_argument("--json")
    c.add_argument("--mlflow", action="store_true")
    c.add_argument("--prefix", default="fullinfo-vs-vision")
    a = p.parse_args()
    if a.cmd == "sweep":
        sweep(a.dirs)
    else:
        compare(a.oracle, a.dirs, a.md, a.json, a.mlflow, a.prefix)


if __name__ == "__main__":
    main()
