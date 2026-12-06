"""Summarise racesim_runs/tyre-strategy/*.json: mean race time per plan, vs current plan."""
import json, sys, collections, statistics as st
N = {1: "soft", 2: "medium", 3: "hard"}
res = [r for f in sys.argv[1:] for r in json.load(open(f))]
bad = [r for r in res if "error" in r]; res = [r for r in res if "error" not in r]
bad = [r for r in res if "error" in r]
print(f"{len(res)} races, {len(bad)} errors")
def plan(r):
    c = r["cfg"]
    if not c: return "current(M,pit2,auto)"
    if c.get("pit_lap") == 11: return f"nostop {N[c['start_tyre']]}"
    return f"{N[c['start_tyre']][0].upper()}>{N[c['pit_compound']][0].upper()}@{c['pit_lap']}"
for opp in sorted({r.get("opponents", 0) for r in res}):
  for wear in sorted({r["extra"].split("--wear-scale ")[1].split()[0] for r in res}):
    sel = [r for r in res if r.get("opponents", 0) == opp and f"--wear-scale {wear}" in r["extra"] and "error" not in r]
    if not sel: continue
    tracks = sorted({r["track"] for r in sel})
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in sel:
        by[plan(r)][r["track"]].append(r["race_time_s"] if r["finished"] and r["scores"] or plan(r).startswith("nostop") and r["finished"] else None)
    print(f"\n## opponents={opp} wear_scale={wear}\n| plan | " + " | ".join(tracks) + " | mean | vs current |\n|---|" + "---|" * (len(tracks) + 2))
    cur = {t: st.mean([x for x in by["current(M,pit2,auto)"][t] if x]) for t in tracks if any(by["current(M,pit2,auto)"][t])} if "current(M,pit2,auto)" in by else {}
    rows = []
    for p, d in by.items():
        m = {t: (st.mean([x for x in d[t] if x]) if any(d[t]) else None) for t in tracks}
        vals = [v for v in m.values() if v]
        mean = st.mean(vals) if len(vals) == len(tracks) else None
        dl = st.mean([m[t] - cur[t] for t in tracks if m[t] and t in cur]) if cur and vals else None
        rows.append((mean if mean else 1e9, p, m, mean, dl))
    for _, p, m, mean, dl in sorted(rows, key=lambda x: x[0]):
        print(f"| {p} | " + " | ".join(f"{m[t]:.1f}" if m[t] else "DNF" for t in tracks) + f" | {mean:.1f} | " .replace("None", "-") if mean else f"| {p} | " + " | ".join(f"{m[t]:.1f}" if m[t] else "DNF" for t in tracks) + " | - | " , end="")
        print(f"{dl:+.1f} |" if dl is not None else "- |")
