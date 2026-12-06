"""Build the job list for the tyre-strategy sweep: python cloud_job/tyre_jobs.py PHASE > jobs.json"""
import json, sys
T = ["Spielberg", "Silverstone", "Spa", "Zandvoort"]
phase = sys.argv[1]
jobs = []
def add(track, opp, seed, wear, cfg):
    jobs.append([track, 10, opp, seed, f"--wear-scale {wear}" + (" --keep-retired" if opp else ""), json.dumps(cfg) if cfg else ""])
if phase == "solo":
    for t in T:
        for wear, seeds in ((1.0, (0, 1)), (1.5, (0,))):
            for s in (1, 2, 3):
                for c in (1, 2, 3):
                    if c == s:
                        continue
                    for lap in (2, 4, 6, 8):
                        for seed in seeds:
                            add(t, 0, seed, wear, dict(start_tyre=s, pit_compound=c, pit_lap=lap))
            for seed in seeds:
                add(t, 0, seed, wear, {})  # current behaviour
        for s in (1, 2, 3):  # no-stop references (never pits: pit_lap beyond the window) -> pit-lane cost
            add(t, 0, 0, 1.0, dict(start_tyre=s, pit_lap=11))
json.dump(jobs, sys.stdout)
