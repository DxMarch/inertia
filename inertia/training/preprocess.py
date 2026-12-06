"""Pool every Godot shard to 120x160 and gather labels into one array on the `inertia-dataset` volume.

    uv run modal run inertia/training/preprocess.py

Reads /data/gp-dataset and writes /data/v1/{frames120x160.npy,labels.npz}.
"""

import modal

app = modal.App("gp-preprocess")
vol = modal.Volume.from_name("inertia-dataset")
image = modal.Image.debian_slim(python_version="3.12").pip_install("numpy")
TEACHERS = ["map_teacher", "recovery_map_teacher", "cv_planner", "race_reference", "demo_vision"]


@app.function(image=image, volumes={"/data": vol}, timeout=3600, cpu=8, memory=32768)
def run():
    import json
    from pathlib import Path

    import numpy as np

    root = Path("/data/gp-dataset")
    manifest = json.loads((root / "manifest.json").read_text())
    frames: list[np.ndarray]
    cols: dict[str, list[np.ndarray]]
    frames, cols = (
        [],
        {
            k: []
            for k in (
                "track",
                "segment",
                "teacher",
                "steer",
                "speed",
                "meas_speed",
                "curvature",
                "is_recovery",
                "episode",
                "tick",
                "prev",
            )
        },
    )
    segments = manifest["segments"]
    tracks = manifest["public_training_tracks"]
    offset = 0
    for row in manifest["shards"]:
        if row["renderer"] != "godot":  # race_overtake is legacy NumPy render at 120x160: never mix
            print("skip", row["path"], row["renderer"])
            continue
        with np.load(root / "shards" / row["path"], allow_pickle=False) as d:
            f = d["frames"]
            n = len(f)
            pooled = f.reshape(n, 120, 2, 160, 2, 3).mean(axis=(2, 4), dtype=np.float32)
            frames.append(np.rint(pooled).astype(np.uint8))
            ep, tk = d["episode_ids"], d["ticks"]
            prev = np.full(n, -1, np.int64)
            ok = np.r_[False, (ep[1:] == ep[:-1]) & (tk[1:] == tk[:-1] + 1) & (ep[1:] >= 0)]
            prev[ok] = offset + np.flatnonzero(ok) - 1
            cols["track"].append(np.full(n, tracks.index(row["map"]), np.int8))
            cols["segment"].append(np.full(n, segments.index(row["segment_type"]), np.int8))
            cols["teacher"].append(np.full(n, TEACHERS.index(str(d["teacher"])), np.int8))
            cols["steer"].append(d["actions"][:, 0].astype(np.float32))
            cols["speed"].append(d["actions"][:, 1].astype(np.float32))
            cols["meas_speed"].append(d["speeds"].astype(np.float32))
            cols["curvature"].append(d["curvature_per_m"].astype(np.float32))
            cols["is_recovery"].append(d["is_recovery"].astype(bool))
            cols["episode"].append(ep.astype(np.int32))
            cols["tick"].append(tk.astype(np.int32))
            cols["prev"].append(prev)
            offset += n
            print(row["path"], n, flush=True)
    out = Path("/data/v1")
    out.mkdir(exist_ok=True)
    np.save(out / "frames120x160.npy", np.concatenate(frames))
    np.savez(
        out / "labels.npz",
        tracks=np.array(tracks),
        segments=np.array(segments),
        teachers=np.array(TEACHERS),
        **{k: np.concatenate(v) for k, v in cols.items()},
    )
    vol.commit()
    print("total", offset)
