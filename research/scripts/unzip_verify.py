import hashlib, json, zipfile
from pathlib import Path
import modal

app = modal.App("gp-unzip")
vol = modal.Volume.from_name("gp-data")
image = modal.Image.debian_slim(python_version="3.12").pip_install("numpy")

@app.function(image=image, volumes={"/data": vol}, timeout=3600, cpu=4, memory=8192)
def run():
    import numpy as np
    out = Path("/data/gp-dataset")
    with zipfile.ZipFile("/data/grand-prix-driving-dataset-expanded.zip") as z:
        z.extractall(out)
    manifest = json.loads((out / "manifest.json").read_text())
    print("manifest keys", list(manifest), "split", {k: len(v.get("shards", [])) for k, v in manifest.get("split", {}).items() if isinstance(v, dict)})
    bad = []
    for row in manifest["shards"]:
        p = out / "shards" / row["path"]
        with p.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != row["sha256"]:
                bad.append(row["path"])
        with np.load(p, allow_pickle=False) as d:
            print(row["path"], d["frames"].shape, str(d["renderer"]) if "renderer" in d else None)
    vol.commit()
    print("shards", len(manifest["shards"]), "mismatches", bad)
