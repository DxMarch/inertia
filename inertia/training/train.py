"""Train the inertia camera CNN on Modal and export a NumPy checkpoint.

    uv run modal run inertia/training/train.py --name v1-all --all-tracks [--epochs 25] [--speed-input]
    uv run modal run inertia/training/train.py --name d1-all --all-tracks --dagger iter0,iter1

Reads /data/v1/{frames120x160.npy,labels.npz} (from preprocess.py) on the
`inertia-dataset` volume and writes /data/v1/runs/<name>/{inertia.weights.npz,
reference.npz, report.json, model.pt}. Zandvoort is held out unless --all-tracks.

`--dagger a,b` adds DAgger rollouts from /data/dagger/{a,b}/*.npz (written by
`inertia.training.dagger.collect`; simulator camera, expert labels) as an extra
`dagger_oracle` teacher with `--dagger-share` of each epoch's draws. Every 10th
file is held out for validation. The driver then uses the `dagger_oracle` speed
head unless `--use-teacher` says otherwise.
"""

import modal

app = modal.App("gp-train")
vol = modal.Volume.from_name("inertia-dataset")
image = modal.Image.debian_slim(python_version="3.12").pip_install("numpy", "torch==2.6.0")

TEACHERS = ["map_teacher", "recovery_map_teacher", "cv_planner", "race_reference", "demo_vision"]
CONVS = [(24, 5, 2), (32, 3, 2), (48, 3, 2), (64, 3, 1)]  # (out, kernel, stride)
CROP = (46, 118)  # pooled rows (orig 92..236); ±2 px vertical jitter in training
CROP_JITTER = 2
H, W = CROP[1] - CROP[0], 160
MEAN, STD = [0.45, 0.45, 0.45], [0.25, 0.25, 0.25]
STEER_SCALE, SPEED_SCALE = 0.4, 8.0


@app.function(image=image, gpu="A10G", volumes={"/data": vol}, timeout=3 * 3600, memory=32768, cpu=8)
def train(
    name: str,
    epochs: int = 25,
    speed_input: bool = False,
    exclude_segments: str = "demo_vision_lap",
    batch: int = 256,
    lr: float = 2e-3,
    seed: int = 0,
    use_teacher: str = "map_teacher",
    speed_dropout: float = 0.5,
    all_tracks: bool = False,
    dagger: str = "",
    dagger_share: float = 0.5,
):
    import json
    import math
    import time
    from pathlib import Path
    from typing import Any, cast

    import numpy as np
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = "cuda"
    root = Path("/data/v1")
    with np.load(root / "labels.npz") as labels:
        L = {k: np.asarray(labels[k]) for k in labels.files}
    tracks, segments = list(L["tracks"]), list(L["segments"])
    assert list(L["teachers"]) == TEACHERS
    teachers = TEACHERS + (["dagger_oracle"] if dagger else [])
    frames_np = np.load(root / "frames120x160.npy")  # N,120,160,3 uint8
    keys = ("track", "segment", "teacher", "steer", "speed", "meas_speed", "curvature", "is_recovery")
    dag_val = np.zeros(len(L["steer"]), bool)
    if dagger:
        segments.append("dagger")
        extra: dict[str, list[np.ndarray]] = {k: [] for k in keys}
        extra_frames, extra_val = [], []
        for d in dagger.split(","):  # an empty folder would leave the exported dagger_oracle head untrained
            assert any(Path("/data/dagger", d).glob("*.npz")), f"no DAgger rollouts in /data/dagger/{d}"
        files = [f for d in dagger.split(",") for f in sorted(Path("/data/dagger", d).glob("*.npz"))]
        for i, f in enumerate(files):
            with np.load(f, allow_pickle=False) as z:
                n = len(z["steer"])
                extra_frames.append(z["frames"])
                extra["track"].append(np.full(n, tracks.index(str(z["track"])), L["track"].dtype))
                extra["segment"].append(np.full(n, len(segments) - 1, L["segment"].dtype))
                extra["teacher"].append(np.full(n, len(teachers) - 1, L["teacher"].dtype))
                for k in ("steer", "speed", "meas_speed", "curvature"):
                    extra[k].append(z[k].astype(L[k].dtype))
                extra["is_recovery"].append(np.zeros(n, L["is_recovery"].dtype))
                extra_val.append(np.full(n, i % 10 == 9))
        frames_np = np.concatenate([frames_np, *extra_frames])
        for k in keys:
            L[k] = np.concatenate([L[k], *extra[k]])
        dag_val = np.concatenate([dag_val, *extra_val])
        print("dagger files", len(files), "frames", sum(map(len, extra_frames)))
    frames = torch.from_numpy(frames_np).to(dev)
    del frames_np
    lab = {k: torch.from_numpy(L[k]).to(dev) for k in keys}
    excluded = [segments.index(s) for s in exclude_segments.split(",") if s]
    test_track = tracks.index("Zandvoort")
    seg_np, track_np, teacher_np = L["segment"], L["track"], L["teacher"]
    # Silverstone_vision_lap has ~1.85k rows of a stalled car (speed 0, target 0): never teach stopping.
    stalled = (L["meas_speed"] < 0.1) & (L["speed"] < 0.1)
    usable = ~np.isin(seg_np, excluded) & ~stalled
    print("dropped stalled rows", int(stalled.sum()))
    is_dagger = seg_np == segments.index("dagger") if dagger else np.zeros(len(seg_np), bool)
    train_idx = np.flatnonzero(usable & ((track_np != test_track) | all_tracks) & ~dag_val)
    test_idx = np.flatnonzero((track_np == test_track) & ~is_dagger)  # Godot Zandvoort only
    dag_val_idx = np.flatnonzero(dag_val)
    # Teacher-balanced sampling: map_teacher + recovery_map_teacher get half of each epoch's draws.
    tw = np.zeros(len(teachers))
    for t in range(len(teachers)):
        tw[t] = (teacher_np[train_idx] == t).sum()
    share = np.array([0.30, 0.20, 0.20, 0.30, 0.0])
    if dagger:
        share = np.r_[share * (1 - dagger_share), dagger_share]
    row_w = share[teacher_np[train_idx]] / np.maximum(tw[teacher_np[train_idx]], 1)
    row_w /= row_w.sum()
    per_teacher = dict(zip(teachers, tw.astype(int), strict=True))
    print("train", len(train_idx), "test", len(test_idx), "per-teacher", per_teacher, "dagger val", len(dag_val_idx))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            layers, c = [], 3
            for out, k, s in CONVS:
                layers += [nn.Conv2d(c, out, k, s, bias=False), nn.BatchNorm2d(out), nn.ReLU(inplace=True)]
                c = out
            self.features = nn.Sequential(*layers)
            with torch.no_grad():
                self.flat_chw = list(self.features(torch.zeros(1, 3, H, W)).shape[1:])
            flat = math.prod(self.flat_chw)
            self.drop = nn.Dropout(0.3)
            self.fc0 = nn.Linear(flat + int(speed_input), 128)
            # [shared steer, per-teacher speed x5, curvature]
            self.fc1 = nn.Linear(128, 1 + len(teachers) + 1)

        def forward(self, x, speed=None):
            x = self.drop(self.features(x).flatten(1))
            if speed_input:
                x = torch.cat((x, speed[:, None]), 1)
            return self.fc1(F.relu(self.fc0(x)))

    net = Net().to(dev)
    # PyTorch 2.6's Module.to stubs omit the memory_format overload.
    cast(Any, net).to(memory_format=torch.channels_last)
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1)

    def batch_images(idx, augment):
        n = len(idx)
        if augment:
            top = CROP[0] + torch.randint(-CROP_JITTER, CROP_JITTER + 1, (n,), device=dev)
        else:
            top = torch.full((n,), CROP[0], device=dev)
        rows = top[:, None] + torch.arange(H, device=dev)[None]
        x = frames[idx][torch.arange(n, device=dev)[:, None], rows]  # n,H,160,3
        x = x.permute(0, 3, 1, 2).float() / 255
        flip = torch.zeros(n, dtype=torch.bool, device=dev)
        if augment:
            flip = torch.rand(n, device=dev) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(3), x)

            def u(lo, hi, *shape):
                return lo + (hi - lo) * torch.rand(n, *shape, device=dev)

            gray = x.mean(1, keepdim=True)
            x = gray + (x - gray) * u(0.3, 1.6, 1, 1, 1)  # saturation
            x = x * u(0.75, 1.25, 3, 1, 1)  # per-channel gain (tint)
            m = x.mean((1, 2, 3), keepdim=True)
            x = m + (x - m) * u(0.6, 1.4, 1, 1, 1)  # contrast
            x = x * u(0.6, 1.4, 1, 1, 1)  # brightness
            g = torch.rand(n, device=dev) < 0.1
            x = torch.where(g[:, None, None, None], x.mean(1, keepdim=True).expand_as(x), x)
            # Random glare blob.
            blob = torch.rand(n, device=dev) < 0.3
            cy, cx = u(0, H * 0.6), u(0, W)
            yy = torch.arange(H, device=dev).view(1, H, 1)
            xx = torch.arange(W, device=dev).view(1, 1, W)
            r = u(8, 30)
            glare = torch.exp(
                -((yy - cy[:, None, None]) ** 2 + (xx - cx[:, None, None]) ** 2) / (2 * r[:, None, None] ** 2)
            )
            x = x + (blob[:, None, None] * u(0.2, 0.6)[:, None, None] * glare)[:, None]
            # Blur some images (3x3 box), add noise.
            b = torch.rand(n, device=dev) < 0.2
            x = torch.where(b[:, None, None, None], F.avg_pool2d(x, 3, 1, 1, count_include_pad=False), x)
            x = x + torch.randn_like(x) * u(0, 0.04, 1, 1, 1)
            x = x.clamp(0, 1)
        return ((x - mean) / std).contiguous(memory_format=torch.channels_last), flip

    def outputs(idx, augment):
        x, flip = batch_images(idx, augment)
        sp = lab["meas_speed"][idx] / SPEED_SCALE
        if augment and speed_input:
            sp = torch.where(torch.rand(len(idx), device=dev) < speed_dropout, torch.zeros_like(sp), sp)
        out = net(x, sp)
        steer = lab["steer"][idx].clamp(-0.39, 0.39) / STEER_SCALE
        steer = torch.where(flip, -steer, steer)
        return out, steer, lab["speed"][idx] / SPEED_SCALE, torch.log1p(lab["curvature"][idx])

    def loss_fn(out, steer, speed, curv, teacher):
        t = teacher.long()
        s_pred = torch.tanh(out[:, 0])
        v_pred = torch.sigmoid(out[torch.arange(len(t)), 1 + t])
        ls = F.smooth_l1_loss(s_pred, steer, beta=0.05)
        lv = F.smooth_l1_loss(v_pred, speed, beta=0.05)
        lc = F.mse_loss(out[:, -1], curv)
        return ls + 0.5 * lv + 0.2 * lc, (ls.item(), lv.item(), lc.item())

    steps_per_epoch = len(train_idx) // batch
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * steps_per_epoch, pct_start=0.1)
    use_t = teachers.index(use_teacher)

    @torch.no_grad()
    def evaluate(idx_np):
        net.eval()
        rows = []
        for s in range(0, len(idx_np), 1024):
            idx = torch.from_numpy(idx_np[s : s + 1024]).to(dev)
            x, _ = batch_images(idx, False)
            out = net(x, lab["meas_speed"][idx] / SPEED_SCALE)
            own = lab["teacher"][idx].long()
            ar = torch.arange(len(idx), device=dev)
            rows.append(
                torch.stack(
                    [
                        STEER_SCALE * torch.tanh(out[:, 0]),
                        SPEED_SCALE * torch.sigmoid(out[:, 1 + use_t]),
                        STEER_SCALE * torch.tanh(out[:, 0]),
                        SPEED_SCALE * torch.sigmoid(out[ar, 1 + own]),
                    ],
                    1,
                )
                .float()
                .cpu()
            )
        net.train()
        p = torch.cat(rows).numpy()
        res = {}
        for sname in segments + ["ALL"]:
            m = np.ones(len(idx_np), bool) if sname == "ALL" else seg_np[idx_np] == segments.index(sname)
            if m.sum() < 20:
                continue
            ts, tv = L["steer"][idx_np][m], L["speed"][idx_np][m]
            big = np.abs(ts) > 0.05
            res[sname] = dict(
                n=int(m.sum()),
                steer_mae_use=float(np.abs(p[m, 0] - ts).mean()),
                steer_corr_use=float(np.corrcoef(p[m, 0], ts)[0, 1]),
                steer_mae_own=float(np.abs(p[m, 2] - ts).mean()),
                steer_corr_own=float(np.corrcoef(p[m, 2], ts)[0, 1]),
                sign_own=float((np.sign(p[m, 2]) == np.sign(ts))[big].mean()) if big.any() else None,
                speed_mae_own=float(np.abs(p[m, 3] - tv).mean()),
                speed_mae_use=float(np.abs(p[m, 1] - tv).mean()),
                speed_use_p10_50_90=np.percentile(p[m, 1], [10, 50, 90]).round(2).tolist(),
            )
        return res

    # Small in-distribution validation slice (train tracks) to see over/under-fitting.
    val_in = rng.choice(train_idx, 3000, replace=False)
    history = []
    t0 = time.time()
    for epoch in range(epochs):
        draws = rng.choice(train_idx, steps_per_epoch * batch, p=row_w)
        tot = np.zeros(3)
        for s in range(steps_per_epoch):
            idx = torch.from_numpy(draws[s * batch : (s + 1) * batch]).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out, steer, speed, curv = outputs(idx, True)
            loss, parts = loss_fn(out.float(), steer, speed, curv, lab["teacher"][idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += parts
        ev = evaluate(test_idx)
        evin = evaluate(val_in)
        evd = evaluate(dag_val_idx)["ALL"] if len(dag_val_idx) else None
        key = ev["map_reference"]["steer_mae_own"]
        history.append(
            dict(
                epoch=epoch + 1,
                loss=(tot / steps_per_epoch).round(4).tolist(),
                test=ev,
                train_val=evin["ALL"],
                dagger_val=evd,
            )
        )
        print(
            f"ep {epoch + 1:2d} {time.time() - t0:5.0f}s loss {np.round(tot / steps_per_epoch, 4)} "
            f"in-dist mae {evin['ALL']['steer_mae_own']:.4f} | Zandvoort map_ref mae {key:.4f} "
            f"corr {ev['map_reference']['steer_corr_own']:.3f} rec mae {ev['recovery']['steer_mae_own']:.4f} "
            f"ALL mae {ev['ALL']['steer_mae_own']:.4f} spd mae {ev['map_reference']['speed_mae_own']:.3f}",
            flush=True,
        )
        if evd:
            print(
                f"   dagger-val steer mae {evd['steer_mae_own']:.4f} corr {evd['steer_corr_own']:.3f} "
                f"speed mae {evd['speed_mae_own']:.3f}",
                flush=True,
            )
    # v1: keep the final epoch (no selection on the test track).
    out_dir = root / "runs" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    net.eval().cpu()
    torch.save(net.state_dict(), out_dir / "model.pt")
    export: dict[str, Any] = {}
    convs = [m for m in net.features if isinstance(m, nn.Conv2d)]
    bns = [m for m in net.features if isinstance(m, nn.BatchNorm2d)]
    for i, (c, bn) in enumerate(zip(convs, bns, strict=True)):
        variance, running_mean = bn.running_var, bn.running_mean
        assert variance is not None and running_mean is not None
        scale = bn.weight / torch.sqrt(variance + bn.eps)
        export[f"conv{i}.weight"] = (c.weight * scale[:, None, None, None]).detach().numpy().astype(np.float32)
        export[f"conv{i}.bias"] = (bn.bias - running_mean * scale).detach().numpy().astype(np.float32)
    export["fc0.weight"] = net.fc0.weight.detach().numpy().astype(np.float32)
    export["fc0.bias"] = net.fc0.bias.detach().numpy().astype(np.float32)
    export["fc1.weight"] = net.fc1.weight.detach().numpy().astype(np.float32)
    export["fc1.bias"] = net.fc1.bias.detach().numpy().astype(np.float32)
    meta = dict(
        format="inertia-cnn-v1",
        crop=[CROP[0], CROP[1], 0, 160],
        pool=2,
        mean=MEAN,
        std=STD,
        strides=[s for _, _, s in CONVS],
        flat_chw=net.flat_chw,
        steer_index=0,
        speed_index=1 + use_t,
        steer_scale=STEER_SCALE,
        speed_scale=SPEED_SCALE,
        speed_input=speed_input,
        teachers=teachers,
        run=name,
        epochs=epochs,
        seed=seed,
        all_tracks=all_tracks,
    )
    np.savez(out_dir / "inertia.weights.npz", meta=np.array(json.dumps(meta)), **export)
    # Reference outputs for the NumPy port check: 8 test frames, raw 120x160 pooled → we store indices.
    with torch.no_grad():
        ref_idx = test_idx[:: max(1, len(test_idx) // 8)][:8]
        raw_frames = frames[torch.from_numpy(ref_idx).to(dev)]
        x = raw_frames[:, CROP[0] : CROP[1]].permute(0, 3, 1, 2).float().cpu() / 255
        ref = net((x - mean.cpu()) / std.cpu(), torch.from_numpy(L["meas_speed"][ref_idx] / SPEED_SCALE)).numpy()
    np.savez(
        out_dir / "reference.npz",
        idx=ref_idx,
        out=ref,
        frames120=raw_frames.cpu().numpy(),
        speeds=L["meas_speed"][ref_idx],
    )
    (out_dir / "report.json").write_text(json.dumps(dict(meta=meta, history=history), indent=1))
    vol.commit()
    print("saved", out_dir)


@app.local_entrypoint()
def main(
    name: str,
    epochs: int = 25,
    speed_input: bool = False,
    exclude_segments: str = "demo_vision_lap",
    lr: float = 2e-3,
    seed: int = 0,
    all_tracks: bool = False,
    dagger: str = "",
    dagger_share: float = 0.5,
    use_teacher: str = "",
):
    train.remote(
        name,
        epochs,
        speed_input,
        exclude_segments,
        lr=lr,
        seed=seed,
        all_tracks=all_tracks,
        dagger=dagger,
        dagger_share=dagger_share,
        use_teacher=use_teacher or ("dagger_oracle" if dagger else "map_teacher"),
    )
