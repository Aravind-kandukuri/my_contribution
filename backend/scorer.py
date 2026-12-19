from pathlib import Path
import json
import cv2
import numpy as np
import pandas as pd

UNIVERSES = ["E-616", "C-137", "W-99", "S-01"]


def compute_cv_shear(frames_dir: Path, surge_boost: float = 0.0) -> float:
    images = sorted(
        [p for p in frames_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    )
    if not images:
        base = 0.22
        return float(np.clip(base + surge_boost, 0.0, 1.0))

    scores = []
    prev_gray = None
    for img_path in images[:6]:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (256, 256))

        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edge_energy = float(np.mean(np.sqrt(gx**2 + gy**2))) / 128.0

        diff_energy = 0.0
        if prev_gray is not None:
            diff_energy = float(
                np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32)))
            ) / 128.0
        prev_gray = gray

        scores.append(0.6 * edge_energy + 0.4 * diff_energy)

    raw = float(np.mean(scores)) if scores else 0.2
    return float(np.clip(raw + surge_boost, 0.0, 1.0))


def generate_telemetry(
    seed: int = 42, surge_universe: str | None = None, surge_level: float = 0.0
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    steps = 60
    t = np.linspace(0, 6 * np.pi, steps)
    rows = []

    for idx, u in enumerate(UNIVERSES):
        energy = 100 + 8 * np.sin(t + idx) + rng.normal(0, 1.5, steps)
        flux = 50 + 5 * np.cos(t * 0.7 + idx * 1.3) + rng.normal(0, 1.0, steps)
        drift = 10 + 2.5 * np.sin(t * 0.4 + idx) + rng.normal(0, 0.6, steps)

        if surge_universe == u and surge_level > 0:
            ramp = np.linspace(0, 35 * surge_level, 15)
            energy[-15:] += ramp
            flux[-15:] += ramp * 0.6
            drift[-15:] += ramp * 0.8

        for s in range(steps):
            rows.append(
                {
                    "step": s,
                    "universe": u,
                    "energy": energy[s],
                    "flux": flux[s],
                    "drift": drift[s],
                }
            )

    return pd.DataFrame(rows)


def evaluate_state(
    frames_dir: Path,
    surge_universe: str | None = "C-137",
    surge_level: float = 0.0,
    damping: float = 0.0,
) -> dict:
    damping = float(np.clip(damping, 0.0, 0.85))
    effective_surge = max(0.0, surge_level * (1.0 - damping))

    shear_index = compute_cv_shear(frames_dir, surge_boost=effective_surge * 0.45)
    df = generate_telemetry(surge_universe=surge_universe, surge_level=effective_surge)

    latest = df[df["step"] == df["step"].max()].set_index("universe")[
        ["energy", "flux", "drift"]
    ]
    means = df.groupby("universe")[["energy", "flux", "drift"]].mean()
    stds = df.groupby("universe")[["energy", "flux", "drift"]].std().replace(0, 1.0)
    z_scores = ((latest - means) / stds).abs().mean(axis=1)

    norm_latest = (latest - means) / stds
    pairs = []
    max_risk = 0.0
    hottest_pair = ("E-616", "C-137")
    min_eta = 99.0

    for i, u1 in enumerate(UNIVERSES):
        for j in range(i + 1, len(UNIVERSES)):
            u2 = UNIVERSES[j]
            dist = float(
                np.linalg.norm(norm_latest.loc[u1].values - norm_latest.loc[u2].values)
            )
            z_pair = float(0.5 * (z_scores.loc[u1] + z_scores.loc[u2]))
            risk = float(
                np.clip(
                    (0.45 * z_pair + 0.35 * shear_index * 4.0 + 0.20 * max(0.0, 4.0 - dist))
                    / 3.5,
                    0.0,
                    1.0,
                )
            )
            eta = round(max(1.5, 45.0 * (1.0 - 0.85 * risk)), 1)

            pairs.append(
                {
                    "pair": f"{u1} <-> {u2}",
                    "distance": round(dist, 2),
                    "risk": round(risk * 100, 1),
                    "eta_min": eta,
                }
            )
            if risk > max_risk:
                max_risk = risk
                hottest_pair = (u1, u2)
                min_eta = eta

    nodes = []
    for u in UNIVERSES:
        u_risk = float(
            np.clip(
                (z_scores.loc[u] * 0.25 + shear_index * 0.5) * (1.0 - 0.5 * damping),
                0.0,
                1.0,
            )
        )
        status = (
            "CRITICAL"
            if u_risk >= 0.72
            else ("WARNING" if u_risk >= 0.45 else "NOMINAL")
        )
        nodes.append(
            {
                "universe": u,
                "z_score": round(float(z_scores.loc[u]), 2),
                "risk_pct": round(u_risk * 100, 1),
                "status": status,
            }
        )

    overall_status = (
        "CRITICAL"
        if max_risk >= 0.72
        else ("WARNING" if max_risk >= 0.45 else "NOMINAL")
    )
    history = df.groupby("step")["energy"].mean().tail(25).round(2).tolist()

    return {
        "overall_status": overall_status,
        "shear_index": round(shear_index, 3),
        "surge_universe": surge_universe,
        "surge_level": round(surge_level, 2),
        "damping": round(damping, 2),
        "hottest_pair": f"{hottest_pair[0]} <-> {hottest_pair[1]}",
        "collision_eta_min": min_eta,
        "nodes": nodes,
        "pairs": sorted(pairs, key=lambda x: x["risk"], reverse=True),
        "history": history,
    }


def write_fallback(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
