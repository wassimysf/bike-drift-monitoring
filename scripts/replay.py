"""Replay the Bike Sharing data through the inference service, in time order.

Simulation of the production loop, one simulated day at a time:

    1. bootstrap  : send the actuals of the training period (lag history)
    2. every day D: at "midnight" the planner asks for D's 24 hourly forecasts
                    (POST /predict/batch), then the real counts of D arrive at the
                    end of each hour (POST /feedback).

Speed is configurable in simulated days per second (0 = as fast as possible).
At --speed 20 the two years replay in about 35 seconds; the weekly batch job
(running with --loop) picks up each week as soon as it is complete.

    python scripts/replay.py --url http://localhost:8000 --speed 20
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bikemon.config import load_config  # noqa: E402
from bikemon.data import load_hourly  # noqa: E402

PAYLOAD = ["holiday", "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"]


def wait_ready(client: httpx.Client, timeout: float = 300) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            r = client.get("/health")
            if r.status_code == 200 and r.json()["status"] == "ok":
                print(f"[replay] service ready, model v{r.json()['model_version']}")
                return
        except httpx.HTTPError:
            pass
        time.sleep(2)
    raise SystemExit("service not ready")


def actual_payload(day: pd.DataFrame) -> list[dict]:
    obs = day[day["observed"]]
    return [{"ts": ts.isoformat(), "cnt": int(c)} for ts, c in obs["cnt"].items()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--speed", type=float, default=20.0, help="simulated days per second (0 = max)")
    ap.add_argument("--start", default=None, help="first production day (default: config)")
    ap.add_argument("--end", default=None, help="last day, exclusive (default: config)")
    args = ap.parse_args()

    cfg = load_config()
    p = cfg["periods"]
    hourly = load_hourly(cfg)
    start = pd.Timestamp(args.start or p["train_end"])
    end = pd.Timestamp(args.end or p["production_end"])

    with httpx.Client(base_url=args.url, timeout=60) as client:
        wait_ready(client)
        hist = hourly.loc[(hourly.index >= p["history_start"]) & (hourly.index < start)]
        client.post("/feedback", json=actual_payload(hist)).raise_for_status()
        print(f"[replay] bootstrap: {int(hist['observed'].sum())} historical actuals sent")

        n_pred = 0
        for day in pd.date_range(start, end - pd.Timedelta(days=1), freq="D"):
            t0 = time.time()
            d = hourly.loc[(hourly.index >= day) & (hourly.index < day + pd.Timedelta(days=1))]
            obs = d[d["observed"]]  # hours absent from the source have no weather record either
            if len(obs):
                hours = [{"ts": ts.isoformat(), **{k: (int(r[k]) if k in ("holiday", "workingday", "weathersit")
                                                     else float(r[k])) for k in PAYLOAD}}
                         for ts, r in obs.iterrows()]
                resp = client.post("/predict/batch", json=hours)
                if resp.status_code == 200:
                    n_pred += len(resp.json())
                else:
                    print(f"[replay] {day:%Y-%m-%d}: {resp.status_code} {resp.text[:120]}")
                client.post("/feedback", json=actual_payload(d)).raise_for_status()
            if day.day == 1:
                print(f"[replay] {day:%Y-%m} … {n_pred} predictions so far")
            if args.speed > 0:
                time.sleep(max(0.0, 1.0 / args.speed - (time.time() - t0)))
        print(f"[replay] done: {n_pred} predictions")


if __name__ == "__main__":
    main()
