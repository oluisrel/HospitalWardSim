# src/calibration.py — reverted to *aggressive 24‑hour sweep* (no λ/stride hacks)
"""
Phase 1 · Step 2.2 — Model Validation / Calibration
==================================================

This is the **previous iteration** you were using before the lambda/stride
changes. It:

* enforces a **full 24‑hour day** (based on your existing `SIMULATION_STEP_MINUTES`),
* keeps the **dict‑task fix** and **distance tracker** patches only,
* runs a single **aggressive but finite sweep**: task ×{10,20,40,80,120,160}
  against fatigue 0 → 0.05 (step 0.005),
* exits early once error ≤ 10 %, and
* saves one CSV: `results/calibration_results.csv`.

No extra λ boost and no artificial stride change — exactly the earlier logic.

Run:
```bash
python src/calibration.py           # 10 runs/pair
python src/calibration.py --runs 30 # more stable once close
```
"""
from __future__ import annotations

import argparse
import importlib
import itertools
import math
import statistics
import sys
import time
import types
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from tqdm import tqdm

# -----------------------------------------------------------------------------
# Import project config
# -----------------------------------------------------------------------------
try:
    import config as cfg
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    cfg = importlib.import_module("config")  # type: ignore

from simulation.model import WardModel
from simulation.agents import NurseAgent  # type: ignore
from logic.rule_based import RuleBasedDecisionMaker  # type: ignore

# -----------------------------------------------------------------------------
# Runtime patches — distance tracker & dict‑task tolerant selector
# -----------------------------------------------------------------------------
CELL_SIZE_M = getattr(cfg, "CELL_SIZE_M", 1.4)

if not getattr(NurseAgent, "_dist_patch", False):
    _orig_init = NurseAgent.__init__  # type: ignore
    _orig_move = NurseAgent.move      # type: ignore

    def _init_patched(self, *args, **kwargs):  # type: ignore
        _orig_init(self, *args, **kwargs)
        self.distance_walked = 0.0

    def _move_patched(self):  # type: ignore
        prev = self.pos
        _orig_move(self)
        if self.pos != prev:
            self.distance_walked += CELL_SIZE_M

    NurseAgent.__init__ = _init_patched  # type: ignore
    NurseAgent.move = _move_patched      # type: ignore
    NurseAgent._dist_patch = True

if not getattr(RuleBasedDecisionMaker, "_dict_patch", False):
    import numpy as _np

    def _select_patched(self):  # type: ignore
        if self.agent.fatigue >= self.model.config.NURSE_BREAK_THRESHOLD:
            return self.create_break_task()
        tasks = self.model.get_pending_tasks()
        if not tasks:
            return None
        def loc(t):
            return t["location"] if isinstance(t, dict) else getattr(t, "location", None)
        dists = [_np.linalg.norm(_np.array(self.agent.pos) - _np.array(loc(t))) for t in tasks]
        return tasks[int(_np.argmin(dists))]

    RuleBasedDecisionMaker.select_next_task = _select_patched  # type: ignore
    RuleBasedDecisionMaker._dict_patch = True

# -----------------------------------------------------------------------------
# Calibration settings
# -----------------------------------------------------------------------------
TARGET = 10_524.29
TOLERANCE = 0.10
OUT_DIR = Path("results")
OUT_DIR.mkdir(exist_ok=True)

GRID_MULT = [10, 20, 40, 80, 120, 160]
GRID_FAT  = np.linspace(0.000, 0.050, 11)  # 0 → 0.05 in 0.005 steps

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def clone_cfg():
    ns = types.SimpleNamespace()
    for k in dir(cfg):
        if k.isupper():
            setattr(ns, k, getattr(cfg, k))
    return ns


def enforce_24h(c):
    step_min = getattr(c, "SIMULATION_STEP_MINUTES", 1)
    full_day = int(24 * 60 / step_min)
    if getattr(c, "SIMULATION_STEPS", 480) < full_day:
        c.SIMULATION_STEPS = full_day

# -----------------------------------------------------------------------------
# Simulation wrappers
# -----------------------------------------------------------------------------

def run_once(c) -> float:
    model = WardModel(c)
    for _ in range(c.SIMULATION_STEPS):
        model.step()
    return sum(
        a.distance_walked for a in model.schedule.agents if isinstance(a, NurseAgent)
    )


def eval_pair(mult: float, fat: float, runs: int):
    lc = clone_cfg()

    lc.LAYOUT = "Corridor"
    lc.ACTIVE_ACUITY_MIX = "Baseline"
    lc.TASK_GENERATION_RATES = {
        k: v * mult for k, v in lc.TASK_GENERATION_RATES.items()
    }
    lc.NURSE_FATIGUE_RATE = fat

    enforce_24h(lc)

    mean = statistics.fmean(run_once(lc) for _ in range(runs))
    err = abs(mean - TARGET) / TARGET
    return mean, err

# -----------------------------------------------------------------------------
# Sweep loop (finite, with early exit)
# -----------------------------------------------------------------------------

def sweep(runs: int):
    rows: List[dict] = []
    total = len(GRID_MULT) * len(GRID_FAT)
    print(f"▶️  Aggressive sweep: {total} pairs × {runs} runs")
    for mult, fat in tqdm(itertools.product(GRID_MULT, GRID_FAT), total=total, unit="pair"):
        mean, err = eval_pair(mult, fat, runs)
        rows.append({"MULT": mult, "FAT": fat, "MEAN": mean, "ERR": err})
        if err <= TOLERANCE:
            break
    return pd.DataFrame(rows).sort_values("ERR")

# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Reverted aggressive 24‑hour sweep")
    ap.add_argument("--runs", type=int, default=10, help="MC runs per pair (default 10)")
    args = ap.parse_args()

    t0 = time.time()
    df = sweep(args.runs)
    dur = time.time() - t0

    best = df.iloc[0]
    csv_path = OUT_DIR / "calibration_results.csv"
    df.to_csv(csv_path, index=False)

    print(f"\n⏱  Completed in {dur/60:.1f} min — {len(df)} pairs × {args.runs} runs")
    print(f"📏  Target   : {TARGET:,.1f} m")
    print(f"🧮  Achieved : {best.MEAN:,.1f} m (error {best.ERR:.2%})")
    print(f"🔧  Params   : TASK ×{best.MULT:.0f} │ FATIGUE = {best.FAT:.3f}")
    print(f"🗂  CSV saved to {csv_path}")

    if best.ERR > TOLERANCE:
        sys.exit(1)
