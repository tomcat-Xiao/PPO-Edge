"""Diagnostic: effect of the planner ensemble size on forecast-wind MPC.

Small ensembles make "maximise the ensemble-mean dose" noisy: the optimum can
be a release time where only one member reaches the receptor.  This script
documents the check that motivated `plan_members: 9` in `config_pilot.yaml`.

    paper2/.venv/Scripts/python.exe paper2/diag_ensemble_size.py
"""
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uav_rl.config import load_config  # noqa: E402
from uav_rl.seeding import (  # noqa: E402
    TransportParams,
    forecast_ensemble,
    mpc_release_index,
    sample_seeding_scenario,
    simulate_dose,
    upwind_rule_index,
)


def main() -> int:
    base = load_config()
    pcfg = yaml.safe_load(open(ROOT / "paper2" / "config_pilot.yaml", encoding="utf-8"))
    params = TransportParams.from_cfg(pcfg["seeding"])

    # Same scenario keys as the pilot grid: episode index == scenario index,
    # lead level cycles over the four values.
    leads = (60, 120, 240, 480)
    scens = [
        sample_seeding_scenario(base, seed, leads[ep], params, scenario_index=ep)
        for seed in (101, 202, 303)
        for ep in range(len(leads))
    ]
    for sigma in (0.2, 0.4):
        for n_members in (5, 9, 15):
            mpc, rule = [], []
            for scn in scens:
                atms = forecast_ensemble(scn.atm, sigma, scn.seed, n_members)
                idx, _ = mpc_release_index(scn, atms, params)
                d = simulate_dose(
                    [scn.atm], scn.target, scn.route[idx][None, :], np.array([scn.route_t[idx]]),
                    params, updraft=scn.updraft,
                )
                mpc.append(d["c_norm"][0])
                iu = upwind_rule_index(scn, atms)
                du = simulate_dose(
                    [scn.atm], scn.target, scn.route[iu][None, :], np.array([scn.route_t[iu]]),
                    params, updraft=scn.updraft,
                )
                rule.append(du["c_norm"][0])
            print(
                f"sigma={sigma} members={n_members:2d} "
                f"mpc={np.mean(mpc):.4f} upwind_rule={np.mean(rule):.4f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
