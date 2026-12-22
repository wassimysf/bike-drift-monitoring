"""Run every report experiment in order (Q1, Q2, Q3) and print the headline numbers.

    python -m bikemon.experiments.run_all
"""
from __future__ import annotations

import json
import time

from . import q1_fixed_reference, q2_sample_size_trap, q3_alert_calibration


def main() -> None:
    t0 = time.time()
    q1 = q1_fixed_reference.main()
    q2 = q2_sample_size_trap.main()
    q3 = q3_alert_calibration.main()
    fixed_default = next(r for r in q1["fixed_reference_confusion"] if r["method"] == "default")
    temp_aa = next(r for r in q2["c_aa_test"] if r["feature"] == "temp")
    headline = {
        "Q1 weeks flagged (fixed, Evidently default)": f"{fixed_default['flagged_dataset_drift']}/{q1['weeks']}",
        "Q1 of which really degraded": fixed_default["flagged_and_degraded"],
        "Q2 A/A false-alarm rate, temp (contiguous vs iid)":
            f"{temp_aa['reject_contiguous']:.0%} vs {temp_aa['reject_random_iid']:.1%}",
        "Q3 recommended drift rule": q3["recommended_drift_rule"],
        "runtime_s": round(time.time() - t0, 1),
    }
    print(json.dumps(headline, indent=2, default=str))


if __name__ == "__main__":
    main()
