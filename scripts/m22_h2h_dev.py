"""M22 head-to-head, Task A on the 30 development towns (E2 fold 0; protocol §3, §6, D8), after every Task A arm was
settled (9 frozen, Gu 2024 failing §4.6; configs/m22_h2h_frozen_taskA.json).

    python scripts/m22_h2h_dev.py jobs > outputs/m22/h2h/dev/jobs_dev.txt     # every arm's frozen setting, 5 knobs
    H2H_TUNE_OUT=outputs/m22/h2h/dev python scripts/m22_h2h_tune.py pool outputs/m22/h2h/dev/jobs_dev.txt

Arms: ours (tuned, amendment H: C4, widened knobs), ours frozen 28 Dec + E (secondary: C1, knobs x0.5-x2) and the 8
baselines at their frozen configuration and knob settings; seed 1. Slow arms first, so the pool ends evenly.
Results are development results (§3). Records go to outputs/m22/h2h/dev/<arm>/ as scripts/m22_h2h.py writes them.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "configs" / "m22_h2h_frozen_taskA.json"
ORDER = ["learned_A0", "ntg", "ours", "tracer", "lcp", "rule_infill", "emilien", "galin_P", "citygen"]


def dev_towns():
    T = json.loads((ROOT / "outputs" / "m22" / "e2" / "towns.json").read_text())
    out = sorted(t["id"] for t in T if t["fold"] == 0)
    assert len(out) == 30, len(out)
    return out


def settings():
    d = json.loads(FROZEN.read_text())
    s = {a: (v["cfg"], v["knobs"]) for a, v in d["arms"].items()}
    s.update({a: (v["cfg"], v["knobs"]) for a, v in d["arms_F"].items() if isinstance(v, dict) and "cfg" in v})
    assert "gu" not in s and d["gu"]["status"].startswith("failed")
    ours = [("ours", d["ours_tuned"]["cfg"], d["ours_tuned"]["knobs"]), ("ours", "C1", d["ours"]["knobs"])]
    return s, ours


def jobs():
    s, ours = settings()
    assert set(s) | {"ours"} == set(ORDER), sorted(s)
    out = []
    for arm in ORDER:
        rows = ours if arm == "ours" else [(arm, *s[arm])]
        for a, cfg, knobs in rows:
            out += [f"{a}|{t}|1|{k:g}|{cfg}" for t in dev_towns() for k in knobs]
    return out


if __name__ == "__main__":
    if sys.argv[1] == "jobs":
        J = jobs()
        print("\n".join(J))
        print(len(J), "jobs", file=sys.stderr)
