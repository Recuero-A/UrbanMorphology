"""M22 ruling 6: draw hold-H2, the sealed confirmation towns of M22's E6 (docs/M22_PLAN.md §4 objection 1, §9 ruling 6).

Ids only. This script reads LIST FILES as membership and order, never town data: it never downloads, loads, renders or
measures any hold-H2 (or hold-H) settlement. Inputs:
  * configs/m20_pool/lists/hold.csv.gz, columns id, rank, region, kind, block only (the seeded order of M20 D1: rank =
    sha256(salt + "order" + id); salt = configs/m20_pool/salt.json);
  * M20's hold-H walk record, column ``id`` only (which hold-list candidates that walk examined = the USED part):
    data/processed/m20/walk/hold_terrain.csv / hold_osm.csv / hold_accepted.csv, whichever exist (env
    HOLDH_WALK_FILES = comma-separated paths overrides). The terrain record lists every candidate a walk examined
    (m20_walk.stage_terrain evaluates in list order; the gate only revisits those).

Rule (declared): the same seeded walk as M20 D1 (strata region x size, each in list order, round robin at E6 time with
the terrain check, the 2-per-block cap and the OSM completeness gate). Strata: R1-R4 x town / city, the strata of the
train walk that trained M22's generator (R5 and villages are left out). The UNUSED part of a stratum = its candidates
whose rank lies beyond the last candidate M20's hold-H walk examined in that stratum (a stratum it never examined is
wholly unused). The hold-H2 list = those ids in list order; the E6 walk consumes it from the head with the gate, and
stops at N accepted. N = 44: the plan sets N "from a power analysis on the E2 / E4 pilots" (§4, §7 item 2), which does
not exist yet; until it does, hold-H's N (M20_LOG F13 / D4b ruling 5: N = max(44, 43.9, 40) = 44) is used, as
instructed. Fallback (the study list's unused tail) is not needed while the hold tail holds at least N x 85 candidates
(the train walk examined 2,213 candidates for 26 acceptances, about 85 each); below that the draw refuses and the PI
decides.

Refusal: if M20's hold-H walk has not run (no record), the unused part is not defined yet and ``run draw`` exits 3
without writing anything: drawing now could overlap the hold-H walk that D6 has still to run. Plan calendar: hold-H walk
at D6 (by 11 Dec), hold-H2 committed 21 Dec, before E6.

    python scripts/m22_holdh2.py list | run draw | done draw
Output: data/processed/m22/holdh2_list.json (N, rule, input hashes, per-stratum counts, ids, sha256 of the id text) and
data/processed/m22/holdh2_list.json.sha256 (sha256 of the json file). data/processed/ is git-ignored: commit with
``git add -f`` or copy to configs/.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LISTS = ROOT / "configs" / "m20_pool" / "lists"
M20_WALK = ROOT / "data" / "processed" / "m20" / "walk"
OUT = ROOT / "data" / "processed" / "m22" / "holdh2_list.json"
N, N_SOURCE = 44, "hold-H's N (docs/M20_LOG.md F13 and D4b ruling 5); M22's own power analysis on the E2 / E4 pilots replaces it"
PER_ACCEPTED = 85                                       # train walk: 2,213 candidates examined for 26 accepted
REGIONS, KINDS = ("R1", "R2", "R3", "R4"), ("town", "city")


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def walk_files() -> list:
    env = os.environ.get("HOLDH_WALK_FILES", "")
    fs = [Path(x) for x in env.split(",") if x] or [M20_WALK / f"hold_{k}.csv" for k in ("terrain", "osm", "accepted")]
    return [f if f.is_absolute() else ROOT / f for f in fs]


def valid() -> bool:
    try:
        d = json.loads(OUT.read_text())
        ok = hashlib.sha256(("\n".join(d["ids"]) + "\n").encode()).hexdigest() == d["ids_sha256"]
        return ok and Path(f"{OUT}.sha256").read_text().split()[0] == sha_file(OUT)
    except Exception:
        return False


def draw() -> int:
    if valid():
        print("draw: done (cached)")
        return 0
    import pandas as pd
    fs = [f for f in walk_files() if f.exists()]
    if not fs:
        print("refused: M20's hold-H walk record does not exist yet (" + ", ".join(str(f.relative_to(ROOT)) if
              f.is_relative_to(ROOT) else str(f) for f in walk_files()) + "); the unused part of the hold list is not "
              "defined before that walk has run (ruling 6). Nothing written.", file=sys.stderr)
        return 3
    used = set()
    for f in fs:
        used |= set(pd.read_csv(f, usecols=["id"]).id)                       # membership only
    H = pd.read_csv(LISTS / "hold.csv.gz", usecols=["id", "rank", "region", "kind", "block"])
    if not used <= set(H.id):
        raise SystemExit(f"refused: {len(used - set(H.id))} id(s) of the walk record are not hold-list ids")
    H = H[H.region.isin(REGIONS) & H.kind.isin(KINDS)].copy()
    H["stratum"] = H.region + ":" + H.kind
    parts, counts = [], {}
    for s, g in H.sort_values("rank").groupby("stratum"):
        u = g[g.id.isin(used)]
        last = int(u["rank"].max()) if len(u) else -1
        tail = g[g["rank"] > last]
        parts.append(tail)
        counts[s] = {"listed": len(g), "examined_by_holdH": len(u), "last_examined_rank": last, "unused": len(tail)}
    D = pd.concat(parts).sort_values("rank")
    ids = list(D.id)
    if len(ids) < N * PER_ACCEPTED:
        raise SystemExit(f"refused: the unused hold tail holds {len(ids)} candidates < N x {PER_ACCEPTED}; the study "
                         "list's unused tail (fallback) needs the PI's decision")
    lst = json.loads((ROOT / "configs" / "m20_pool" / "split_manifest.json").read_text())["lists"]
    rec = {"what": "hold-H2: sealed confirmation settlements of M22 E6 (ruling 6); ids only, no town data read",
           "N": N, "N_source": N_SOURCE, "drawn_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "rule": "M20 D1 seeded order (rank); strata R1-R4 x town/city; per stratum the candidates beyond the last "
                   "one M20's hold-H walk examined; list order; the E6 walk applies terrain, block cap and gate from "
                   "the head and stops at N accepted",
           "inputs": {"hold_list": "configs/m20_pool/lists/hold.csv.gz", "hold_list_sha256": sha_file(LISTS / "hold.csv.gz"),
                      "hold_list_sha256_manifest": lst.get("hold", {}).get("sha256"),
                      "salt": json.loads((ROOT / "configs" / "m20_pool" / "salt.json").read_text())["pulse"]["outputValue"],
                      "holdH_walk_record": [{"file": str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else str(f),
                                             "sha256": sha_file(f), "column_read": "id"} for f in fs],
                      "holdH_examined_ids": len(used)},
           "strata": counts, "n_ids": len(ids), "ids_sha256": hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest(),
           "ids": ids}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_name(f"{OUT.name}.{os.getpid()}.part")
    tmp.write_text(json.dumps(rec, indent=1))
    os.replace(tmp, OUT)
    h = Path(f"{OUT}.sha256")
    tmp = h.with_name(f"{h.name}.{os.getpid()}.part")
    tmp.write_text(f"{sha_file(OUT)}  {OUT.name}\n")
    os.replace(tmp, h)
    print(f"hold-H2: N = {N}, {len(ids)} candidate ids, ids sha256 {rec['ids_sha256']}, file sha256 {sha_file(OUT)}")
    return 0


def main() -> int:
    a = sys.argv[1:]
    if a == ["list"]:
        print("draw")
        return 0
    if a == ["run", "draw"]:
        return draw()
    if a == ["done", "draw"]:
        return 0 if valid() else 1
    print("usage: m22_holdh2.py list | run draw | done draw", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
