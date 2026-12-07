"""Extract the best discovery regions into independent refinement archives."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

import argparse
import json

import numpy as np


def _region(tag):
    tag = str(tag)
    if tag.startswith("basin"):
        return tag.split("-", 1)[0]
    if tag.startswith("global-"):
        return "global"
    if tag.startswith("bridge"):
        return "bridge"
    return None


def prepare(discovery, base, out, top=2, handoff=None, require_eligible=True):
    discovery = Path(discovery)
    base = Path(base)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with np.load(discovery, allow_pickle=True) as source, np.load(base, allow_pickle=True) as initial:
        rows = np.asarray(source["rows"], dtype=float)
        quanta = np.asarray(source["quanta"], dtype=float)
        totals = np.asarray(source["totals"], dtype=float)
        complete = (
            np.asarray(source["complete"], dtype=bool)
            if "complete" in source.files else np.isfinite(quanta).all(axis=(1, 2))
        )
        eligible = (
            np.asarray(source["incumbent_eligible"], dtype=bool)
            if "incumbent_eligible" in source.files else complete.copy()
        )
        origin = (
            np.asarray(source["origin"]).astype(str)
            if "origin" in source.files else np.full(len(rows), "train")
        )
        base_count = len(initial["rows"])
        if len(rows) < base_count or not np.allclose(rows[:base_count], initial["rows"]):
            raise ValueError("discovery archive does not begin with the requested base archive")
        regions = np.asarray([_region(item) for item in origin], dtype=object)
        handoff_ranking = None
        if handoff is not None:
            handoff_ranking = {
                str(item["region"]): item for item in json.loads(Path(handoff).read_text())
            }
        ranking = []
        for name in sorted({item for item in regions if item is not None}):
            members = np.flatnonzero((regions == name) & complete & np.isfinite(totals))
            accepted = members[eligible[members]] if require_eligible else members
            if len(accepted):
                if handoff_ranking is not None:
                    if str(name) not in handoff_ranking:
                        continue
                    record = handoff_ranking[str(name)]
                    best = int(record["index"])
                    if best not in accepted:
                        reason = "audit-eligible" if require_eligible else "a complete finite row"
                        raise ValueError("handoff winner for {} is not {}".format(name, reason))
                    ranking_score = float(record["handoff_mean"])
                    handoff_mean = ranking_score
                else:
                    best = int(accepted[np.argmin(totals[accepted])])
                    ranking_score = float(totals[best])
                    handoff_mean = None
                ranking.append((ranking_score, str(name), best, members, handoff_mean))
        ranking.sort()
        if int(top) < 1:
            raise ValueError("top must be positive")
        if not ranking:
            raise ValueError("no completed discovery regions are available")
        n_keep = min(int(top), len(ranking))
        if n_keep < int(top):
            print(
                "warning: requested {} regions, only {} completed; writing that many branches".format(
                    int(top), n_keep,
                ),
                file=sys.stderr,
            )
        manifest = []
        for rank, (_ranking_score, name, best_index, members, handoff_mean) in enumerate(ranking[:n_keep]):
            keep = np.unique(np.concatenate((np.arange(base_count, dtype=int), members)))
            payload = {}
            for key in source.files:
                value = source[key]
                if np.asarray(value).ndim and len(value) == len(rows):
                    payload[key] = value[keep]
                else:
                    payload[key] = value
            payload["complete"] = complete[keep]
            eligible_keep = np.array(eligible[keep], dtype=bool, copy=True)
            if not require_eligible:
                # The selected complete row is the refinement incumbent. The
                # audit rule inside refinement is unchanged.
                eligible_keep[np.flatnonzero(keep == best_index)] = True
            payload["incumbent_eligible"] = eligible_keep
            payload["origin"] = origin[keep].astype("U32")
            path = out / "branch_{}.npz".format(rank)
            np.savez(path, **payload)
            manifest.append({
                "rank": int(rank), "region": name, "archive": str(path),
                "source_index": int(best_index), "source_mean": float(totals[best_index]),
                "handoff_mean": handoff_mean,
                "region_complete_designs": int(len(members)), "archive_rows": int(len(keep)),
            })
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discovery", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--top", type=int, default=2)
    parser.add_argument("--handoff", default=None, help="shared fresh-panel region ranking JSON")
    parser.add_argument(
        "--no-eligibility-gate", action="store_true",
        help="accept each region's best complete finite handoff row, ignoring incumbent_eligible",
    )
    args = parser.parse_args()
    print(json.dumps(prepare(
        args.discovery, args.base, args.out, args.top, handoff=args.handoff,
        require_eligible=not args.no_eligibility_gate,
    ), indent=2))


if __name__ == "__main__":
    main()
