"""Structure of the comparison graph: components, communities (Louvain), bridges.

For each snapshot date the graph is built from the previous 365 days of matches (players = nodes,
matches = edges).  Communities found at the snapshot are then used to label the matches of the following
months as within-community or cross-community, so nothing looks ahead.
Writes reports/graph_stats.json and data/derived/match_community.parquet.
"""
import json
import pathlib
import sys

import networkx as nx
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from graphbt import data as D   # noqa: E402

SNAPS = ["2025-01-01", "2025-07-01", "2026-01-01", "2026-04-01", "2026-07-01", "2026-10-01"]


def main():
    m = D.load()
    out = {}
    labels = []
    for tour in ("atp", "wta"):
        mt = m[m.tour == tour]
        for i, s in enumerate(SNAPS):
            s0 = pd.Timestamp(s)
            w = mt[(mt.t >= s0 - pd.Timedelta(days=365)) & (mt.t < s0) & mt.y.notna()]
            g = nx.Graph()
            e = w.groupby([np.minimum(w.a_id, w.b_id), np.maximum(w.a_id, w.b_id)]).size()
            g.add_weighted_edges_from((int(a), int(b), int(c)) for (a, b), c in e.items())
            comps = sorted(nx.connected_components(g), key=len, reverse=True)
            giant = g.subgraph(comps[0])
            com = nx.community.louvain_communities(giant, weight="weight", seed=1, resolution=1.0)
            com = sorted(com, key=len, reverse=True)
            mod = nx.community.modularity(giant, com, weight="weight")
            cid = {p: k for k, c in enumerate(com) for p in c}
            n_bridge = sum(1 for _ in nx.bridges(giant))
            deg = np.array([d for _, d in giant.degree()])
            # name each community by its most common tournaments
            wa = w.assign(ca=w.a_id.map(cid), cb=w.b_id.map(cid))
            inside = wa[wa.ca == wa.cb]
            top = inside.groupby("ca").tourney.agg(lambda x: ", ".join(x.str.replace(r"^[MW]\d+(\+H)? ", "", regex=True).value_counts().index[:3]))
            tiers = inside.groupby("ca").tier.mean()
            rec = {"players": g.number_of_nodes(), "distinct_pairs": g.number_of_edges(), "matches": int(len(w)), "components": len(comps),
                   "giant_share": len(comps[0]) / g.number_of_nodes(), "median_degree": float(np.median(deg)), "share_degree_1": float((deg == 1).mean()),
                   "bridge_edges": n_bridge, "communities": len(com), "modularity": float(mod),
                   "share_matches_within_community": float((wa.ca == wa.cb).mean()),
                   "largest": [{"size": len(c), "mean_tier": float(tiers.get(k, np.nan)), "typical_events": top.get(k, "")} for k, c in enumerate(com[:8])]}
            out[f"{tour}|{s}"] = rec
            print(tour, s, {k: v for k, v in rec.items() if k != "largest"}, flush=True)
            # label the matches from this snapshot to the next
            s1 = pd.Timestamp(SNAPS[i + 1]) if i + 1 < len(SNAPS) else pd.Timestamp("2027-01-01")
            f = mt[(mt.t >= s0) & (mt.t < s1)]
            ca, cb = f.a_id.map(cid), f.b_id.map(cid)
            lab = np.where(ca.isna() | cb.isna(), "unseen", np.where(ca == cb, "within", "cross"))
            labels.append(pd.DataFrame({"match_id": f.match_id.values, "community_rel": lab}))
    pd.concat(labels).to_parquet(ROOT / "data" / "derived" / "match_community.parquet", index=False)
    json.dump(out, open(ROOT / "reports" / "graph_stats.json", "w"), indent=1)


if __name__ == "__main__":
    main()
