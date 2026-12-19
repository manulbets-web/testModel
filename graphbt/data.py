"""Match table from the Valuebetennis files (results + Pinnacle opening and closing odds).

One row per singles match, oriented so that side "a" is chosen by a hash of the match id
(the raw file lists the winner first more often than not from 2026, see LOG D-07).
"""
from __future__ import annotations

import glob
import pathlib
import re
import unicodedata

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
VBT = ROOT / "data" / "raw" / "valuebetennis"
DERIVED = ROOT / "data" / "derived"

SURF = {"dur": 0, "dur intérieur": 0, "moquette intérieur": 0, "terre battue": 1, "gazon": 2}
SURF_NAMES = ["hard", "clay", "grass"]
TIER_NAMES = ["ITF15", "ITF25-50", "Challenger/W60+", "Tour", "Juniors/other"]
BO5_SCALE = 1.26          # logit(best-of-5) / logit(best-of-3) for equal set-win probability (LOG A-04)
EPOCH = np.datetime64("2021-01-01")


def norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return " ".join(re.sub(r"[^a-z ]", " ", s.replace("-", " ").replace("'", "")).split())


def tier_of(cat: str, tournoi: str) -> int:
    pre = str(tournoi).split()[0] if str(tournoi) else ""
    if cat == "ITF":
        m = re.match(r"^[MW](\d+)", pre)
        n = int(m.group(1)) if m else 15
        return 0 if n <= 15 else 1
    if cat == "Challenger":
        m = re.match(r"^W(\d+)", pre)
        if m:
            return 1 if int(m.group(1)) <= 50 else 2
        return 2
    if cat in ("Main tour", "Masters", "Grand Chelem", "Coupe Davis / BJK Cup"):
        return 3
    return 4


def devig(o1, o2, method="power"):
    """Two-way decimal odds -> fair probability of side 1."""
    o1 = np.asarray(o1, float)
    o2 = np.asarray(o2, float)
    q1, q2 = 1.0 / o1, 1.0 / o2
    if method == "mult":
        return q1 / (q1 + q2)
    if method == "logit":          # equal shift in log-odds: p1 = sqrt(odds-ratio) form
        l = 0.5 * (np.log(q1 / (1 - q1)) - np.log(q2 / (1 - q2)))
        return 1 / (1 + np.exp(-l))
    if method == "power":          # q1^k + q2^k = 1
        k = np.ones_like(q1)
        ok = np.isfinite(q1) & np.isfinite(q2) & (q1 > 0) & (q2 > 0) & (q1 < 1) & (q2 < 1)
        for _ in range(60):
            f = q1 ** k + q2 ** k - 1
            df = q1 ** k * np.log(q1) + q2 ** k * np.log(q2)
            step = np.where(ok, f / df, 0.0)
            k = k - step
        p = q1 ** k
        return np.where(ok, p, np.nan)
    raise ValueError(method)


def load_raw() -> pd.DataFrame:
    v = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(VBT / "matches_*.csv.gz")))], ignore_index=True)
    v = v.drop_duplicates("match_id")
    v["t"] = pd.to_datetime(v.date, errors="coerce")
    return v[v.t.notna()].copy()


def build(devig_method: str = "power") -> pd.DataFrame:
    v = load_raw()
    s = v.score.astype(str).str.lower()
    wo = s.str.contains("w/o") | s.str.contains("walkover")
    ret = s.str.contains("ret") | s.str.contains("def") | s.str.contains("abd")
    flip = (v.match_id.values * 2654435761 % 2 ** 32) >> 16 & 1      # deterministic pseudo-random side
    flip = flip.astype(bool)
    a_id = np.where(flip, v.joueur2_id, v.joueur1_id)
    b_id = np.where(flip, v.joueur1_id, v.joueur2_id)
    num = lambda c: pd.to_numeric(v[c], errors="coerce").values   # noqa: E731
    o1o, o2o, o1c, o2c = num("cote1_ouverture"), num("cote2_ouverture"), num("cote1_cloture"), num("cote2_cloture")
    oa_open, ob_open = np.where(flip, o2o, o1o), np.where(flip, o1o, o2o)
    oa_close, ob_close = np.where(flip, o2c, o1c), np.where(flip, o1c, o2c)
    rnd = pd.to_numeric(v.tour, errors="coerce").fillna(0).astype(int).values
    cat = v.categorie.fillna("").values
    tier = np.array([tier_of(c, t) for c, t in zip(cat, v.tournoi.values)])
    slam_main = (cat == "Grand Chelem") & (rnd >= 4)
    out = pd.DataFrame({
        "match_id": v.match_id.values, "t": v.t.values,
        "day": ((v.t.values.astype("datetime64[D]") - EPOCH) / np.timedelta64(1, "D")).astype(int),
        "time_known": (v.t.dt.strftime("%H:%M:%S") != "00:00:00").values,
        "tour": v.genre.values, "cat": cat, "tier": tier, "tourney": v.tournoi.values, "tourney_id": v.tournoi_id.values,
        "round": rnd, "qual": (rnd <= 3) & (cat != "Coupe Davis / BJK Cup"),
        "surf": v.surface.map(SURF).fillna(0).astype(int).values, "indoor": v.surface.isin(["dur intérieur", "moquette intérieur"]).values,
        "bo5": slam_main & (v.genre.values == "atp"),
        "a_id": a_id, "b_id": b_id,
        "a_name": np.where(flip, v.joueur2, v.joueur1), "b_name": np.where(flip, v.joueur1, v.joueur2),
        "y": np.where(wo.values, np.nan, (v.vainqueur_id.values == a_id).astype(float)),
        "wo": wo.values, "ret": ret.values & ~wo.values, "dur_min": num("duree_min"),
        "oa_open": oa_open, "ob_open": ob_open, "oa_close": oa_close, "ob_close": ob_close,
    })
    for k in ("open", "close"):
        ok = np.isfinite(out[f"oa_{k}"]) & np.isfinite(out[f"ob_{k}"]) & (out[f"oa_{k}"] > 1) & (out[f"ob_{k}"] > 1)
        p = np.full(len(out), np.nan)
        p[ok.values] = devig(out.loc[ok, f"oa_{k}"].values, out.loc[ok, f"ob_{k}"].values, devig_method)
        out[f"p_{k}"] = p
        out[f"vig_{k}"] = np.where(ok, 1 / out[f"oa_{k}"] + 1 / out[f"ob_{k}"] - 1, np.nan)
    out = out[out.a_id != out.b_id].sort_values(["t", "match_id"]).reset_index(drop=True)
    return out


def load(tour: str | None = None) -> pd.DataFrame:
    f = DERIVED / "matches.parquet"
    if not f.exists():
        DERIVED.mkdir(parents=True, exist_ok=True)
        build().to_parquet(f, index=False)
    d = pd.read_parquet(f)
    return d if tour is None else d[d.tour == tour].reset_index(drop=True)
