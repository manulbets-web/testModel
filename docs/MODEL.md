# The model: hierarchical Bradley-Terry on the comparison graph

## The market

Tennis match winners at the lower levels (ITF M15/M25/W15–W50, Challenger, WTA 125) on Kalshi, and
Challenger and tour match winners on Novig. Every match settles within hours of the first ball.

Why this market:

* Kalshi lists well over 100 ITF matches a day. In the data, 54% of 2026 ITF-level matches have no
  Pinnacle line (28% of those that traded pre-match on Kalshi), so there is a segment with no sharp
  price to copy, where whoever quotes has to form an opinion from results.
* Lower-level tennis is a sparse graph. A player in a South American M15 swing and a player in a
  Tunisian M15 swing may be linked only through a handful of travelling opponents. How well two
  players can be compared depends on the paths between them, which a rating number per player
  (Elo, Glicko) cannot express.
* The data were already here: 484,506 singles matches since 2021 with Pinnacle opening and closing
  odds, 56,534 linked Kalshi events with every trade, 5,827 linked Novig markets with every trade.

## The graph

Every unknown is a node and every piece of information is a weighted edge.

```
root (fixed at 0)
  └─ entry group   (tier of the player's first match × whether it was a qualifying match; 10 groups)
       └─ player
            ══ result edge ══  opponent        Bernoulli-logit likelihood
            ══ market edge ══  opponent        Gaussian likelihood on the closing-line logit
```

* **Skill.** Player *i* has skill θ_i in logit units: P(i beats j) = σ(θ_i − θ_j) in a best-of-three
  match, σ(1.26·(θ_i − θ_j)) in a best-of-five match.
* **Hierarchy (prior edges).** θ_i ~ N(μ_g(i), τ_p²), μ_g ~ N(0, τ_g²). In graph terms: an edge
  of weight 1/τ_p² from each player to its group node, and an edge of weight 1/τ_g² from each
  group node to the root. A player with no matches sits at the group mean; evidence pulls him
  away from it at a rate set by the edge weights. Players who entered at ITF or junior level get
  a wider τ_p than players who entered at Challenger or tour level.
* **Result edges.** A match played *a* days ago enters the likelihood with weight 2^(−a/H).
* **Market edges.** The no-vig closing logit of a past match is read as a measurement of
  θ_i − θ_j on that day with noise variance σ_m² + q_m·a: σ_m is how well a sharp close measures
  the gap on the day, q_m·a is how far the gap has drifted since. Yesterday's line is worth about
  a hundred results (precision 27 against at most 0.25 for a result), a month-old line about
  eight, a year-old line less than one. This is HodgeRank (least squares ranking on a graph of pairwise differences) with
  time-varying edge weights, fused with the result likelihood.
* **Surface layer (tested, not in the production run).** One more level below the player:
  player × surface nodes tied to the player node with weight 1/τ_s²; matches then join surface
  nodes.

## Inference is a graph Laplacian solve

The log posterior is

```
Σ_results  w_e [ y_e s_e d_e − log(1 + exp(s_e d_e)) ]
− ½ Σ_market (m_e − d_e)² / (σ_m² + q_m a_e)
− ½ Σ_prior  k_e d_e²                       d_e = θ_u(e) − θ_v(e)
```

Its Hessian is A = BᵀWB, where B is the edge-node incidence matrix and W holds one weight per edge:
w·s²·p(1−p) for a result, 1/(σ_m² + q_m a) for a line, 1/τ² for a prior edge. With the root
removed (grounded), A is the weighted Laplacian of the whole graph. The MAP is found by Newton
steps θ ← θ + A⁻¹g, each one a sparse symmetric solve (preconditioned conjugate gradient). The fit
is refreshed after every day of matches, warm-started from the day before.

## Uncertainty is effective resistance

Under the Laplace approximation the posterior covariance is A⁻¹, so

```
Var(θ_i − θ_j) = (e_i − e_j)ᵀ A⁻¹ (e_i − e_j) = R_eff(i, j)
```

the effective resistance between the two players in the weighted graph: the voltage needed to
push one unit of current from *i* to *j* when every edge is a resistor of conductance w_e. It is
small when many independent, heavy paths join the two players and large when they are joined only
through thin bridges or through the prior. A per-player rating deviation cannot do this: two
players with 100 matches each inside two separate circuits both look "well rated", yet their
*difference* is known only as well as the bridge between the circuits.

R_eff is computed exactly for every predicted match (sparse symmetric factorisation by PARDISO,
one per day, one solve per match).

The quoted probability integrates over that uncertainty:

```
p = E[σ(d)] ≈ σ( d̂ / sqrt(1 + π R_eff / 8) )
```

so thinly connected pairs are pulled toward 50%, and the edge required before betting grows with
R_eff automatically.

## What is and is not in the information set

A match on calendar day D (Valuebetennis dates, UTC+3) is priced from matches dated D−1 or
earlier: their results and their Pinnacle closes. The match's own opening and closing lines are
never inputs. The exchange backtests add a stricter variant that only uses trades made after
00:00 UTC of day D, by which time every match the model used started at least three hours earlier.

## Parameters

| Symbol | Meaning | Value | How set |
|---|---|---:|---|
| H | half-life of a result | 480 days | tuned on 2023 |
| τ_p | player sd around group mean, Challenger/tour entrants | 1.2 | tuned on 2023 |
| τ_p,low | same, ITF/junior entrants | 2.5 | tuned on 2023 |
| τ_g | group-mean sd around the root | 3.0 | fixed (weak) |
| σ_m | noise of a closing line as a measurement of the gap | 0.15 | tuned on 2023 |
| q_m | drift variance per day of age | 0.015 | tuned on 2023 |
| best-of-five scale | logit ratio bo5/bo3 | 1.26 | derived from set-win algebra |
| window | history kept | 1,095 days | fixed |

Every tuning run is in `logs/runs.jsonl` and tabulated in `docs/LOG.md`.

## Doubles: the same idea on a pair graph

Added 19 December 2026 (`graphbt/doubles.py`; the reasoning and every run are in `docs/LOG.md` part 2).

```
d = δ_a1 + δ_a2 − δ_b1 − δ_b2            P(pair a wins) = σ(d)
δ_i ~ N(β · θ_i, τ²)                      θ_i = the player's singles skill that day, from the model above
δ_i ~ N(μ_level, τ_u²)                    players with no singles record
```

A match is a hyperedge on four players (incidence row +1, +1, −1, −1). Partners change from week
to week, so a rating per pair has almost nothing to learn from, while a rating per player learns
from every pairing the player has been in. The singles model supplies the prior, so the doubles
model starts from what is already known about each player and only has to learn how his doubles
differs. Inference is the same Newton iteration on a (hypergraph) Laplacian; Var(d) = bᵀA⁻¹b is
the effective resistance of the match and discounts the price exactly as in singles.

| Symbol | Meaning | Value | How set |
|---|---|---:|---|
| β | loading of singles skill in the prior mean | 0.45 | tuned on July–September 2026 |
| τ | player sd around β·θ | 0.6 | tuned on July–September 2026 |
| τ_u | sd of a no-singles player around the level mean | 2.0 | tuned on July–September 2026 |
| τ_g | sd of the level means | 2.0 | fixed |
| half-life | age weight of a doubles result | 240 days | fixed (no effect with 5½ months of data) |

A trade made on UTC day T is priced from singles matches dated before T and doubles matches whose
market closed before 00:00 UTC of T.
