# Decision log

Everything decided, assumed, measured or changed while building this model, in the order it
happened (18–19 December 2026). Machine records: `logs/runs.jsonl` (one record per walk-forward
run, tabulated in `docs/TUNING_RUNS.md`), `reports/*.json` (every reported number),
`reports/RESULTS.md` (those numbers as tables).

Codes: **D** decision, **A** assumption, **S** data source, **I** model iteration, **P** parameter
estimate, **X** sensitivity analysis, **B** bug or incident, **L** limitation.

---

## 1. Choosing the market

**D-01. Market: tennis match winners at ITF and Challenger level on Kalshi; Novig as a second venue.**
Settles within hours. Reasons:

* The brief asked for a hierarchical model with built-in uncertainty that uses graph theory.
  Lower-level tennis is the cleanest case I could find in the data on hand: thousands of
  players, sparse and regionally clustered schedules, so how well two players can be compared
  depends on the paths between them.
* tennisModel was parked because set and game prices are a formula applied to a sharp moneyline.
  It never tried to originate the moneyline itself, and it never used Kalshi's ITF markets
  (95,234 markets, listed from April 2026).
* In the data, most ITF-level matches have no Pinnacle line (63% since 2021, 54% in 2026; 28% of
  the ITF matches that traded pre-match on Kalshi), so there is a segment with no sharp price to copy.
* The data were already collected: results with Pinnacle open and close since 2021, every Kalshi
  trade, every Novig trade.

Considered and not chosen: Kalshi daily-temperature markets (station graph; would need new
forecast archives, and it is a crowded field), a college-basketball schedule-graph model (that
market is already being worked in cbb-line-movement), NHL props (goalie_saves covers them).

**D-02. What "beating the market" means here.** Three tests, hardest first: (1) log loss against
Pinnacle's open and close; (2) return from betting Pinnacle's open; (3) return against actual
pre-match trades on Kalshi and Novig, as taker and as maker, after fees.

## 2. Data sources

**S-01. Valuebetennis, "Résultats et cotes de tennis depuis 2021"** (CC BY 4.0), copied from
`tennisModel/data/raw/valuebetennis` into `data/raw/valuebetennis`: six season files, 484,510
rows; 484,506 singles matches kept (284,016 men, 200,490 women; 4 rows with a player against
himself dropped). Fields used: date and time, tournament, category, surface, round code, both
players' site IDs and names, winner ID, score text, duration, Pinnacle opening and closing odds.
Pinnacle open on 238,262 matches, close on 190,737. By category: open on 34% of ITF, 63% of
Challenger, 98–100% of tour rows. 2021 has opens but no closes.

**S-02. Kalshi** (public API, collected by tennisModel): `markets.csv.gz` (ticker, player, result,
open and close time) and `bars_1m/*.parquet` (every trade as one-minute bars: contracts, VWAP,
contracts bought by yes-takers). Series used: KXITFMATCH, KXITFWMATCH, KXATPCHALLENGERMATCH,
KXWTACHALLENGERMATCH, KXATPMATCH, KXWTAMATCH. Read in place from the tennisModel clone by
`scripts/kalshi_link.py`; the linked, pre-match subset is saved here (`data/derived/kalshi_*.parquet`).

**S-03. Novig** (public trade files plus the signed history API, collected by tennisModel):
moneyline markets, outcomes, events with start times, and every trade. Read by
`scripts/novig_link.py`; subset saved in `data/derived/novig_*.parquet`.

**S-04. Not used:** Sackmann archive, Match Charting Project, ESPN, Wikidata (no serve statistics
or ages are in this model), Kalshi quote candles (they exist only for Challenger and tour
winners, not ITF), the goalie_saves repo (cloned, nothing needed from it).

## 3. Data preparation (`graphbt/data.py`)

**D-03. Side "a" is chosen by a hash of the match ID.** From 2026 the raw file lists the winner
first 60–69% of the time (noted in tennisModel), so the raw order must not reach any fitted
quantity. After the hash, side a wins 50.02% of matches.

**D-04. De-vig by the power method** (q1^k + q2^k = 1). **X-01:** log loss of the de-vigged close
on 2022–23 results, 73,852 matches: multiplicative 0.58436, logit-shift 0.58335, power 0.58338;
ITF only: 0.56958, 0.56798, 0.56795. Multiplicative is clearly worse (it ignores the
favourite-longshot tilt in the margin); power and logit-shift are equivalent; power kept.

**D-05. Tiers** (used only for the hierarchy): ITF15 (M15/W15); ITF25–50 (M25, W25–W50);
Challenger/W60+ (ATP Challenger, W60–W100, WTA 125); Tour (main tour, Masters, Slams, Davis/BJK
Cup); Juniors/other. Surfaces: hard (incl. indoor and carpet), clay, grass.

**A-01. Times are UTC+3 all year** (established in tennisModel; confirmed here: Kalshi closes its
winner market a median 1.99 h after the recorded start, 5th–95th percentile 1.05–4.47 h).
30% of ITF rows carry 00:00:00, meaning the time is unknown.

**A-02. Results.** The winner ID is taken as the result, retirements included (they settle bets).
Walkovers (score text "w/o", 0.25% of rows) are not results and are excluded from the likelihood.
Retirements are only marked in the score text from 2025 on, so no separate retirement handling
was attempted.

**A-03. Best-of-five scale 1.26.** If sets are independent with win probability s, the logit of
winning a best-of-five match is about 1.26 times the best-of-three logit (s = 0.6: 0.766/0.610 =
1.256; s = 0.7: 1.636/1.289 = 1.269). Applies to men's Slam main draws only.

## 4. Model design

**D-06. Hierarchical Bradley-Terry written as a weighted graph** (`docs/MODEL.md` has the
equations). Root, entry groups, players, with result edges and market edges between players. The
MAP is a sequence of grounded-Laplacian solves; the Laplace variance of a skill difference is the
effective resistance between the two players.

**D-07. Walk forward one calendar day at a time.** Day D is predicted from everything dated D−1 or
earlier, then D's matches are added and the fit refreshed (one warm-started Newton step,
conjugate gradient to 1e-6). **X-02:** two Newton steps per day instead of one changes the 2023
log loss from 0.55114 to 0.55112, so one is enough.

**A-04.** A match contributes a result edge and (if it had one) a closing-line edge, treated as
independent given the true skill gap. The close was set before the result, so its error and the
result's randomness are separate, but both reflect the same day's form; this is an approximation.

**A-05.** Variance comes from the Laplace approximation (Hessian at the MAP), and the predictive
probability from MacKay's approximation σ(d/√(1+πv/8)).

**A-06.** A player's entry group is the tier and qualifying status of the first match he or she
has in the data. Players established before 2021 therefore get the tier of their first 2021
match. The group only matters while a player has little data.

## 5. Model iterations

All log losses are on match results, both tours pooled. Tuning used predictions for 2023
(burn-in 2021–22); 2024 validates; 2025-01-01 to 2026-12-17 was not looked at until the
configuration was fixed. Hold-out numbers below are from `scripts/ladder.py`.

| | Iteration | 2023 | 2024 | 2025–26 | 2025–26, matches with a Pinnacle open (open itself: 0.5752) |
|---|---|---:|---:|---:|---:|
| I-0 | Elo, K = 250/(n+5)^0.4 | 0.5878 | 0.5780 | 0.5761 | 0.6030 |
| I-1 | graph Bradley-Terry, results only, one global prior | 0.5625 | 0.5608 | 0.5687 | 0.6012 |
| I-2 | + hierarchy: entry tier × qualifying, wider spread for ITF entrants | 0.5535 | 0.5532 | 0.5632 | 0.6011 |
| I-3 | + closing lines as edges, decayed like results | 0.5534 | 0.5578 | 0.5647 | 0.6030 |
| I-4 | + drift-aware line edges (production) | 0.5471 | 0.5490 | 0.5563 | 0.5915 |
| I-5 | + surface layer (not in production) | 0.5463 | 0.5478 | 0.5552 | 0.5901 |

**I-1 → I-2 (hierarchy).** Splitting each entry tier by "first match was in qualifying" took the
2023 log loss from 0.55114 to 0.54811 with line edges in the model (run E), and letting ITF
entrants spread more widely around their group mean (τ_p,low = 2.5 against 1.2) took it to
0.54708. **P-01, fitted group means** (skill in logits, `reports/final_state.json`, as of
2026-12-17; men / women): ITF15 main draw −0.28 / −0.50; ITF15 qualifying −2.25 / −2.57;
ITF25–50 main draw −0.45 / −0.59; ITF25–50 qualifying −2.40 / −2.09; Challenger main draw
+1.12 / +0.86; Challenger qualifying −0.70 / −0.91; Tour main draw +2.48 / +3.15; Tour
qualifying +1.93 / +1.88. A player first seen in ITF qualifying starts two logits below one
first seen in an ITF main draw (a 12% chance in a match between them), which one global
prior cannot express. Face validity: the top of the men's list is Alcaraz, Zverev, Djokovic,
Fritz, Medvedev; women's Sabalenka, Swiatek, Rybakina, Gauff, Pegula.

**I-3 (closing lines with plain decay) made things worse.** Treating a year-old closing line as a
precise measurement overrides what the player has done since. Within that family the best noise
level was the largest tried (σ_m = 0.7, 2023 log loss 0.55739 against 0.55683 with no line edges
at the same settings), i.e. the model was asking not to use them.

**I-4 (drift-aware line edges) is the main modelling result.** A line is a precise measurement of
the gap *on its day*; its variance as a measurement of today's gap is σ_m² + q_m·age. Tuned:
σ_m = 0.15, q_m = 0.015 per day. A one-day-old close then carries precision 27, a 30-day-old one
2.1, a year-old one 0.18 (times the general age weight), against at most 0.25 for a result.
2023 log loss 0.55114 before the hierarchy changes; on matches with a Pinnacle open 0.6167
against 0.6257 for results only and 0.6059 for the open itself.

**I-5 (surface layer) helps a little and costs a lot.** Player × surface nodes (τ_s = 0.25) lower
the hold-out log loss by 0.0011 (0.0026 at tour level in 2023) but quadruple the node count and
take the daily variance factorisation from about 0.5 s to about 2.3 s per tour-day (4.5 s with
the solves). **D-08:** production runs without it; the gain is an order of magnitude smaller than the gap to
the market, so it would not change any conclusion below. It is the first thing to add back.

**I-6 (uncertainty-integrated probability).** On the hold-out, ITF log loss 0.5415 plain, 0.5399
integrated; Challenger and tour unchanged (0.5807/0.5810, 0.6049/0.6050). ITF calibration slope
0.935 plain (overconfident), 1.064 integrated (slightly underconfident).

## 6. Hyperparameters and their sensitivities

Every row is a full walk-forward run scored on 2023 (`docs/TUNING_RUNS.md` has all 64 runs).

**P-02. Chosen:** H = 480 days, τ_p = 1.2, τ_p,low = 2.5, τ_g = 3 (fixed), σ_m = 0.15,
q_m = 0.015/day, window 1,095 days, no surface layer, one Newton step per day.

| | What was varied | Result (2023 log loss, all matches unless stated) |
|---|---|---|
| X-03 | Result half-life, results only (τ_p 1.2): 120 / 240 / 480 | 0.59004 / 0.57351 / 0.56671 |
| X-04 | Same at τ_p 1.8: 480 / 720 / 1000 | 0.55683 / 0.55675 / 0.55699 (flat beyond 480) |
| X-05 | Half-life with line edges: 240 / 480 / 1000 | 0.55461 / 0.55114 / 0.55022; on matches with odds 0.61589 / 0.61666 / 0.61763. The two sets pull opposite ways; 480 kept |
| X-06 | Player spread τ_p, one value: 0.7 / 1.2 / 1.8 / 2.5 | 0.59174 / 0.56671 / 0.55683 / 0.55488 (results only, H 480) |
| X-07 | τ_p,low: 2.5 / 3.5 (τ_p 1.2) | 0.54708 / 0.56204. At 3.5 the calibration slope falls to 0.745: players with one or two matches get extreme ratings |
| X-08 | τ_p,low 2.5 / 4.0 with the integrated probability (every 5th day) | 0.54375 / 0.57176. Integrating the variance does not rescue a prior that is too weak |
| X-09 | Line noise σ_m with plain decay: 0.2 / 0.4 / 0.7 (H 480) | 0.56381 / 0.56047 / 0.55739 |
| X-10 | Drift q_m (σ_m 0.15): 0.0005 / 0.002 / 0.006 / 0.015 / 0.04 | 0.55667 / 0.55314 / 0.55150 / 0.55114 / 0.55166 |
| X-11 | σ_m with drift: 0.08 / 0.15 / 0.3 | 0.55116 / 0.55114 (q 0.015); 0.55199 at 0.3 (q 0.006). Flat below 0.15 |
| X-12 | Drift growing as age^0.5 or age^0.3 instead of linearly | best 0.55236; linear kept |
| X-13 | Opening line used as an edge when a match has no close (σ_o 0.3) | 0.55121 against 0.55114: no gain, not used |
| X-14 | Qualifying split of entry groups off / on | 0.55114 / 0.54811 |
| X-15 | Surface layer τ_s 0 / 0.25 / 0.5 | 0.54708 / 0.54626 / 0.54628 |
| X-16 | Integrated against plain probability, every 5th day of 2023 | all matches 0.54375 against 0.54270; matches with odds 0.61573 against 0.61638 |

**B-01.** The first integrated-probability test scored days with index divisible by 7. Day 0 is a
Friday, so it scored only Fridays (late rounds, no newcomers; 6,020 matches) and understated the
effect. Re-run on every 5th day (18,237 matches); the Friday runs stay in the log, marked.

## 7. Computation

**D-09.** Point estimates by Jacobi-preconditioned conjugate gradient on the assembled Laplacian
(men: 14,372 nodes without the surface layer; one Newton step 0.03 s). Variances need a
factorisation. scipy's SuperLU took 5.2 s per day; **PARDISO** (pypardiso) 0.5 s plus about 3 ms
per match. QDLDL 6.0 s. scikit-sparse would not build here. The full run with daily variances,
2023-01-01 to 2026-12-17: men 1,374 match-days in 56 minutes, women 1,372 in 26, on two cores.

**B-02.** Each PARDISO factorisation kept its memory; the first full run grew to 7 GB, the kernel
killed a worker and the run hung without an error. Fixed by freeing the previous factorisation
before each new one (`Engine.factorize`); memory is now flat at about 550 MB. The run was
restarted from scratch, one process per tour.

**B-03.** Re-using a fill-reducing ordering with SuperLU's natural ordering never finished
(10 minutes, killed). Dropped in favour of PARDISO.

**D-10. Verification of the information set** (`tests/test_no_lookahead.py`): hiding every match
after day D and blanking day D's own results and odds leaves day D's predictions and variances
unchanged (largest difference 4e-7 in the logit, 1e-7 in the variance; women 2026-09-15, 106
matches; men 2026-06-10, 223 matches).

## 8. Against Pinnacle (`scripts/evaluate.py`, `reports/eval.json`)

Hold-out 2025–26, 166,454 predicted matches with results.

* **Log loss where Pinnacle has a line (93,519 matches):** model 0.5911, Pinnacle open 0.5752,
  close 0.5732 (on its 90,592). By level, model against open: ITF 0.5789 / 0.5615, Challenger
  0.6028 / 0.5883, tour 0.6092 / 0.5956. The model is 0.014–0.017 worse than the opening line
  everywhere.
* **Blend weights** (result on open logit and model logit, fitted on 2023–24, scored on 2025–26):
  ITF 0.873 on the open and 0.064 ± 0.032 on the model; Challenger 0.844 and 0.102 ± 0.049; tour
  1.015 and −0.033 ± 0.056. The blend's log loss is within 0.001 of the open's at every level.
* **Line movement:** the close moves toward the model by 7.7% ± 0.3% of the model-open gap at ITF,
  6.1% ± 0.4% at Challenger, 2.8% ± 0.5% at tour level. Real, and far too small to pay the margin.
* **Betting the model at Pinnacle's opening odds:** −8.6% on 62,786 bets (95% interval −9.8 to
  −7.5), with closing-line value −9.0%. Worse at higher thresholds (−10.1% at EV > 8%): where the
  model disagrees most with Pinnacle, the model is wrong.
* **X-17, by effective-resistance quintile** (matches with an open): the model's gap to the open
  grows from 0.008 in the best-connected fifth to 0.033 in the worst, and the mean distance from
  the open (logit) from 0.23 to 0.56. The variance is tracking real ignorance.
* **X-18, blend weight by variance tercile:** the model's weight does not change with the variance
  (ITF 0.058 / 0.061 / 0.063). Pinnacle is not weaker where the graph is thin.

**Conclusion D-11:** wherever a Pinnacle line exists, use the line. The model is not a way to bet
against a sharp book, at any level.

## 9. Against Kalshi (`scripts/kalshi_link.py`, `scripts/bt_exchange.py kalshi`)

**D-12. Linking.** 69,307 finalized match-winner events; 56,534 linked to a match by both
surnames and first initials and a Kalshi close between 6 h before and 36 h after the recorded
start. Kalshi's settlement agrees with the Valuebetennis winner on 100.0% of linked ITF and
Challenger events and 99.8–99.9% of tour events. 0.4–0.9% settled at a fair value (no play) and
are excluded. **L-01:** in May 2026 the Valuebetennis file holds only 1,837 ITF matches (about
7,000 in neighbouring months) and only 23% of Kalshi's May ITF events link; the model also went
into June without most of May's results.

**D-13. Reading trades.** No quote history exists for ITF, so the test uses trades. Each
pre-match one-minute bar is split into contracts bought by yes-takers and by no-takers, and read
as "a taker backed player X at price P". Pre-match means at least 15 minutes before the recorded
start (5 minutes is the floor in the saved file) and at most 36 hours. 3,816,633 such rows on
48,620 events. With a model price and a settlement: 48,394 events (ITF 29,828, Challenger 12,688,
tour 5,878), late January to 17 December 2026 (ITF from April).

**D-14. Two strategies, one bet per match and side.**
*Taker:* do what the taker did when the model's probability exceeds price + fee + 1 cent by the
threshold. *Maker:* be the resting order the taker hit (back the opponent at 1 − P) when the
model likes the opponent by the threshold. Per match-side the bet is the contract-weighted
average of qualifying bars with at most 100 contracts per bar and 500 in total.

**A-07. Fees.** Kalshi taker 0.07·p·(1−p) per contract (rounding up to the cent not modelled);
maker nothing on ITF and Challenger, 0.0175·p·(1−p) on tour events (from the series records).

**A-08. Maker fills.** The maker test assumes we would have had the fill that the actual resting
order got. That needs queue priority at that price, or quoting a tick better. Bars with takers on
both sides are priced at the bar VWAP, which understates what a yes-taker paid (so the taker test
gets 1 cent of slippage by default) and understates what the maker received (conservative).

**A-09. Timing.** The model prices day D from matches dated up to D−1; a market for a later round
cannot be listed before both previous-round matches are over, so the two players' own latest
results are public before any trade. The strict variant uses only trades after 00:00 UTC of day
D, when every match the model used started at least three hours earlier.

### Results

**Information share** (slope of result − price on model − price, one row per match; 0 means the
price already contains what the model knows):

| Segment | Matches | Share ± se |
|---|---:|---:|
| ITF, all | 27,678 | +0.096 ± 0.024 |
| ITF, with a Pinnacle line | 19,824 | −0.009 ± 0.032 |
| **ITF, no Pinnacle line** | 7,854 | **+0.205 ± 0.034** |
| Challenger, all | 12,362 | −0.079 ± 0.050 |
| Challenger, with a Pinnacle line | 11,542 | −0.145 ± 0.053 |
| Challenger, no Pinnacle line | 820 | +0.345 ± 0.138 |
| Tour | 5,799 | +0.041 ± 0.071 |

Kalshi's pre-match price is as good as the Pinnacle close on the same matches (log loss ITF
0.5326 against 0.5322; Challenger 0.5727 / 0.5728; tour 0.5903 / 0.5907) and better than the
model everywhere (ITF 0.5216 against 0.5447).

**Returns, ITF, April–December 2026** (95% bootstrap intervals over matches):

| Minimum edge | Maker: bets | return | interval | Taker: bets | return | interval |
|---:|---:|---:|---|---:|---:|---|
| 0c | 33,839 | +2.4% | +1.1 to +3.6 | 22,678 | −3.2% | −4.8 to −1.5 |
| 6c | 18,881 | +4.6% | +2.6 to +6.7 | 10,554 | +1.1% | −1.7 to +3.8 |
| 10c | 12,049 | +8.2% | +5.2 to +11.3 | 6,447 | +6.1% | +2.3 to +10.0 |
| 15c | 7,126 | +13.6% | +9.1 to +17.7 | 3,835 | +11.9% | +6.8 to +17.3 |

**X-19, baselines.** Every ITF pre-match trade with no model: makers +0.6% (−0.3 to +1.5), takers
−3.1%. Maker return by what the model thought of the maker's side: against by 6c or more −3.1%,
against by 0–6c +0.9%, for by 0–6c +1.5%, for by 6c or more +4.6%. The ordering is monotone, so
the return comes from the model's selection, not from being a maker.

**X-20, sensitivities at 6c (ITF maker / taker).** Strict information cut-off +4.5% / −0.2%.
Trades 15–60 minutes before the start +6.4% / −1.5%; 1–6 hours +2.9% / −2.6%; 6–36 hours
+4.8% / +6.0%; only trades at least an hour before +3.6% / +1.3%. Bars with takers on one side
only +4.3% / +0.0%. Men +4.9% / +2.0%; women +4.2% / +0.3%. Plain probability instead of
integrated +4.8% / +2.1%. Variance below the median +3.2% / −1.7%, above +6.6% / +4.1%. Maker
price 1 cent worse than the print +2.9%, 2 cents worse +1.4% (−0.9 to +3.8). Taker slippage 0 /
2 / 3 cents: +2.7% / −0.3% / −1.1%. With a Pinnacle line +3.1% / −1.3%; without +8.2% / +5.9%.
Matches with no recorded start time (trades at least 4.5 h before Kalshi's close) +17.9% / +24.9%
on 1,381 / 688 bets; not in any headline because the start is a guess.

**X-21, is it favourite-longshot bias?** Adding (price − 0.5) to the regression raises the
model's share on no-line ITF matches from 0.205 to 0.290 ± 0.035. Kalshi's no-line ITF prices do
underprice favourites (coefficient 0.132 ± 0.013), but that is a separate effect; the model's
information is not a proxy for it. By price paid, the model's 6c maker selection beats the
all-trades maker return in every price band (`reports/RESULTS.md` section 4).

**X-22, where in the graph (ITF, no line).** Both players in the same Louvain community: share
+0.255 ± 0.064; different communities +0.320 ± 0.055; a player not in the graph at the snapshot
−0.004 ± 0.053. By effective-resistance tercile: low +0.204, middle +0.388, high +0.131. When the
less-known player has fewer than two weighted matches the share is −0.047 ± 0.056; above eight,
+0.328 ± 0.051. The model knows something the price does not about players it has data on,
including across circuits; about newcomers it knows nothing, and its variance says so.

**X-23, the edge faded.** Information share by month, ITF matches with no Pinnacle line: June
+0.51, July +0.33, August +0.15, September +0.31, October 0.00, November −0.08, December −0.05
(standard errors 0.08–0.12). All ITF: April +0.47, May +0.23, June +0.24, July +0.15, then
−0.04, +0.24, −0.03, −0.07, −0.14. Over the same months the median ITF match went from 5,300
contracts traded (April) to 143,000 (July) and 182,000 (December). The 6c maker rule on no-line
matches returned +21% in June, +14% in July, +12% in August, +15% in September, +6% in October
(−3 to +14), −4% in November, +3% in December; October–December combined is about +1% on $188,000
staked. Pinnacle coverage in the data did not change over those months (33–51% of ITF rows), so
this is the market, not the data.

**Candidate rule: ITF matches with no Pinnacle line, resting orders.** Whole period: 6c threshold
+8.2% (+4.5 to +11.6) on 6,477 bets and $391,000 staked; 10c +11.4%; 15c +16.0%. Taking at 6c
+5.9% (+1.4 to +10.4). Makers on those matches with no model: +0.2%.

**Challenger and tour on Kalshi.** No edge. Following the model as a taker at Challenger level
loses 7–9% at every threshold up to 10c; the maker test is flat (−0.3% at 6c). The tour maker numbers at high
thresholds (+4.2% at 6c, interval +0.2 to +8.1) come with an information share of +0.04 ± 0.07
and are not treated as a finding.

## 10. Against Novig (`scripts/novig_link.py`, `scripts/bt_exchange.py novig`)

6,271 settled moneyline markets, 5,827 linked (Challenger 3,647, tour 2,180; Novig lists no ITF),
321,027 pre-match taker trades, $30.0 million staked, 4 August to 17 December 2026. No fees
before the start. Settlement agrees with Valuebetennis on 99.9%.

Information share: Challenger −0.078 ± 0.098, tour −0.029 ± 0.129. Novig's price matches the
Pinnacle close (Challenger 0.5721 against 0.5716; tour 0.5907 / 0.5909). Following the model
loses: Challenger taker −11.9% at 6c, maker −6.9%. The trades the model argued *against* made
money for makers (+7.7%, +1.5 to +13.4). No edge, and the model's large disagreements with
Novig are mistakes.

## 11. What the graph layer did and did not do

* **Did:** the hierarchy and the line edges are both graph constructions and account for the
  whole improvement over Elo (0.5761 to 0.5563 on the hold-out). Effective resistance correctly
  ranks matches by how wrong the model is likely to be (X-17) and identifies the segment where it
  has nothing to offer (newcomers, X-22).
* **Did not:** make the market less efficient where the graph is thin. Pinnacle's advantage over
  the model is the same share at every variance level (X-18), and on Kalshi the model's
  information sat in the middle of the variance range, on players with history.
* **Community structure** (`reports/graph_stats.json`): about 6,000 men and 4,300 women active in
  a year; one giant component holds 98–100% of them; 20–24% of players have a single opponent;
  about 1,450 (men) and 950 (women) bridge edges; Louvain finds 6–37 communities with modularity
  0.45–0.47, recognisable as circuits (Monastir/Heraklion/Sintra; Antalya/Santa Margherita di
  Pula; Sharm El Sheikh/Hurghada; China/Australia; US college towns). 60–68% of matches are
  inside a community. Cross-community matches were not harder for the market than within-community ones.

## 12. Limitations

* **L-02.** "No Pinnacle line" means none in the Valuebetennis file. Other books price nearly
  every ITF match, and from October the Kalshi price behaves as if its makers use one.
* **L-03.** The exchange tests are trade-based. They cannot see how much size rested at a price,
  only what traded; the maker test assumes our order would have been the one filled.
* **L-04.** Day-level information. The model cannot use a result from earlier the same day.
* **L-05.** No ages, no trajectory term, no injury or withdrawal information, no surface layer in
  production, no doubles.
* **L-06.** Hyperparameters were tuned on pooled log loss in 2023, never on betting returns; the
  thresholds in the exchange tests were not tuned at all (the whole curve is reported).
* **L-07.** The Kalshi ITF sample is nine months, and the last three look different from the
  first six.

## 13. Bottom line and what I would do next

1. Against any sharp line (Pinnacle, Novig, Kalshi Challenger and tour) the model loses. Do not
   bet it there.
2. On Kalshi ITF matches without a Pinnacle line the model carried about a fifth to a third of
   the truth the price was missing from April to September 2026, and resting orders placed on
   its disagreements made 8% on stake over the whole period. From October that information share
   is zero and the return is about +1%. I would not put real money on it now.
3. Worth doing: (a) paper-trade a daily board on no-line ITF matches and track the monthly
   information share, which is the number that says whether the edge is back; (b) point the same
   engine at the next thin listing while it is thin (the pattern here is that the first months of
   a market with no sharp reference are beatable by a results graph); (c) add the surface layer
   and an age/trajectory term before any live use.
