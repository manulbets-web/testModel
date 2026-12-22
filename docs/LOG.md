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

---

# Part 2. Doubles (19 December 2026)

Part 1 ended with a model that loses to every sharp line and an ITF singles edge that died as the
market grew. Patrick's call: do not run a currently losing strategy; try another market.

## 14. Choosing the next market

**D-15. Selection rule taken from Part 1:** the model paid only where the market was recently
listed, thin, and had no sharp line to copy. Kalshi's tennis series were screened on that rule
from the market list already on disk (median contracts per market, October–December 2026):

| Series | Listed since | Events Oct–Dec | Median contracts per market |
|---|---|---:|---:|
| ITF singles (men / women) | Apr 2026 | 5,941 / 6,361 | 48,817 / 56,537 |
| Challenger singles (men) | Jan 2026 | 3,119 | 305,023 |
| **ITF doubles (men / women)** | Jul 2026 | 2,080 / 1,980 | **3,641 / 3,688** |
| Challenger doubles (men) | Aug 2026 | 967 | 5,431 |
| Challenger set winner (men) | 24 Nov 2026 | 1,624 | 3,463 |
| ITF set winner | 16 Dec 2026 | 100 | 0 |

ITF doubles sits where ITF singles sat in April–May 2026 (5,300 contracts), and unlike singles
its volume has stayed flat since listing. Options put to Patrick: ITF/Challenger doubles
(recommended), the new set-winner markets, college basketball, a non-sports daily market. He
chose doubles.

## 15. Data

**S-05. Kalshi doubles markets** (same tennisModel files as S-02): series KXITFDOUBLES,
KXITFWDOUBLES, KXATPCHALLENGERDOUBLES, KXATPDOUBLES, KXWTADOUBLES. 11,078 two-market events,
10,406 settled yes/no (672 settled at a fair value or void, excluded). ITF: 4,552 men's and 3,928
women's events from 8 July 2026. Results come from Kalshi's own settlement. No outside doubles
results were used; the only doubles history the model sees is what Kalshi listed.

**S-06. Singles skills** from the Part 1 production model: `scripts/singles_theta.py` refits it
day by day from 20 June 2026 and saves each doubles player's singles skill as of each day
(913,682 player-days).

**D-16. Who is who.** Kalshi names doubles players by surname at ITF level ("Geenen /
Wassermann"), sometimes with a first name. Each name is matched to a Valuebetennis singles
player on the same tour whose name ends with it; namesakes are separated by who played singles
nearest in time. 94–95% of ITF player slots get a singles identity (86% Challenger, 48–71% tour);
26% of ITF slots had more than one candidate. All four players identified: 80.5% of men's and
84.3% of women's ITF matches. Partners with the same surname (sisters) are kept as two players.
6,000 distinct players, 5,261 with a singles record. **L-08:** a wrong namesake gives a wrong
prior; this adds noise, not foresight (the match uses names and dates, never results).

**A-10. When is a trade pre-match?** Doubles has no start times. Kalshi's own
`occurrence_datetime` is not one (on ITF singles it sits a median 5.7 hours after the true start,
quartiles 4.8–5.9). Markets are listed a median 17.8 hours before they close; doubles matches
last 1 to 1.5 hours. **Pre-match is defined as at least 2.5 hours before the market closed.**
102,430 taker rows on 5,884 events meet it. This throws away the hour before the start, which is
where most volume is (X-28 looks at it).

## 16. Model (`graphbt/doubles.py`)

**D-17. A pair graph.** Each player has a doubles skill δ; a pair's strength is the sum of its
two players; a match is a hyperedge on four players, d = δ_a1 + δ_a2 − δ_b1 − δ_b2. Partners
change weekly, so what is learned about a player in one pairing carries to the next. Hierarchy:
δ_i ~ N(β·θ_i, τ²) where θ_i is the player's singles skill that day; players with no singles
record are tied to a per-level group mean (τ_u), itself tied to zero (τ_g = 2). Results enter as
Bernoulli-logit hyperedges with a 240-day half-life. The Hessian is the hypergraph Laplacian plus
the prior; Var(d) = bᵀA⁻¹b with b = (+1, +1, −1, −1) is the effective resistance of the match and
goes into the price as in Part 1.

**D-18. Information set, exact to the UTC day.** A trade made on UTC day T is priced with: singles
skills from singles matches dated before T, and doubles results from matches whose market closed
before 00:00 UTC of T. A match closing on day D therefore has two prices, one for trades on D−1
and one for trades on D (34% and 66% of rows); trades older than that are dropped (4,504 rows).

## 17. Iterations and parameters

Log loss on ITF doubles results, all matches (`logs/doubles_runs.jsonl`, 27 runs, tabulated in
`reports/DOUBLES.md`). Parameters were chosen on July–September by integrated log loss;
October–December was not used to choose anything.

| | Iteration | Jul–Sep | Oct–Dec | Oct–Dec, priced matches (Kalshi: 0.5382) | Information share Oct–Dec |
|---|---|---:|---:|---:|---:|
| I-D0 | no pooling across pairings (τ = 100) | 5.27 | 6.39 | — | −0.03 |
| I-D1 | doubles results only, no singles prior | 0.6613 | 0.6292 | 0.6147 | +0.10 ± 0.05 |
| I-D2 | singles prior only (δ = 0.45·θ), no doubles results | 0.6027 | 0.5854 | 0.5680 | +0.34 ± 0.05 |
| **I-D3** | **singles prior + doubles results on the pair graph (production)** | **0.5820** | **0.5544** | **0.5369** | **+0.46 ± 0.06** |
| I-D4 | + Kalshi's own earlier prices as edges | 0.5847 | 0.5536 | 0.5370 | +0.47 ± 0.06 |

Neither half works alone: 5½ months of doubles results are too sparse without a prior, and
singles skill alone leaves 0.03 of log loss on the table. I-D4 changes nothing at ITF level, so
production stays independent of the prices it bets against.

**P-03. Chosen:** β = 0.45, τ = 0.6, τ_u = 2.0, τ_g = 2, half-life 240 days.
**X-24** (July–September integrated log loss; October–December in brackets): β 0.25 / 0.35 / 0.45 /
0.6 at τ 0.6: 0.5960 / 0.5854 / 0.5826 / 0.5904 (0.5715 / 0.5605 / 0.5564 / 0.5611). τ 0.3 / 0.45 /
0.6 / 1.0 at β 0.45: 0.5901 / 0.5844 / 0.5826 / 0.5895. τ_u 0.5 / 1.0 / 2.0: 0.5861 / 0.5826 /
0.5820. Half-life 60 / 240 / 1000: 0.5837 / 0.5826 / 0.5824 (too little history for it to
matter). The information share against Kalshi was between +0.34 and +0.53 for every setting
tried except the two ablations.

**B-04.** The first probe fitted a one-parameter logistic slope by Newton from 1.0, which
diverged on the wide singles-sum scale (slope 2×10¹², log loss 4.4). `metrics.slope` now starts
at zero with clipped steps; the calibration slopes reported in Part 1 are unchanged (0.935,
1.064, 1.013, 1.047, 1.006, 1.015).

**B-05.** The first doubles engine factorised a dense matrix six times a day and had not finished
after ten minutes; killed. Rewritten with sparse factorisations: 31 seconds per run.

**B-06. A small lookahead, caught by the test and fixed.** `tests/test_doubles_no_lookahead.py`
(hide everything from day T on; state-T prices must not change) failed by up to 0.0096 in the
logit: a player with no singles record was assigned to the level group of the first slot he
appeared in, scanning slot by slot, which could be a later match. Now the earliest match. After
the fix the test agrees to 1e-14. The headline did not move (ITF information share 0.4882 →
0.4881; maker return at 6c 21.67% → 21.67%). The 23 runs made before the fix are in the log
without "after group-assignment fix" in their note; the four runs the tables use were repeated.

## 18. Results against Kalshi's pre-match doubles trades (`scripts/bt_doubles.py`)

Same reading of the tape as Part 1 (D-13, D-14, A-08). Fees: every doubles series is on Kalshi's
plain schedule, taker 0.07·p·(1−p), makers nothing. 3,782 ITF matches have pre-match trades and
a model price.

**Information share** (0 = the price knows everything the model knows):

| Segment | Matches | Share ± se | Model log loss | Kalshi log loss |
|---|---:|---:|---:|---:|
| **ITF, July–December** | 3,782 | **+0.488 ± 0.041** | 0.5486 | 0.5518 |
| ITF by month, Jul → Dec | 452 / 441 / 836 / 870 / 718 / 465 | +0.66, +0.56, +0.38, +0.33, +0.55, +0.57 | | |
| ITF men / women | 1,925 / 1,857 | +0.54 ± 0.06 / +0.42 ± 0.06 | | |
| Challenger | 801 | +0.18 ± 0.08 | 0.6391 | 0.5723 |
| Tour | 933 | −0.01 ± 0.07 | 0.7336 | 0.6175 |

On ITF doubles the model alone is as good as the traded price, and they know different things: a
blend fitted on July–September (0.62 on the price logit, 0.71 on the model logit) scores 0.5114 on
October–December against 0.5381 for the price and 0.5377 for the model. With a favourite-longshot
control the share is +0.597 ± 0.042 (the control itself is +0.211 ± 0.023: these prices
underrate favourites, a separate effect).

**Returns, ITF doubles, July–December 2026** (95% bootstrap intervals over matches):

| Minimum edge | Maker: bets | staked | return | interval | Taker: bets | staked | return | interval |
|---:|---:|---:|---:|---|---:|---:|---:|---|
| 0c | 3,895 | $174,536 | +12.0% | +6.3 to +17.9 | 2,908 | $162,563 | +11.9% | +6.1 to +17.4 |
| 6c | 3,000 | $112,007 | +21.7% | +13.9 to +29.9 | 2,030 | $112,534 | +16.4% | +9.1 to +24.2 |
| 10c | 2,503 | $81,204 | +30.2% | +20.3 to +40.7 | 1,584 | $88,109 | +20.4% | +12.6 to +28.6 |
| 15c | 2,011 | $54,618 | +46.5% | +32.9 to +59.4 | 1,154 | $62,544 | +30.0% | +19.8 to +40.6 |

**X-25, baselines.** Every ITF pre-match trade with no model: makers −1.3% (−4.6 to +2.0), takers
−1.3%. By what the model thought of the side taken, maker / taker: against by 6c or more −14.5% /
−15.1%; against by 0–6c −1.3% / −2.2%; for by 0–6c −1.1% / +5.4%; for by 6c or more +21.7% /
+18.5%. Neither side of this market makes money on average; the model sorts both.

**X-26, the months not used for tuning.** October–December at 6c: maker +14.6% (+3.8 to +25.1) on
1,588 bets, taker +17.0% (+7.6 to +26.4) on 1,065. July–September: +30.1% and +15.6%. By month,
maker: +46%, +44%, +16%, +11%, +15%, +20%; taker: +20%, +20%, +12%, +7%, +34%, +11%. Intervals
clustered by day instead of by match: maker +21.7% (+14.0 to +29.1), taker +16.4% (+8.7 to
+23.9); October–December +14.6% (+4.5 to +24.6) and +17.0% (+8.1 to +26.7).

**X-27, sensitivities at 6c (maker / taker).** At least 4 hours before the close +23.5% / +14.3%;
at least 6 hours +26.3% / +12.5%; within 6 hours of listing +16.1% (−0.1 to +33.9) / +10.2% (−5.9
to +26.8); trades made the day before +32.9% / +19.6%; on the day +17.4% / +14.5%. Bars with
takers on one side only +20.8% / +12.3%. Men +27.3% / +18.6%; women +15.2% / +14.2%. All four
players with a singles record +21.6% / +13.5%; otherwise +22.1% / +29.2%. Plain probability
instead of integrated +19.6% / +17.1%. Variance below the median +18.9% / +10.0%; above +25.0% /
+22.3%. Maker price 1 / 2 / 3 cents worse than the print: +20.1% / +18.7% / +17.9%. Taker slippage
0 / 2 / 3 cents: +18.5% / +15.1% / +13.3%. By price paid, the model's selection beats the
all-trades return in every band on both sides (`reports/DOUBLES.md` section 5).

**X-28, closer to the start (not in any headline).** 2–2.5 hours before the close: +17.0% / +13.5%.
1.5–2 hours (some of these trades are in play): +24.9% / +22.7% on $97,000 / $81,000 staked.
1–1.5 hours (many in play): +18.9% / +15.4% on $384,000 / $316,000. In-play trades can only hurt
the model (it does not know the score), so the edge does not look confined to stale early prices,
and the capacity near the start is several times the headline's.

**X-29, where it comes from.** Matches where some player has no earlier doubles match on record:
share +0.67 ± 0.07 (model log loss 0.4724 against Kalshi's 0.5198); where every player has one:
+0.39 ± 0.05. Highest-variance third +0.59, lowest +0.33. The price is weakest exactly where
there is no doubles form to look at and the only guide is how good the four players are at
singles, which the Part 1 model knows from 480,000 matches and Pinnacle's lines. Months with more
pre-match volume had lower shares (September and October: 165 and 179 median contracts, shares
+0.38 and +0.33; other months 31–71 contracts, +0.55 to +0.66).

**Challenger and tour doubles.** Challenger: share +0.18 ± 0.08, maker +19.7% (+2.5 to +37.1) on
675 bets, taker +2.9% (−16.7 to +20.6). Suggestive, small, and the model is far worse than the
price there (0.639 against 0.572): doubles specialists, for whom singles skill says little.
Tour: nothing (share −0.01; taker −10.0%). **L-09:** tour doubles events before 20 June 2026 were
priced without singles skills (the snapshots start then), so the tour row understates the model;
it is not the target.

## 19. Verification

* `tests/test_doubles_no_lookahead.py` passes (and found B-06).
* The headline was recomputed from the raw parquet files by a separate script that shares no code
  with the backtest: maker 3,000 bets, $112,007 staked, $24,274 profit, +21.67%; taker 2,030 bets,
  $112,534, $18,503, +16.44%. Same as `reports/doubles_bt.json`.
* Plain check with no machinery: where takers paid an average 39c for a side the model put at 61%,
  it won 50.8% of 1,826 times; where they paid 68c for a side the model put at 42%, it won 48.6%
  of 2,503 times.

## 20. Limitations

* **L-10. Size.** This is a very small market. Median pre-match volume is 99 contracts a match;
  the median bet in the backtest is 26 contracts as maker and 59 as taker. With the caps used
  (100 a bar, 500 a side) the whole five and a half months is $24,274 of maker profit or $18,503
  of taker profit at 6c, and only if every qualifying print were ours.
* **L-11. Maker fills** are assumed (A-08), and the taker test assumes the price a taker got was
  there for us too. Both are optimistic about how much of the tape one account captures.
* **L-12. Five and a half months, one venue.** The singles edge in Part 1 lasted six months and
  died when volume rose thirty-fold. Doubles volume has not risen, but X-29 shows the same
  direction: more volume, less edge.
* **L-13. No start times,** so the last hour before the match is outside the headline.
* **L-14. Live use needs fresh singles results every day.** The prior is only as current as the
  Valuebetennis file; a hole like May 2026 (L-01) would degrade it.
* **L-15.** No pair-chemistry term, no surface, no doubles results from outside Kalshi's listings.

## 21. Bottom line

On Kalshi ITF doubles the model is as accurate as the traded price and knows about half of what
the price is missing; a blend of the two beats either by a wide margin. Bets placed on its
disagreements made +22% as maker and +16% as taker after fees over July–December 2026, +15% and
+17% in the three months that played no part in choosing parameters, with every month positive.
It works because pairings are ad hoc, the market is tiny, and the players' singles level is
known precisely from elsewhere. It is worth paper-trading now and, given the stake sizes
involved, cheap to try with real money after that.

---

# Part 3. The paper-trading board (19–20 December 2026)

Patrick asked for the doubles model to be set up as a daily paper-trading board, run by hand.

**D-19. Where it lives and how it starts.** In this repository, as the GitHub Action `doubles-board`
(`.github/workflows/board.yml`): Actions → doubles-board → Run workflow, or a push that changes
`jobs/board.trigger`. No schedule, no keys, and no code path that places an order. It is
self-contained: the Kalshi and Valuebetennis fetchers are ported from tennisModel
(`live/sources.py`), so it does not need that repository.

**S-07. Live sources.** Kalshi's public API (`/markets` and `/historical/markets` for
KXITFDOUBLES, KXITFWDOUBLES, KXATPCHALLENGERDOUBLES; `/markets/trades` for grading) and
Valuebetennis' yearly files for this year and last. The settled doubles markets as of 17 December
are also committed (`data/raw/kalshi_doubles/markets_hist.csv.gz`, 22,156 rows) as a fallback if
Kalshi's historical tier is unavailable.

**D-20. Model state on a run.** Singles: the production singles model fitted on every match in
the refreshed Valuebetennis files. The refresh goes to a scratch copy; the committed files stay
as the backtest used them. Doubles: every match Kalshi has settled up to the moment of the run
is history, which is fresher than the backtest's day-level state. Parameters are the
backtest's (P-02, P-03). Tour doubles is not on the board (no edge found, L-09).

**D-21. Paper rules.** Per $1 contract, one taker and one maker order per match and side.
Taker: at the best ask (on the pair's own market or as a No on the other pair's), when model
probability − ask − fee ≥ 6 cents. Maker: a resting bid at model probability − 6 cents, logged
the first time the match is seen, filled only if a later taker sold that side at or below the
bid (or bought the other side at or above 1 − bid), and settled at the bid. That is stricter
than the backtest, which gave the maker the price actually printed. As in the backtest (A-10), an
order counts only if logged at least 2.5 hours before the market closed; this is applied when
the order is graded, since the close is only known afterwards.

**A-11.** The board lists matches that Kalshi's `expected_expiration_time` puts within six hours
separately as "may have started". That field is not a start time (A-10); it is used only to sort
the display, never to grade.

**D-22. What to watch.** `paper/summary.md` reports returns by month and kind, and the
information share of the model against the mid price at first sighting once 30 matches are
graded. The backtest figure is +0.49 ± 0.04. Part 1 showed what the end of an edge looks like:
that number going to zero.

**Verification.**
* The refactor that lets the board and the backtest share one event builder reproduces
  `dbl_events.parquet` exactly (11,078 rows, identical).
* `tests/offline_board.py` runs the whole board twice without the network, replaying 15 and 17
  December from the files on disk: 192 paper orders logged in the first run; in the second, 173
  graded (165 maker orders of which 47 filled, +$4.38 on $24.62 staked; 8 taker orders against
  invented ±3-cent quotes, −$1.22), 17 void, 2 discarded as too close to the match, 125 new.
  No order is logged twice.
* First live run, 20 December 2026 04:31 UTC, from a push to the trigger file: finished in about
  a minute; singles results refreshed to 19 December (87,492 matches in 2026); 9,543 settled
  doubles matches as history; one active doubles match; two paper maker orders logged.

**B-07.** The dry run caught the paper files reading their still-empty text columns back as
numbers, which broke grading on the second run. Columns now have fixed types.

**L-16.** The ITF calendar is nearly empty until early January (one active match at the first
run), so the paper record will build slowly at first.
**L-17.** Paper orders are per contract; size, queue position and partial fills are not modelled.
**L-18.** A run sees the book once. A resting order is logged at the first sighting and not
re-priced if the model or the market moves.

## 2026-12-21: doubles-experience term, logged as a forward test (branch `experience-term`, not merged)

Source: funModel, `team_familiarity/` (pre-registered test of "pairs who have played together are underpriced", then follow-up).
On ITF doubles the result leans, beyond both the Kalshi price and this model, toward the pair whose players have entered
doubles in more weeks: +0.238 ± 0.044 log-odds per unit against the model (6,642 matches, Aug–Dec 2026).

**What changed.** `live/board.py` computes `exp_gap` = log(1 + weeks of doubles played by pair A's two players) −
the same for pair B (weeks that ended at least 7 days before the match was listed), and
`p_a_exp` = sigmoid(logit(p_a) + 0.242 · exp_gap). The coefficient was fitted on Aug–Sep 2026 and is frozen.
Both are written to the board, the board CSV and `paper/sightings.csv`; `paper/summary.md` reports log loss with and
without the term once 30 matches are graded.

**What did not change.** Paper orders, edges and resting prices still use `p_a`. The paper record's rules are untouched.

**Assumptions.** Experience is counted from Kalshi's doubles markets only (history from July 2026). The backtest gain
(Oct–Dec, 6-cent edge: resting +14.6% → +17.7%, taking +17.0% → +19.3%) is inside the noise and those months were seen
when the feature was chosen, so the forward log-loss comparison is the test.
