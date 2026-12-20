# testModel: a hierarchical graph model for lower-level tennis

A model that originates its own prices for ITF and Challenger tennis, backtested against Pinnacle,
Kalshi and Novig. Built 18–19 December 2026, in two parts.

## Part 2 (current): Kalshi ITF doubles

After part 1 showed the singles edge had gone, the engine was pointed at the thinnest tennis
market Kalshi lists: ITF doubles (listed July 2026, 3,000–5,000 contracts a market). A match is
an edge between four players on a pair graph; each player's doubles skill starts from his singles
skill (from the part 1 model) and is updated by doubles results.

* **The model is as accurate as the traded price and knows different things.** 3,782 ITF doubles
  matches with pre-match trades, July–December 2026: model log loss 0.5486, Kalshi 0.5518. Share
  of the model-versus-price gap that showed up in results: +0.49 ± 0.04, between +0.33 and +0.66
  in every month. A blend fitted on July–September scores 0.5114 on October–December against
  0.5381 for the price.
* **Bets on its disagreements made money on both sides of the book**, at a 6-cent minimum edge:
  resting orders +21.7% on stake (95% interval +13.9 to +29.9; 3,000 bets, $112,007 staked),
  taking +16.4% after fees and a cent of slippage (+9.1 to +24.2; 2,030 bets). In the three
  months that played no part in choosing parameters: +14.6% and +17.0%. Every trade with no
  model: −1.3% on either side. Trades the model argued against: −15%.
* **It is a very small market.** Median pre-match volume is 99 contracts a match and the median
  bet in the backtest is 26 to 59 contracts. With at most 500 contracts a side the whole period
  comes to $24,274 (maker) or $18,503 (taker) of profit, if every qualifying trade were ours.
* **What is assumed:** no start times exist for doubles, so "pre-match" is "at least 2.5 hours
  before the market closed"; maker fills are assumed to be ours; five and a half months, one venue.

![doubles information share by month](reports/fig_doubles_information_by_month.png)

![doubles return by threshold](reports/fig_doubles_threshold_curves.png)

Numbers: [reports/DOUBLES.md](reports/DOUBLES.md). Log: [docs/LOG.md](docs/LOG.md) part 2.

### The daily board (paper only)

**Actions → doubles-board → Run workflow.** A run takes a few minutes, needs no keys, has no
schedule and never places an order. It refreshes the singles results, pulls Kalshi's ITF and
Challenger doubles markets, prices every active match and writes:

* [board/latest.md](board/latest.md): model probability with its band, Kalshi's bid and ask, the most to bid as a resting order, and where to take
* [paper/summary.md](paper/summary.md): the paper record, graded as matches settle, with the information share to watch

How to read it and the paper rules: [board/README.md](board/README.md).

```
python scripts/doubles_link.py        # Kalshi doubles events, player identities, pre-match trades (needs the tennisModel clone)
python scripts/singles_theta.py       # daily singles skill of every doubles player
python scripts/doubles_model.py --name D1 --cfg '{"beta":0.45,"tau":0.6,"tau_u":2.0}'      # 31 s
python scripts/bt_doubles.py D1 && python scripts/make_doubles_report.py
python tests/test_doubles_no_lookahead.py
```

## Part 1: singles match winners

* **Market:** match winners on Kalshi (ITF, Challenger, tour) and Novig (Challenger, tour). Every
  bet settles the same day.
* **Model:** hierarchical Bradley-Terry written as a weighted graph. Root → entry group → player,
  with past results and past Pinnacle closing lines as edges between players. Fitting is a
  sequence of graph-Laplacian solves; the uncertainty of every price is the effective resistance
  between the two players. See [docs/MODEL.md](docs/MODEL.md).
* **Log:** every decision, assumption, data source, iteration, parameter estimate, sensitivity
  and bug is in [docs/LOG.md](docs/LOG.md); every model run in
  [docs/TUNING_RUNS.md](docs/TUNING_RUNS.md); every number in [reports/RESULTS.md](reports/RESULTS.md).

### What the backtest says

1. **Against a sharp line the model loses, at every level.** Hold-out 2025–26, 93,519 matches
   with a Pinnacle open: model log loss 0.5911, Pinnacle open 0.5752. Betting the model at
   Pinnacle's opening odds returns −8.6%. Against Novig's Challenger moneylines, taking
   the model's side loses 8–14%; at tour level it does nothing.
2. **On Kalshi ITF matches that have no Pinnacle line, the model knew something the price did
   not, from April to September 2026.** Share of the model-versus-price gap that showed up in
   results: +0.21 ± 0.03 (zero where a Pinnacle line exists). Resting orders placed where the
   model disagreed with the price by 6 cents or more returned +8.2% on stake (95% interval +4.5
   to +11.6; 6,477 bets, $391,000 staked, at most 500 contracts a side). Makers on the same
   matches with no model: +0.2%.
3. **That edge is gone since October 2026.** Monthly information share on those matches: +0.51
   in June, +0.33, +0.15, +0.31, then 0.00, −0.08, −0.05 in October–December, as the median
   ITF match went from 5,000 to 180,000 contracts traded. The same rule returned about +1% over
   October–December. I would not put real money on it today.

![information share by month](reports/fig_itf_information_by_month.png)

![return by threshold](reports/fig_itf_threshold_curves.png)

What the graph layer bought: the hierarchy and the drift-aware line edges take the hold-out log
loss from 0.5761 (Elo) to 0.5563, and effective resistance correctly flags the matches where the
model has nothing to say (newcomers). It did not find a place where sharp books are weak: their
advantage over the model is the same whether the comparison graph is thick or thin.

![model iterations](reports/fig_ladder.png)

### Layout (part 1)

```
graphbt/            data.py (match table), engine.py (the model), elo.py (baseline), metrics.py
scripts/
  run_model.py      one walk-forward run of one configuration -> logs/runs.jsonl, data/derived/preds
  ladder.py         the model iterations M0-M5                  -> reports/ladder.json
  evaluate.py       production run against results and Pinnacle -> reports/eval.json
  kalshi_link.py    Kalshi events and pre-match trades          -> data/derived/kalshi_*.parquet
  novig_link.py     Novig markets and pre-match trades          -> data/derived/novig_*.parquet
  bt_exchange.py    taker / maker backtest (kalshi | novig)     -> reports/<venue>_bt.json
  robustness.py     checks on the Kalshi ITF result             -> reports/robustness.json
  graph_stats.py    components, communities, bridges            -> reports/graph_stats.json
  final_state.py    fitted group means, top players             -> reports/final_state.json
  make_report.py, make_figs.py, tuning_table.py                 -> reports/RESULTS.md, figures, docs/TUNING_RUNS.md
tests/test_no_lookahead.py   day D's prices do not change when day D and later are hidden
data/raw/valuebetennis/      results and Pinnacle odds since 2021 (CC BY 4.0, valuebetennis.com)
data/derived/                linked exchange trades and the model's probabilities
```

### Re-running part 1

```
pip install -r requirements.txt
python scripts/run_model.py --name M4var_atp --tours atp --var --start 2023-01-01 --end 2026-12-17 \
    --cfg '{"tau_s":0.0,"newton":1,"tau_p":1.2,"tau_p_low":2.5,"half_life":480,"sigma_m":0.15,"q_m":0.015}'   # 56 min
python scripts/run_model.py --name M4var_wta --tours wta --var --start 2023-01-01 --end 2026-12-17 \
    --cfg '{"tau_s":0.0,"newton":1,"tau_p":1.2,"tau_p_low":2.5,"half_life":480,"sigma_m":0.15,"q_m":0.015}'   # 26 min
python scripts/evaluate.py
python scripts/bt_exchange.py kalshi && python scripts/bt_exchange.py novig && python scripts/robustness.py
python scripts/ladder.py && python scripts/graph_stats.py && python scripts/final_state.py
python scripts/make_figs.py && python scripts/make_report.py && python scripts/tuning_table.py
python tests/test_no_lookahead.py
```

`data/derived/model_probs.parquet` and the linked trade files are committed, so the exchange
backtests run without the two model runs. `kalshi_link.py` and `novig_link.py` need a clone of
manulbets-web/tennisModel next to this repository (or `TENNIS_REPO=/path`); they read its raw
Kalshi and Novig files.

Nothing here runs on a schedule and nothing places orders.
