# Doubles board

`latest.md` is the board from the last run; `latest.csv` has every field; `history/` keeps one CSV per run.
The paper record is in [`../paper/summary.md`](../paper/summary.md) (`orders.csv` has every paper order, `sightings.csv`
the price and model probability the first time each match was seen).

**Run it:** Actions → doubles-board → Run workflow. (Or change `jobs/board.trigger` and push.) It takes a few minutes,
needs no keys, has no schedule, and never places an order.

**What a run does**

1. Downloads this year's and last year's singles results from Valuebetennis and fits the singles model on them.
2. Pulls Kalshi's ITF and Challenger doubles markets. Settled matches are the model's doubles history; active ones are priced.
3. Writes the board: model probability with its band, Kalshi's best bid and ask for each pair, the most to bid as a
   resting order (model minus 6 cents), and "take now" where the ask plus the taker fee is 6 cents or more under the model.
4. Logs paper orders and grades the ones whose match has settled.

**Paper rules** (the backtest's conventions, `docs/LOG.md` part 3)

* One taker order per match and side, at the best ask, when the edge after the fee is at least 6 cents.
* One maker order per match and side: a resting bid at the model's probability minus 6 cents, logged the first time the
  match is seen. It counts as filled only if, after it was logged, a taker sold that side at or below the bid.
* Kalshi gives no start time for doubles. An order counts only if it was logged at least 2.5 hours before the market
  closed; later ones are discarded when graded. The board lists matches Kalshi expects to finish within 6 hours
  separately as "may have started".

**The number to watch** is the information share in `paper/summary.md`: the backtest had +0.49 ± 0.04. If it falls
toward zero, as it did for ITF singles, the edge has gone.

The board is most useful run in the US evening or early morning, when the next day's ITF matches have been listed
(Kalshi lists a doubles match a median 18 hours before it ends) and well before they start.
