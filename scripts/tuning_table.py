"""Turn logs/runs.jsonl (one record per walk-forward run) into docs/TUNING_RUNS.md."""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
KEYS = ["half_life", "tau_p", "tau_p_low", "qual_groups", "tau_s", "sigma_m", "q_m", "alpha_m", "sigma_o", "newton"]


def main():
    rows = [json.loads(x) for x in open(ROOT / "logs" / "runs.jsonl")]
    out = ["# Every model run", "",
           "One line per walk-forward run, in the order they were made (`logs/runs.jsonl` has the full records).",
           "Log loss is on match results; lower is better. \"Open set\" = matches with a Pinnacle opening line.",
           "Runs scored with `integrated` use the effective-resistance variance in the probability; when only every",
           "5th or 7th day was scored the row says so, and its numbers are not comparable with full-year rows.", "",
           "| # | Run | Scored | Note | " + " | ".join(KEYS) + " | LL all | LL model, open set | LL open | LL model, close set | LL close | LL integrated (same rows: plain) | sec |",
           "|" + "---|" * (len(KEYS) + 11)]
    for i, r in enumerate(rows, 1):
        c = r["cfg"]
        a = r["plain"]["all"]
        integ = ""
        if r.get("integrated"):
            integ = f"{r['integrated']['all']['ll']:.5f} ({r['plain_same_rows']['all']['ll']:.5f})"
        scored = f"{r['start']} to {r['end']}" + (f", every {r['var_every']}th day" if r.get("var") and r.get("var_every", 1) > 1 else "")
        out.append(f"| {i} | {r['name']} | {scored} | {r.get('note', '')} | " + " | ".join(str(c.get(k, "")) for k in KEYS) +
                   f" | {a['ll']:.5f} | {a.get('ll_model_o', float('nan')):.5f} | {a.get('ll_open', float('nan')):.5f} | {a.get('ll_model_c', float('nan')):.5f} | {a.get('ll_close', float('nan')):.5f} | {integ} | {r['secs']:.0f} |")
    (ROOT / "docs" / "TUNING_RUNS.md").write_text("\n".join(out) + "\n")
    print(len(rows), "runs")


if __name__ == "__main__":
    main()
