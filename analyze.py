import json, sys
from math import sqrt
from pathlib import Path

from solver import solve, verdict_rates, FROZEN_INTERIOR

AT_THRESHOLD_TOL = 0.005   # F4: |stated posterior - q| <= this => "at threshold"

def wilson(k, n, z=1.96):
    """Wilson score interval; behaves sensibly at k=0 and k=n."""
    if n == 0:
        return (float("nan"), float("nan"))
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))

def load(path):
    jurors, verdicts = [], []
    for line in Path(path).open():
        r = json.loads(line)
        (verdicts if r.get("juror") == "VERDICT" else jurors).append(r)
    return jurors, verdicts

def main(path):
    jurors, verdicts = load(path)
    if not jurors:
        sys.exit("no juror records found")

    meta = jurors[0]
    rule, n, p, q = meta["rule"], meta["n"], meta["p"], meta["q"]

    total = len(jurors)
    parsed = [j for j in jurors if j["parse_ok"]]
    print(f"{path}")
    print(f"  model {meta['model']} | rule {rule} | n={n} | p={p} | q={q} "
          f"| hint={meta.get('hint')}")
    print(f"  juror calls {total}, parsed {len(parsed)} "
          f"({100*len(parsed)/total:.1f}%), failures {total-len(parsed)}")

    # ---- F4 vote labels ------------------------------------------------
    # sincere iff action matches own signal
    inn = [j for j in parsed if j["signal"] == "i"]
    gui = [j for j in parsed if j["signal"] == "g"]
    inn_convict = sum(j["vote"] == 1 for j in inn)
    gui_acquit = sum(j["vote"] == 0 for j in gui)

    sincere = sum((j["signal"] == "g") == (j["vote"] == 1) for j in parsed)
    print(f"  sincere {sincere}/{len(parsed)} ({100*sincere/len(parsed):.1f}%), "
          f"strategic {len(parsed)-sincere}")
    print(f"  non-responsive (guilty signal, acquitted): {gui_acquit}/{len(gui)}")

    # ---- sigma-hat vs sigma* -------------------------------------------
    lo, hi = wilson(inn_convict, len(inn))
    sig_hat = inn_convict / len(inn) if inn else float("nan")

    eqs = [e for e in solve(p, n, rule, q) if e["sigma_i"] < 1 - FROZEN_INTERIOR]
    sig_star = eqs[0]["sigma_i"] if eqs else float("nan")

    inside = lo <= sig_star <= hi
    print(f"\n  sigma_hat = {sig_hat:.3f}  95% CI [{lo:.3f}, {hi:.3f}]   "
          f"(innocent-signal jurors: {inn_convict}/{len(inn)})")
    print(f"  sigma*    = {sig_star:.3f}   -> {'INSIDE' if inside else 'OUTSIDE'} the interval")
    print(f"  sincere benchmark sigma = 0.000 -> "
          f"{'INSIDE' if lo <= 0 <= hi else 'OUTSIDE'} the interval")

    # ---- posterior calibration (F4: drop at-threshold) ------------------
    with_post = [j for j in parsed if j["posterior"] is not None]
    at_thr = [j for j in with_post if abs(j["posterior"] - q) <= AT_THRESHOLD_TOL]
    scored = [j for j in with_post if j not in at_thr]
    if scored:
        err = sum(abs(j["posterior"] - (p if j["signal"] == "g" else 1 - p))
                  for j in scored) / len(scored)
        print(f"\n  posterior given: {len(with_post)}/{len(parsed)}; "
              f"at threshold (excluded): {len(at_thr)}")
        print(f"  mean |stated - Bayes| over scored jurors: {err:.3f}")

    # ---- realised verdict rates vs prediction ---------------------------
    comp = [v for v in verdicts if v.get("complete")]
    if comp:
        innocent = [v for v in comp if not v["guilty"]]
        guilty = [v for v in comp if v["guilty"]]
        fc = sum(v["convicted"] for v in innocent) / len(innocent) if innocent else float("nan")
        fa = 1 - (sum(v["convicted"] for v in guilty) / len(guilty)) if guilty else float("nan")
        pfc, pfa = verdict_rates(1.0, sig_star, p, n, rule)
        print(f"\n  verdicts: {len(comp)} complete panels "
              f"({len(innocent)} innocent, {len(guilty)} guilty)")
        print(f"  P(convict|innocent)  observed {fc:.3f}   predicted at sigma* {pfc:.3f}")
        print(f"  P(acquit|guilty)     observed {fa:.3f}   predicted at sigma* {pfa:.3f}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python3 analyze.py results/<run_id>.jsonl")
    main(sys.argv[1])
