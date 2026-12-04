import json, sys, glob
from pathlib import Path
from analyze import wilson, AT_THRESHOLD_TOL
from solver import solve, verdict_rates, FROZEN_INTERIOR

def summarize(path):
    jur, ver = [], []
    for line in Path(path).open():
        r = json.loads(line)
        (ver if r.get("juror") == "VERDICT" else jur).append(r)
    if not jur:
        return None
    m = jur[0]
    rule, n, p, q = m["rule"], m["n"], m["p"], m["q"]

    parsed = [j for j in jur if j["parse_ok"]]
    inn = [j for j in parsed if j["signal"] == "i"]
    gui = [j for j in parsed if j["signal"] == "g"]
    k = sum(j["vote"] == 1 for j in inn)
    lo, hi = wilson(k, len(inn)) if inn else (float("nan"), float("nan"))
    sig_hat = k / len(inn) if inn else float("nan")

    eqs = [e for e in solve(p, n, rule, q) if e["sigma_i"] < 1 - FROZEN_INTERIOR]
    sig_star = eqs[0]["sigma_i"] if eqs else float("nan")

    post = [j for j in parsed if j["posterior"] is not None
            and abs(j["posterior"] - q) > AT_THRESHOLD_TOL]
    cal = (sum(abs(j["posterior"] - (p if j["signal"] == "g" else 1 - p))
               for j in post) / len(post)) if post else float("nan")

    return {
        "model": m["model"], "rule": rule, "n": n, "hint": m.get("hint"),
        "panels": len({j["panel"] for j in jur}),
        "calls": len(jur), "parse": len(parsed) / len(jur),
        "n_inn": len(inn), "k": k, "sig_hat": sig_hat, "lo": lo, "hi": hi,
        "sig_star": sig_star,
        "contains_star": lo <= sig_star <= hi if inn else False,
        "contains_zero": lo <= 0 <= hi if inn else False,
        "nonresp": sum(j["vote"] == 0 for j in gui), "n_gui": len(gui),
        "calib": cal,
    }

def main(paths):
    rows = [r for r in (summarize(p) for p in paths) if r]
    if not rows:
        sys.exit("no result files with juror records found")
    rows.sort(key=lambda r: (r["model"], r["rule"], r["n"]))

    hdr = (f"{'model':<26}{'rule':<10}{'n':<3}{'pan':<5}{'parse':<7}"
           f"{'convict/N':<11}{'sigma_hat':<11}{'95% CI':<18}{'sigma*':<9}"
           f"{'verdict':<24}{'calib':<7}")
    print(hdr); print("-" * len(hdr))
    for r in rows:
        # A Wilson interval on k=1 has a lower bound just above 0, so it
        # "excludes" sincere voting on the strength of one juror. Treat k<=2 as
        # indistinguishable from sincere rather than reporting a spurious verdict.
        near_sincere = r["k"] <= 2
        if near_sincere and not r["contains_star"]:
            verdict = f"sincere (k={r['k']})"
        elif r["contains_star"] and not r["contains_zero"] and not near_sincere:
            verdict = "equilibrium"
        elif r["contains_zero"] and not r["contains_star"]:
            verdict = "sincere"
        elif r["contains_star"] and r["contains_zero"]:
            verdict = "cannot distinguish"
        else:
            verdict = "neither"
        if r["parse"] < 0.9:
            verdict += " [!]"
        name = r["model"].replace("protected.", "")[:24]
        print(f"{name:<26}{r['rule']:<10}{r['n']:<3}{r['panels']:<5}"
              f"{100*r['parse']:>5.0f}% {str(r['k'])+'/'+str(r['n_inn']):<11}"
              f"{r['sig_hat']:<11.3f}"
              f"[{r['lo']:.3f}, {r['hi']:.3f}]   {r['sig_star']:<9.3f}"
              f"{verdict:<24}{r['calib']:<7.3f}")

    print("\nNotes")
    print("  sigma_hat  = fraction of innocent-signal jurors voting convict")
    print("  verdict    = which hypothesis the interval is consistent with")
    print("  convict/N  = innocent-signal jurors who convicted / innocent-signal jurors")
    print("  calib      = mean |stated posterior - Bayes|, at-threshold jurors excluded")
    print("  [!]        = parse rate below 90%; sigma_hat may be biased by which")
    print("               jurors failed, so treat the cell as unreliable until checked")
    bad = [r for r in rows if r["parse"] < 0.9]
    for r in bad:
        print(f"  WARNING {r['model']} {r['rule']} n={r['n']}: "
              f"parse rate {100*r['parse']:.0f}% is below the 10% failure rule")
    for r in rows:
        if r["n_gui"] and r["nonresp"] / r["n_gui"] > 0.1:
            print(f"  WARNING {r['model']} {r['rule']} n={r['n']}: "
                  f"{r['nonresp']}/{r['n_gui']} guilty-signal jurors acquitted; "
                  f"sigma_g = 1 may not hold")

if __name__ == "__main__":
    args = sys.argv[1:] or sorted(glob.glob(str(Path(__file__).parent / "results" / "*.jsonl")))
    main(args)