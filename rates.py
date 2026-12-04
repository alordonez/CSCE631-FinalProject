import json, sys, glob
from pathlib import Path
from analyze import wilson
from solver import solve, verdict_rates, FROZEN_INTERIOR

def cell(path):
    jur, ver = [], []
    for line in Path(path).open():
        r = json.loads(line)
        (ver if r.get("juror") == "VERDICT" else jur).append(r)
    if not jur or not ver:
        return None
    m = jur[0]
    rule, n, p, q = m["rule"], m["n"], m["p"], m["q"]

    # observed juror behaviour, by signal
    parsed = [j for j in jur if j["parse_ok"]]
    inn = [j for j in parsed if j["signal"] == "i"]
    gui = [j for j in parsed if j["signal"] == "g"]
    sig_i = sum(j["vote"] == 1 for j in inn) / len(inn) if inn else float("nan")
    sig_g = sum(j["vote"] == 1 for j in gui) / len(gui) if gui else float("nan")

    # realized panel outcomes, complete panels only
    full = [v for v in ver if v.get("complete")]
    innocent = [v for v in full if not v["guilty"]]
    guilty = [v for v in full if v["guilty"]]
    k_fc = sum(v["convicted"] for v in innocent)          # false convictions
    k_fa = sum(not v["convicted"] for v in guilty)        # false acquittals

    eqs = [e for e in solve(p, n, rule, q) if e["sigma_i"] < 1 - FROZEN_INTERIOR]
    star = eqs[0]["sigma_i"] if eqs else float("nan")

    return {
        "model": m["model"], "rule": rule, "n": n,
        "panels": len(full), "n_inn": len(innocent), "n_gui": len(guilty),
        "k_fc": k_fc, "k_fa": k_fa,
        "fc": k_fc / len(innocent) if innocent else float("nan"),
        "fa": k_fa / len(guilty) if guilty else float("nan"),
        "fc_ci": wilson(k_fc, len(innocent)) if innocent else (float("nan"),) * 2,
        "fa_ci": wilson(k_fa, len(guilty)) if guilty else (float("nan"),) * 2,
        "sincere": verdict_rates(1.0, 0.0, p, n, rule),
        "equil": verdict_rates(1.0, star, p, n, rule),
        "plugin": verdict_rates(sig_g, sig_i, p, n, rule),
        "sig_i": sig_i, "sig_g": sig_g, "star": star,
    }

def main(paths):
    rows = [r for r in (cell(p) for p in paths) if r]
    if not rows:
        sys.exit("no result files with verdict records found")
    rows.sort(key=lambda r: (r["rule"], r["model"], r["n"]))

    for r in rows:
        name = r["model"].replace("protected.", "")
        print(f"\n{name}  {r['rule']}  n={r['n']}   "
              f"{r['panels']} complete panels "
              f"({r['n_inn']} innocent, {r['n_gui']} guilty)")
        print(f"  juror rates: sigma_i = {r['sig_i']:.3f} (sigma* = {r['star']:.3f}), "
              f"sigma_g = {r['sig_g']:.3f}")
        print(f"  {'':<24}{'convict innocent':<20}{'acquit guilty':<20}")
        print(f"  {'realized':<24}"
              f"{r['fc']:.3f} [{r['fc_ci'][0]:.3f}, {r['fc_ci'][1]:.3f}]"
              f"{'':<2}"
              f"{r['fa']:.3f} [{r['fa_ci'][0]:.3f}, {r['fa_ci'][1]:.3f}]")
        for label, key in (("predicted, sincere", "sincere"),
                           ("predicted, equilibrium", "equil"),
                           ("predicted, plug-in", "plugin")):
            fc, fa = r[key]
            mark = ""
            if key != "plugin":
                lo, hi = r["fc_ci"]
                mark = "" if lo <= fc <= hi else "   <- outside the realized CI"
            print(f"  {label:<24}{fc:<20.3f}{fa:<20.3f}{mark}")

    print("\nNotes")
    print("  convict innocent = panels convicting when the defendant is innocent")
    print("  acquit guilty    = panels acquitting when the defendant is guilty")
    print("  intervals are Wilson 95% on the realized rate")
    print("  plug-in uses the observed sigma_g and sigma_i in the same binomial")
    print("  aggregation the model assumes, so a realized rate far from it is")
    print("  evidence that juror errors are correlated rather than independent")

if __name__ == "__main__":
    args = sys.argv[1:] or sorted(
        glob.glob(str(Path(__file__).parent / "results" / "*.jsonl")))
    main(args)