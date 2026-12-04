import json, sys, glob
from pathlib import Path
from harness import build_prompt

CHARS_PER_TOKEN = 4
NONCE_CHARS = 26          # "Case reference: <8 hex>\n\n"

def main(paths):
    rows, tot_p, tot_c, tot_calls = [], 0, 0, 0
    for path in paths:
        pin = cout = calls = empties = 0
        for line in Path(path).open():
            r = json.loads(line)
            if r.get("juror") == "VERDICT":
                continue
            calls += 1
            prompt = build_prompt(r["n"], r["p"], r["q"], r["rule"],
                                  r["signal"], hint=bool(r.get("hint")))
            pin += (len(prompt) + NONCE_CHARS) // CHARS_PER_TOKEN
            raw = r.get("raw") or ""
            if not raw:
                empties += 1
            cout += len(raw) // CHARS_PER_TOKEN
        if calls:
            rows.append((Path(path).name, calls, pin, cout, empties))
            tot_p += pin; tot_c += cout; tot_calls += calls

    if not rows:
        sys.exit("no result files with juror records found")

    w = max(len(r[0]) for r in rows)
    print(f"{'file':<{w}}  {'calls':>6}  {'prompt tok':>11}  {'completion tok':>15}  {'empty':>6}")
    print("-" * (w + 46))
    for name, calls, pin, cout, empties in sorted(rows):
        print(f"{name:<{w}}  {calls:>6}  {pin:>11,}  {cout:>15,}  {empties:>6}")
    print("-" * (w + 46))
    print(f"{'TOTAL':<{w}}  {tot_calls:>6}  {tot_p:>11,}  {tot_c:>15,}")

    print("\nEstimated at 4 characters per token. The completion figure is a lower")
    print("bound wherever replies came back empty, since reasoning tokens that were")
    print("billed but never returned cannot be counted from the stored text.")
    print("\nTo convert to dollars, multiply by the per-million rates for each model:")
    print(f"  prompt     {tot_p/1e6:.3f} M tokens")
    print(f"  completion {tot_c/1e6:.3f} M tokens")

if __name__ == "__main__":
    args = sys.argv[1:] or sorted(
        glob.glob(str(Path(__file__).parent / "results" / "*.jsonl")))
    main(args)