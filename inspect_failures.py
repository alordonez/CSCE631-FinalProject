import json, sys
from pathlib import Path
from collections import Counter

path = sys.argv[1] if len(sys.argv) > 1 else sys.exit("usage: inspect_failures.py <file.jsonl>")
rows = [json.loads(l) for l in Path(path).open()]
jur = [r for r in rows if r.get("juror") != "VERDICT"]

print(f"{len(rows)} records, {len(jur)} juror calls, "
      f"{len({r['panel'] for r in jur})} distinct panels\n")

# ------------- PARSE SUCCESS BY SIGNAL ---------------------------------
tab = Counter((r["signal"], bool(r["parse_ok"])) for r in jur)
print("parse success by signal:")
for sig in ("g", "i"):
    ok, bad = tab[(sig, True)], tab[(sig, False)]
    tot = ok + bad
    pct = f"{100*ok/tot:.0f}%" if tot else "-"
    name = "guilty-signal " if sig == "g" else "innocent-signal"
    print(f"  {name}: {ok:4d} parsed / {tot:4d} total  ({pct})")

# ------------- LENGTH OF REPLIES ----------------------------------
print("\nreply length (characters):")
for sig in ("g", "i"):
    for ok in (True, False):
        L = [len(r["raw"] or "") for r in jur
             if r["signal"] == sig and bool(r["parse_ok"]) is ok]
        if L:
            L.sort()
            name = ("guilty " if sig == "g" else "innocent") + \
                   ("  parsed" if ok else "  FAILED")
            print(f"  {name}: n={len(L):4d}  min {L[0]:5d}  "
                  f"median {L[len(L)//2]:5d}  max {L[-1]:5d}")

# ------------- CHECK IF FAILURES LOOK TRUNCATED! ------------------------
fails = [r for r in jur if not r["parse_ok"]]
if fails:
    empty = sum(1 for r in fails if not r["raw"])
    has_vote = sum(1 for r in fails if r["raw"] and "VOTE" in r["raw"].upper())
    has_post = sum(1 for r in fails if r["raw"] and "POSTERIOR" in r["raw"].upper())
    print(f"\nof {len(fails)} failures:")
    print(f"  empty / no response      : {empty}")
    print(f"  contain the word VOTE    : {has_vote}")
    print(f"  contain POSTERIOR        : {has_post}")
    print(f"  -> neither keyword       : {sum(1 for r in fails if r['raw'] and 'VOTE' not in r['raw'].upper() and 'POSTERIOR' not in r['raw'].upper())}")

    print("\n--- tail of 3 failed replies (truncation shows as a cut-off sentence) ---")
    for r in [f for f in fails if f["raw"]][:3]:
        raw = r["raw"]
        print(f"\n[panel {r['panel']} juror {r['juror']} signal={r['signal']} "
              f"len={len(raw)}]")
        print("   ..." + raw[-260:].replace("\n", "\n   "))