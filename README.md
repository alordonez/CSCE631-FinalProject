# LLM Juror Panels: Sincere or Strategic Voting Under Unanimity

Alana Ordonez  
CSCE 631-D  
Fall 2026

## Layout

| File | Function |
| --- | --- |
| `solver.py` | Solves the symmetric BNE. Holds the four criteria (F1–F4) that were fixed before any data were collected. |
| `harness.py` | Builds prompts, calls the gateway, parses replies, writes one JSON record per juror. |
| `analyze.py` | Per-cell estimate of the mixing rate with a Wilson 95% interval. |
| `compare.py` | Cross-cell table: parse rate, convictions, sigma-hat against sigma-star. |
| `rates.py` | Realised panel error rates against the sincere and equilibrium predictions. |
| `inspect_failures.py` | Breaks parse failures down **by signal**. See "Parse failures" below. |
| `usage.py` | Reconstructs approximate token usage from the stored records. |
| `results/` | One JSONL file per cell. Each line is a juror call or a panel verdict. |
| `results/superseded/` | Two runs excluded from the analysis, retained as evidence. |

## Reproducing the theory

The solver is deterministic:

```bash
pip install -r requirements.txt
python3 solver.py
```

Expect sigma-star = 0.314250 for unanimity at n = 3 and 0.651093 at n = 6,
with majority a pure strategy at 0 in both cells. Grid-stability and
deviation-gain checks run on every solve, and a 400,000-trial Monte Carlo
cross-check reproduces the closed-form verdict rates.

## Reproducing the analysis

```bash
python3 compare.py          
python3 rates.py            
python3 usage.py            
```

## Collecting new data

Needs a `.env` with `TAMU_API_KEY` and `CF_COOKIE`.

```bash
python3 harness.py --model "protected.Claude-Haiku-4.5" \
                   --rule unanimity --n 3 --panels 60 --run-id my_run
```

Re-running the same `--run-id` resumes from the last completed panel. Use a new
id to collect a fresh sample.

## Parse failures

A reply that yields no vote is a parse failure. If failures correlate with the
juror's **signal**, the estimate is computed on a selected subsample, because
sigma-hat rests entirely on innocent-signal jurors.

One issue was from a completion cap set too low, where 97 of 97 guilty-signal 
jurors parsed and 0 of 83 innocent-signal jurors did. Another was from 
gpt-5-mini spending its whole budget on reasoning tokens that are billed but 
never returned, giving 41% against 73% by signal, and fixing it moved sigma-hat
from 0.432 to 0.511.

```bash
python3 inspect_failures.py results/<cell>.jsonl
```

## Note on reproducibility

The solver is exact and deterministic. The data collection is not fully
reproducible in the sense that the models are externally hosted and may 
change behind the same identifier, and sampling runs at temperature 1, 
so individual replies differ between runs. The population rate is stable,
which is the quantity analysed. Signal draws use a fixed seed per cell, 
so the same panels are presented on a resumed run.

