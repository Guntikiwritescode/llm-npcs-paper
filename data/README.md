# Data

The files the paper is built from. `exp_agency` has RQ1 (traits) and RQ3 (battle records), and `exp_epistemic` has RQ2 (the 272 BC cutoff). The `v2` and `v3` folders go with the build scripts of the same name.

| Path | Contents |
|---|---|
| `v2/runs/`, `v3/runs/` | One JSONL file per task and model, one line per request with the item id, prompt length, cache flag and the reply or letter log-probabilities |
| `exp_agency/v2_b1/`, `exp_agency/v3_b1/` | RQ1 character sheets, summaries and the context-length check |
| `exp_agency/v2_b2_b3/`, `exp_agency/v3_b2_b3/` | RQ3 flank task and state replay summaries and record checks |
| `exp_agency/extracted_existing.json` | Counts from the recorded campaigns, battles and menu replays |
| `exp_epistemic/v2/`, `exp_epistemic/v3/` | RQ2 items, summaries and reasoning examples |
| `exp_epistemic/v3/audit/` | Labels from the two readers of the reasoning audit, and the answer key |
| `exp_agency/summary.json`, `exp_epistemic/summary.json`, `exp_epistemic/existing_baselines.json` | Summaries from the first round of runs |
| `v2_pod_spend.jsonl`, `v3/v3_pod_spend.jsonl` | GPU pod start and stop times, used for the compute table |
| `provenance/` | Which answered rows came from the request cache |

Run files are named `<task>__<model>.jsonl`. `b1_*` is RQ1, `e_*` is RQ2, `b2v*` is the flank task, `b3v*` is the state replay and `check_ctx*` are the prompt-length checks. `af` files hold letter log-probabilities and `rf` files hold chat replies.
