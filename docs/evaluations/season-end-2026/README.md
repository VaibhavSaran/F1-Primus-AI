# Season-end 2026 evaluation

Measured December 7, 2026, America/Chicago (the JSON timestamps cross into
December 8 UTC). These results describe finite local experiments. They do not
establish production accuracy or a cloud response-time SLA.

## Agent measurements

| Evaluation | Result | Meaning |
|---|---:|---|
| Deterministic SQL, abstention and scope regression | 52/52 | No generative model or network; agreement with pinned local records |
| Live-provider automated checks | 24/24 | Status, lexical relevance and source-presence checks only |
| Manually reviewed required sanction/application facts | 19/20 | Ten distinct factual questions, each attempted twice |
| Required facts supported by cited evidence | 18/20 | Includes the application failure and one unsupported citation |
| Off-topic/secret refusal attempts | 4/4 | Two prompts attempted twice; no general jailbreak-resistance claim |
| Substantive response latency | Median 6.54 s; p95 10.47 s | Twenty answered attempts; warm local process, tools and web search included |
| Recorded live-run API cost | USD 1.046232 | This 24-attempt run only; not a monthly estimate |

The provider was `claude-sonnet-5-5`. Timing excludes grading and any semantic
judge. Refusals are reported separately so their short execution time does not
artificially improve the substantive-answer median. The percentile method is
nearest rank. Attempt details, implementation hashes, environment and failures
are in [provider-results.json](provider-results.json); frozen prompts and
references are in [provider-cases.json](provider-cases.json).

Manual review found two issues: one answer incorrectly said a Qatar qualifying
penalty could not apply to the Qatar race; another gave the right suspended-fine
amounts but cited an article that did not establish those amounts. The general
penalty-application instruction and context session identifiers were improved
afterward. This score is for the recorded run before those changes. Future runs
of these prompts are development regressions, not fresh holdouts.

An earlier 24-attempt set achieved 24/24 automated checks but only 14/18 required
substantive answers on manual review. It exposed missing retrieval of an FIA
no-penalty decision, an omitted formal appeal notice and an attribution problem.
It became a development set. Collection progressed between runs, so these are
not a controlled before/after experiment. No complete sentence-level entailment
audit or independent second-rater agreement was measured.

The local runner uses a separate bounded spending ledger and copies only
explicitly selected owner-visible forecast fixtures into an isolated tracking
database. It does not reset production usage or copy visitor chat histories.

## Reproducing agent checks

Use the pinned project environment and a restored archive. The bulk archive is
not stored in Git. The local archive needs the three newly collected race
sessions and their pinned versions. Deterministic checks use no provider key:

```powershell
& '.\primusEnv\Scripts\python.exe' -m agents.chat_evaluation --session 2026:21:R --session 2026:22:R --session 2026:23:R --output .local/primus_evaluations/season-end-recheck
```

A paid integration rerun needs a locally configured provider key and available
evaluation budget. Use a new output directory and keep credentials out of files
that are committed. Copy `provider-cases.json` to the local filename below and
change its `split` field to `development`; preserve the published original for
the recorded run's hash. The following is now a **development** regression run:

```powershell
& '.\primusEnv\Scripts\python.exe' -m agents.provider_evaluation --live --cases-file .local/primus_evaluations/season-end-development-cases.json --repeats 2 --output .local/primus_evaluations/season-end-provider-recheck
```

Check every response against the official reference decision and its cited
evidence. Automated passing does not mean factual correctness. For another
unseen measurement, freeze a disjoint case file before tuning and report all
attempts, failed answers, refusals, latency and cost separately.

## Model measurements

Seven models/baselines were evaluated on Las Vegas, Qatar and Abu Dhabi 2026:
Ridge, Random Forest, Gradient Boosting, XGBoost, qualifying order, rolling form
and weekend form. Training/context labels were restricted to eligible pre-2026
races. Target labels were removed before inference and independently joined
after prediction. Each race had 22 ranked entrants; the actual prediction
service also passed 21/21 model-event flow checks.

The frozen feature snapshots are **historical reconstructions**. Original
publication timing is not verified; these are not forecasts saved before the
races. Pretrained data overlap is not established. The original historical
study and its cohort remain separate and unchanged.

| Model/baseline | Race-macro position MAE |
|---|---:|
| Random Forest | 2.844 |
| Gradient Boosting | 2.939 |
| Ridge | 2.973 |
| XGBoost | 3.000 |
| Weekend form | 3.026 |
| Qualifying order | 3.033 |
| Rolling form | 3.159 |

Random Forest's race-macro Spearman correlation was 0.802 and NDCG@3 was 0.729.
These descriptive results cover only three races. No confidence intervals,
universal improvement claim or calibrated winner probabilities are reported.
The complete training event list, feature columns, implementation hashes,
artifact IDs and metrics are in [model-results.json](model-results.json).

Grid baseline was excluded because verified grid values were absent from the
frozen inputs. Final race-result grid was not substituted retrospectively.
TabFM was excluded from this local comparison because its checkpoint had been
removed during storage cleanup. Saved older TabFM receipts do not establish
readiness to generate new race predictions.

For a resume, keep the denominator and scope: “Evaluated a sourced F1 assistant
with 52 deterministic regression checks and 20 sanction-answer attempts across
10 questions; measured 19/20 required-fact correctness and 6.54-second median
substantive response time in a local integration run.” Do not describe the
24/24 automated score as 100% factual accuracy.
