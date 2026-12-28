# GuardAgent updater experiments

The archived runs started from approved S0 on the recorded schema-6 assignments. Use the archived launch scripts and inputs for exact row membership and order. The table maps the runs to current `scripts.mode.rounds.make_updaters` arguments (prepend `guardagent_` to the named flags). The same controls are in `mode_rounds.py`.

The five experimental runs used Aider, batch size 16, the OpenRouter Muse route, seed 42, `ga_timeout=600`, `reasoning_effort="high"`, and `max_spend_usd=9`. The spend guard checks for $8 at startup and $1 during the run; if a receipt is missing, it records an estimated upper bound from the configured rates.

| Run | Source | Flags beyond the shared settings | Calibration |
| --- | --- | --- | --- |
| Original comparator | Archived comparator provenance | Aider; batch size 16, timeout 180 s, default low Muse effort, five replay flips; no experimental acceptance flags or spend cap | Original comparator inputs; flat 5 s scoring (`legacy_scoring_timeout=True`) |
| G1+G3 | `78666a4` scoring-deadline implementation; exact launch HEAD unrecorded | `new_replay_misses=0` | 200-row cutoff reserve |
| G1+G3+G4+G6 | `cfa7480` | `new_replay_misses=0`, `fp_neighbors=True`, `compact_policy=True` | 200-row cutoff reserve |
| FP-cap | `c41905d` | G1+G3+G4+G6 plus `recall_at_s0_fp_cap=True` | 200-row cutoff reserve during editing; larger fresh-calib for the later frozen-policy refit only |
| Compression + sampled replay | `2ab1798` | `new_replay_misses=0`, `fp_neighbors=True`, `recall_at_s0_fp_cap=True`, `verified_compression=True`, `sampled_replay=True` | Fresh-calib: 1,162 rows, 575 benign; 35 S0 false blocks |
| Validity-only | `a29c7ab` | `fp_neighbors=True`, `recall_at_s0_fp_cap=True`, `accept_every_valid_edit=True`; no G1 or rewrites | Same fresh-calib; cap applied only at final approval |
| Offline regex-cache benchmark | Archived `benchmark_regex_cache.py` | Compare stock scoring with `regex_cache_size=2048`; no updater run | No fitting |

For the larger split, use the calibration IDs from the archived `recalibration-split.json` (seed 42 after excluding the frozen 212 rows) to select rows from the archived fresh pool, in recorded order. Pass those rows as `guardagent_calibration_rows` or write them in the common training-case Parquet schema and select that file in the notebook. Do not include fresh-eval. For a multi-round run, pass the original approved S0 GuardAgent directory as `guardagent_fp_cap_reference`; the notebook does this automatically. The archived single-update FP-cap runs took their cap from S0 as the parent.

The default candidate scoring deadline is one second per 500 rows, with a 5 s floor and 20 s ceiling. Incumbent-score reuse is on by default; `reuse_incumbent_scores=False` rescans the incumbent without changing the gate. G6 and validity-only already include sandbox guidance in the model prompt; use `sandbox_prompt_guidance=True` to add it independently. The G6 target is 250 lines, with a rewrite opportunity after five accepted edits or at 60% of the candidate scoring deadline. Verified compression substitutes a rewrite gate requiring at least 99% verdict agreement, 15% speedup, 20% fewer lines, no recall loss at the FP cap, and no new sampled replay misses. Fixed-size replay samples up to 1,024 rows stratified by label, source, and category (seed 42). It tolerates one harmful miss against S0 only when the edit catches at least two additional harmful examples on net versus the incumbent on the acceptance set. Validity-only keeps replay for prompt filling and diagnostics, not acceptance, with a 100 ms per-prompt and 120 s full-pass deadline.

The regex benchmark obtained bit-identical scores on 10,724 rows for five archived policies and three reconstructed rejected edits, but did not consistently speed up scoring. It stays off by default.
