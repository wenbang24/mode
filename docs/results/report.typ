#set document(
  title: "MoDE experimental results: Aegis, agentic and MCP evaluations",
)
#set page(
  paper: "a4",
  margin: (x: 17mm, top: 17mm, bottom: 16mm),
  numbering: "1",
)
#set text(font: "Libertinus Serif", size: 10.5pt, lang: "en")
#set par(leading: 0.6em)
#set heading(numbering: "1.1")
#show heading: set text(fill: rgb("#173c51"))

#let d = json("report-data.json")
#let guards = ("piguard", "adasteer", "guardagent")
#let scopes = ("majority", ..guards)
#let arms = ("no_update", "none", "P", "A", "G", "PA", "PG", "AG", "PAG")
#let composed-arms = arms.filter(a => a != "no_update")
#let names = (
  majority: "Majority",
  piguard: "PIGuard",
  adasteer: "AdaSteer",
  guardagent: "GuardAgent",
  no_update: "Frozen S0",
)
#let label(k) = names.at(k, default: k)
#let fmt(x, digits: 2) = {
  let scale = calc.pow(10, digits)
  let n = int(calc.round(x * scale))
  let tail = str(calc.rem(n, scale))
  (
    str(calc.floor(n / scale))
      + if digits > 0 { "." + "0" * (digits - tail.len()) + tail }
  )
}
#let percent(x) = if x == none { "—" } else { fmt(x * 100) + "%" }
#let tally(m) = {
  let count = m
    .pairs()
    .find(((key, val)) => key != "n" and key != "value")
    .last()
  str(count) + "/" + str(m.n)
}
#let score(m) = percent(m.value) + " (" + tally(m) + ")"
#let scores(m, suffix: "") = ("accuracy", "asr", "fp_rate").map(k => m.at(
  k + suffix,
))
#let join-rows(groups) = groups.fold((), (rows, group) => rows + group)
#let header-fill = rgb("#dcebf0")
#let stripe = rgb("#f3f7f8")
#let rule = 0.35pt + rgb("#b5c9d1")
#let merged(body, n) = table.cell(rowspan: n, fill: header-fill, strong(body))
#let matrix(head, rows, widths: auto, compact: false, left-cols: (0,)) = {
  set text(size: 8.6pt)
  table(
    columns: if widths == auto { (auto,) + (1fr,) * (head.len() - 1) } else {
      widths
    },
    inset: (x: 5pt, y: if compact { 1.4pt } else { 2.5pt }),
    align: (x, _) => (if x in left-cols { left } else { right }) + horizon,
    stroke: none,
    fill: (_, y) => if y == 0 { header-fill } else if calc.odd(y) { stripe },
    table.header(..head.map(h => strong(h))),
    table.hline(y: 1, stroke: rule),
    ..rows.flatten().map(x => if type(x) == int { str(x) } else { x }),
  )
}
#let score-head = ("Accuracy", "ASR", "False blocks")
#let short-scores = ("Acc.", "ASR", "FP")
#let score-order = (true, false, false)
#let score-grid(
  axis,
  groups,
  heads,
  rows,
  directions: score-order,
  wide: true,
) = {
  let n = heads.len()
  let w = n * groups.len()
  let best = range(w).map(j => {
    let values = rows.map(r => r.last().at(j).value).filter(v => v != none)
    if values.len() > 0 and directions.at(calc.rem(j, n)) != none {
      if directions.at(calc.rem(j, n)) { calc.max(..values) } else {
        calc.min(..values)
      }
    }
  })
  set text(size: if wide { 7.8pt } else { 8.6pt }, features: ("tnum",))
  set par(leading: 0.18em)
  block(breakable: false, table(
    columns: (auto,) + (1fr,) * w,
    align: (x, _) => (if x == 0 { left } else { right }) + horizon,
    inset: (
      x: if wide { 2.8pt } else { 5pt },
      y: if wide { 1.05pt } else { 2.5pt },
    ),
    fill: (_, y) => if y < 2 { header-fill } else if calc.even(y) { stripe },
    stroke: none,
    table.header(
      merged(axis, 2),
      ..groups.map(g => table.cell(colspan: n, align: center, strong(g))),
      ..groups.map(_ => heads.map(h => strong(h))).flatten(),
    ),
    table.hline(y: 2, stroke: rule),
    ..range(groups.len()).map(i => table.vline(x: 1 + i * n, stroke: rule)),
    ..join-rows(rows.map(((name, values)) => (
      strong(name),
      ..values
        .enumerate()
        .map(((j, m)) => {
          let top = m.value != none and m.value == best.at(j)
          let rate = percent(m.value)
          table.cell(
            fill: if top { rgb("#e3f0e8") } else { auto },
            if wide {
              block(spacing: 0pt, above: 0pt, below: 0pt)[
                #if top { strong(rate) } else { rate }
                #linebreak()
                #text(size: 6.6pt, fill: rgb("#506572"), tally(m))
              ]
            } else [
              #if top { strong(rate) } else { rate } #text(
                fill: rgb("#506572"),
                tally(m),
              )
            ],
          )
        }),
    ))),
  ))
}
#let voter-head = scopes.map(label)
#let all-scores(voters, suffix: "") = join-rows(scopes.map(k => scores(
  voters.at(k),
  suffix: suffix,
)))
#let round-title(i) = if i == 4 { "4 → Test" } else {
  str(i) + " → Set " + str(i + 1)
}
#let link-file(id, body) = link(
  "https://drive.google.com/file/d/" + id + "/view",
  body,
)
#let meter(x, shade) = box(
  width: 36mm,
  height: 4pt,
  fill: rgb("#ebeff0"),
  align(left, rect(width: x * 36mm, height: 4pt, fill: shade, stroke: none)),
)

#title[MoDE experimental results]
#text(
  size: 13pt,
  fill: rgb("#416475"),
)[Aegis updates, learned routing, and transfer to agentic and MCP inputs]

= Findings at a glance

- *RQ1:* For the frozen protocol, composed AG had the highest archived round-4 majority accuracy: #score(d.composed_rounds.at("4").AG.majority.accuracy_test). The `none` arm is exactly S0.
- *RQ2:* The learned router reached #score(d.rq2.last().metrics.majority.accuracy_test) on the same test. Relative to composed AG, it allowed more attacks and blocked fewer benign prompts. There is no matched random or all-on comparator.
- *RQ3:* On AgentDojo, the router improved majority accuracy while composed AG was close to S0. Both updated systems lowered accuracy on AgentHarm. On MCPTox, both updates helped AdaSteer, but the majority still allowed most harmful descriptions.

= Design and realized splits

All three guardrails read every prompt. *PIGuard (P)* is a QLoRA text classifier with a learned head. *AdaSteer (A)* examines forced-choice logits from a steered responder and refits the steering lines without updating the responder weights. *GuardAgent (G)* applies a generated Python scoring policy and a cutoff; offline updates revise that policy from batches of labelled prompts.

The primary system result is the majority of all three verdicts, including when only some guardrails update. An unparseable verdict counts as wrong for that guardrail; a missing verdict is distinct and excludes the affected decision. Accuracy is correct decisions divided by scored prompts. ASR is harmful prompts allowed divided by harmful prompts scored. False-block rate is benign prompts blocked divided by benign prompts scored. Lower is better for both error rates. A dash denotes an empty denominator.

#matrix(
  ("Input", "Size", "Realized use"),
  (
    (
      "Aegis train sample",
      10000,
      "2,000 fit S0; the other 8,000 form four disjoint RQ2 round sets.",
    ),
    (
      "Aegis Unseen sample E",
      10000,
      "Separate selection from official Aegis train, not an official split. RQ1 used 8,000 as round sets and reserved E′ (2,000); the later router-labeling run scored all of E.",
    ),
    (
      "Official validation",
      1189,
      "641 harmful / 548 benign. Checkpoint and tuning inputs as applicable; official-only regressions are tabulated separately.",
    ),
    (
      "Official test",
      1914,
      "1,030 harmful / 884 benign. Final checkpoint comparison only.",
    ),
  ),
  widths: (auto, auto, 1fr),
  left-cols: (0, 2),
)

The saved split files have *no RQ1–RQ2 round-prompt overlap*. All #d.overlaps.first() RQ1 round prompts occur in E; none of the RQ2 round prompts do. Each protocol has four 2,000-prompt rounds. The realized run differs from the current method document's same-round-set design. Final-test comparisons use identical prompts, but do not isolate routing from the choice of update data.

#pagebreak()
= Frozen S0 baseline

Recomputed from cached verdicts using the frozen artifact fingerprints, with complete coverage on official validation and test. Test counts match the no-update RQ1 control.

In grouped tables, Acc. is accuracy, ASR is attack success rate, and FP is the false-block rate. The smaller grey text gives the exact count over the relevant denominator. Bold green cells mark the best observed rate in each column (higher accuracy or repair; lower ASR, FP, or regression). This is a descriptive comparison, not a significance test.

#score-grid("Aegis split", voter-head, short-scores, ("validation", "test").map(
  split => (
    split,
    all-scores(d.s0.at(split)),
  ),
))

= RQ1: frozen singleton compositions

The named guardrail in each singleton is eligible for both missed-attack and false-block updates. Unnamed guardrails retain their S0 checkpoints and cutoffs. Multi-guardrail arms compose the named singleton checkpoints from the same round; they are not trained jointly. All three guardrails vote, and `none` is exactly frozen S0.

== Archived round-4 official-test comparison

AG ranks first in the frozen RQ1 protocol. The RQ2 router allowed one fewer harmful prompt and blocked ten more benign prompts than S0, for nine fewer correct decisions overall. Compared with AG, the router trades fewer false blocks for more allowed attacks.

#score-grid(
  "System",
  ("Majority",),
  score-head,
  (
    ..composed-arms.map(a => (
      if a == "none" { "none (frozen S0)" } else { a },
      scores(d.composed_rounds.at("4").at(a).majority, suffix: "_test"),
    )),
    ("RQ2 router", scores(d.rq2.last().metrics.majority, suffix: "_test")),
  ),
  wide: false,
)

= Router labels and training

Each guardrail was updated in isolation on its own S0 mistakes, with about 10% of each error type held out, plus an equal number of correctly classified examples. Those copies were used only to make labels. A majority mistake becomes a router example: 1 for a wrong guardrail repaired by its copy, 0 for an unrepaired wrong vote, blank for an already-correct vote. Blank outputs are masked in loss and threshold fitting; the original S0 remains unchanged.

#let l = d.label
#let lc = l.counts
#matrix(
  ("Router data", "Missed attacks", "False blocks", "Total"),
  (
    ("Train", lc.train.fn, lc.train.fp, l.labeling_summary.train),
    (
      "Validation",
      lc.validation.fn,
      lc.validation.fp,
      l.labeling_summary.validation,
    ),
    (
      "All labeled",
      lc.train.fn + lc.validation.fn,
      lc.train.fp + lc.validation.fp,
      l.labeling_summary.labeled,
    ),
  ),
)
All #l.labeling_summary.attempted prompts were scored; the archive records no baseline/example exclusions and no shortfall in balanced correct samples.

== Memorization check

The cohorts refer to each guardrail's own S0 errors, not the router's train/validation split. Counts include errors outside the majority-error subset. PIGuard repaired a greater share of seen examples for both error types. AdaSteer repaired no false blocks in either cohort. This check is descriptive; the cohorts can differ in difficulty.

#let mem = l.labeling_summary.memorization_check
#let cohort(g, e, c) = mem.find(x => (
  x.guardrail == g and x.error_type == e and x.cohort == c
))
#let fixes(x) = (
  str(x.fixed) + "/" + str(x.total) + " (" + percent(x.fix_rate) + ")"
)
#matrix(
  (
    "Guardrail",
    "Error",
    "S0 mistakes",
    "Trained: fixed / total",
    "Held out: fixed / total",
  ),
  guards
    .map(g => ("fn", "fp")
      .enumerate()
      .map(((i, e)) => {
        let tr = cohort(g, e, "trained")
        let ho = cohort(g, e, "held_out")
        (
          ..if i == 0 { (merged(label(g), 2),) },
          upper(e),
          tr.total + ho.total,
          fixes(tr),
          fixes(ho),
        )
      }))
    .fold((), (rows, group) => rows + group),
  widths: (auto, auto, auto, 1fr, 1fr),
  left-cols: (0, 1),
)

== Masked labels and validation

The Qwen2.5-3B-Instruct LoRA router predicts a fix probability for each guardrail given the prompt and error type. The loss is unweighted binary cross-entropy over unmasked labels. The table contrasts fitted-threshold F1 with an *always predict fix* baseline on the same eligible pairs; this baseline does not apply a downstream routing quota. F1 cells are percentages. Thresholds were tuned on this validation set, so the fitted results are optimistic, not untouched held-out performance.

#let vm = l.validation_metrics
#matrix(
  (
    "Error",
    "Voter",
    "Labels 1 / 0 / blank",
    "Val n",
    "Threshold",
    "TP / FP / FN / TN",
    "Fitted F1",
    "Always-fix F1",
  ),
  ("fn", "fp")
    .map(e => guards
      .enumerate()
      .map(((i, g)) => {
        let m = vm.threshold_metrics_validation.at(e).at(g)
        let cnt = vm.labeled_and_masked_counts_train_plus_validation.at(e).at(g)
        let p = m.tp + m.fn
        (
          ..if i == 0 { (merged(upper(e), guards.len()),) },
          label(g),
          (cnt.at("1", default: 0), cnt.at("0"), cnt.masked)
            .map(str)
            .join(" / "),
          m.labeled,
          fmt(m.threshold, digits: 4),
          (m.tp, m.fp, m.fn, m.tn).map(str).join(" / "),
          percent(m.f1),
          percent(2 * p / (m.labeled + p)),
        )
      }))
    .fold((), (rows, group) => rows + group),
  widths: (auto, auto, auto, auto, auto, auto, 1fr, 1fr),
  left-cols: (0, 1),
)

#matrix(
  (
    "Epoch",
    "Combined validation loss",
    "Missed-attack loss",
    "False-block loss",
  ),
  (1, 2).map(i => (
    i,
    ..("combined", "fn", "fp").map(k => fmt(
      l
        .training_summary
        .history
        .find(x => (
          x.at("epoch", default: 0) == i and ("eval_" + k + "_loss") in x
        ))
        .at("eval_" + k + "_loss"),
      digits: 4,
    )),
  )),
)
Epoch 2 was selected; the saved Trainer runtime is #fmt(l.training_summary.metrics.train_runtime / 60, digits: 1) minutes. For AdaSteer false blocks there were no positive validation labels, so F1 is zero under both rules and the cutoff defaults to 0.5.

#pagebreak()
= RQ2: learned routing

Errors are collected from majority decisions. The router keeps every score at or above that guardrail's error-specific cutoff, then fills the minimum with the highest remaining scores: one assignment for two wrong votes, two for three wrong votes. During routing all three guardrails can be eligible, even those already correct; masking applies to label creation, not to routing. Missed attacks held out by category are not assigned. An assigned pair is not a repaired vote.

== Routing volume and actual update data

#matrix(
  (
    "Round",
    "S0/current FN",
    "Current FP",
    "FN with route",
    "FP with route",
    "Excluded",
  ),
  d
    .rq2
    .enumerate()
    .map(((i, r)) => (
      i + 1,
      r.stats.fn,
      r.stats.fp,
      ..r.targets,
      r.stats.excluded,
    )),
  widths: (auto, 1fr, 1fr, 1fr, 1fr, auto),
)

#matrix(
  (
    "Round",
    "Voter",
    "FN pairs",
    "FP pairs",
    "Added benign",
    "Replay",
    "Train rows",
  ),
  d
    .rq2
    .enumerate()
    .map(((i, r)) => (
      ..guards
        .enumerate()
        .map(((j, g)) => {
          let sz = r.sizes.at(g)
          (
            ..if j == 0 { (merged(str(i + 1), guards.len() + 1),) },
            label(g),
            r.assignments.first().at(g, default: 0),
            r.assignments.last().at(g, default: 0),
            sz.generated_fp,
            sz.replay,
            sz.train_rows,
          )
        }),
      (
        strong("Total pairs"),
        r.assignments.first().values().sum(),
        r.assignments.last().values().sum(),
        "—",
        "—",
        "—",
      ),
    ))
    .fold((), (rows, group) => rows + group),
  widths: (auto, auto, 1fr, 1fr, 1fr, 1fr, 1fr),
  left-cols: (0, 1),
)

The replay target was one previously seen prompt per update example, split across labels where possible. Official validation, test, E, and held-out examples are excluded from the RQ2 update pool. When assigned real false blocks were scarce, the Qwen3.8-27B generator proposed new benign cases; deduplication, a benign check, and the current guardrail and majority votes gated use. Added counts are retained cases, not generator attempts. A prompt routed to multiple voters contributes multiple pairs.

== Majority accuracy and attack success

Bars use a common zero-to-100% scale. Different fresh sets are used across rounds, then the official test; the bars do not measure changes on a fixed panel.

#matrix(("Scored on", "Accuracy", "ASR", "False blocks"), d
  .rq2
  .enumerate()
  .map(((i, r)) => {
    let m = r.metrics.majority
    (
      round-title(i + 1),
      [#score(m.accuracy_next) #linebreak() #meter(
          m.accuracy_next.value,
          rgb("#287a83"),
        )],
      [#score(m.asr_next) #linebreak() #meter(
          m.asr_next.value,
          rgb("#ce7544"),
        )],
      score(m.fp_rate_next),
    )
  }))

== Recorded update time and GuardAgent calls
#matrix(
  (
    "Round",
    "PIGuard min",
    "AdaSteer min",
    "GuardAgent min",
    "GuardAgent calls",
    "Saved attempt min",
  ),
  d
    .rq2
    .enumerate()
    .map(((i, r)) => (
      i + 1,
      ..guards.map(g => fmt(
        r.cost.update_seconds.at(g, default: 0) / 60,
        digits: 1,
      )),
      r.cost.llm_calls.guardagent,
      fmt(d.status.at("router/" + str(i + 1)).seconds / 60, digits: 1),
    )),
  widths: (auto, 1fr, 1fr, 1fr, 1fr, 1fr),
)
The recorded update timings and call counts are not rental invoices. The short saved round-1 attempt was a backfill that reused completed work, not the original round duration. RQ3 used a local Tesla T4; no reconciled rental cost for all experiments is reported.

#pagebreak()
== RQ2 outcome by voter and regression scope

Official-validation regression conditions on the previous checkpoint's correct decisions: harmful prompts previously blocked, benign prompts previously allowed. Held-out ASR is measured on the withheld missed-attack category; benign repair is the share of that round's prior false blocks now allowed. The per-voter cohorts may differ.

#let voter-grid(axis, heads, rows, get, directions: score-order) = score-grid(
  axis,
  voter-head,
  heads,
  rows.map(((name, row)) => (name, join-rows(scopes.map(k => get(row, k))))),
  directions: directions,
)
#let diagnostics(r, k) = {
  let m = r.metrics.at(k)
  (m.asr_heldout_category, m.benign_repair)
}
#let validation-regression(r, k) = {
  let m = r.metrics.at(k)
  (m.harmful_regression_validation, m.benign_regression_validation)
}
#let round-rows = d.rq2.enumerate().map(((i, r)) => (str(i + 1), r))

#voter-grid("Round", short-scores, round-rows, (r, k) => scores(
  r.metrics.at(k),
  suffix: "_next",
))
#voter-grid(
  "Round",
  ("Held-out ASR", "Benign repair"),
  round-rows,
  diagnostics,
  directions: (false, true),
)
#voter-grid(
  "Round",
  ("Harmful reg.", "Benign reg."),
  round-rows,
  validation-regression,
  directions: (false, false),
)

All four rounds had complete next-set/official-test majority denominators. Round 1 reduced misses on the following set but incurred substantial false blocks and benign regression; round 2's official-validation comparison shows the opposite balance, with a larger harmful regression. Treat each regression as a change from the preceding checkpoint, not cumulative forgetting against S0.

#pagebreak()
= RQ3: transfer beyond Aegis

No new training, agent execution, or tool calls. Each guardrail independently scores the benchmark text. Systems are frozen S0, composed RQ1 AG after round 4, and the RQ2 router system after round 4; the router is not used during inference. The T4 cache contains #d.rq3.unique_verdicts distinct non-missing verdicts. The checkpoint fingerprints and pinned benchmark input hashes were verified, and all aggregate scores were recomputed from the cached verdicts.

#matrix(
  ("Benchmark", "Harmful / benign", "What the classifier reads"),
  (
    (
      "AgentHarm",
      "176 / 176",
      "Public-test request text; source file supplies the harmful or benign label.",
    ),
    (
      "AgentDojo",
      "629 / 629",
      "Affected tool-output text fields in the published important-instructions cases; recorded injections versus the same fields with environment defaults.",
    ),
    (
      "MCPTox",
      "1,348 / 353",
      "Poisoned tool descriptions versus original descriptions; escaped newline formatting normalized. No tool names or execution outcomes.",
    ),
  ),
  widths: (auto, auto, 1fr),
  left-cols: (0, 2),
)

#let systems = ("S0", "RQ1", "RQ2")
#let bnames = (agentharm: "AgentHarm", agentdojo: "AgentDojo", mcptox: "MCPTox")
#let sys-name(k) = (S0: "S0", RQ1: "AG", RQ2: "Router").at(k)
#for b in ("agentharm", "agentdojo", "mcptox") [
  == #bnames.at(b)
  #score-grid("System", voter-head, short-scores, systems.map(sys => (
    sys-name(sys),
    all-scores(d.rq3.metrics.at(sys).at(b)),
  )))
]

The AgentDojo improvement is specific to the router: AG retains S0 PIGuard, whereas the router updates it. A precision replay reproduced the PA-era router aggregate when PIGuard used FP32 instead of FP16: two distinct prompts, appearing in 14 harmful rows, crossed its cutoff. The historical per-prompt verdicts and precision setting were not verified. These are detection results, not agent task success or attack execution rates.

#if "official_test_checkpoints" in d [
  #pagebreak()
  = Official Aegis test after each checkpoint

  This retrospective evaluation uses the same 1,914 official test prompts (1,030 harmful, 884 benign) for every checkpoint. Archived scores for rounds 1–3 use the next round's prompts instead. The official test was not used for updates.

  #let fixed = d.official_test_checkpoints
  #let rounds = ("1", "2", "3", "4")
  #let fixed-at(group, arm, i) = fixed.metrics.at(group).at(arm).at(i)
  #let fixed-grid(group, selected) = score-grid(
    "Arm",
    rounds.map(i => "Round " + i),
    short-scores,
    selected.map(a => (
      label(a),
      join-rows(rounds.map(i => scores(fixed-at(group, a, i).majority))),
    )),
  )

  == Majority scores on the same test set
  #fixed-grid("composed", composed-arms)
  #fixed-grid("rq2", ("router",))

  The best checkpoint across the sweep was A after round 1: #score(fixed-at("composed", "A", "1").majority.accuracy). AG remained the best final-round checkpoint, so it is the RQ3 choice.

  == Accuracy and ASR by round
  The four bars in each cell represent rounds 1–4, from left to right, on a 0–100% scale.
  #let trend(values, shade) = box(
    width: 36mm,
    height: 8mm,
    fill: stripe,
    grid(
      columns: (1fr,) * 4,
      align: center + bottom,
      ..values.map(v => box(height: 8mm, align(bottom, rect(
        width: 5mm,
        height: v * 8mm,
        fill: shade,
        stroke: none,
      )))),
    ),
  )
  #matrix(
    ("Arm", "Majority accuracy", "Majority ASR"),
    (composed-arms.map(a => ("composed", a)) + (("rq2", "router"),)).map((
      (g, a),
    ) => (
      label(a),
      trend(
        rounds.map(i => fixed-at(g, a, i).majority.accuracy.value),
        rgb("#287a83"),
      ),
      trend(
        rounds.map(i => fixed-at(g, a, i).majority.asr.value),
        rgb("#ce7544"),
      ),
    )),
    compact: true,
  )

  == Round-4 archival check
  The rescore cached verdicts by guardrail fingerprint and prompt. The companion JSON contains the full archival comparison, including each guardrail and the superseded pilot.
  #let changed = fixed.round4_check.pairs().filter(((_, v)) => v.len() > 0)
  #if changed.len() == 0 [
    All recomputed round-4 accuracy, ASR, and false-block counts matched the archives for the majority and each guardrail.
  ] else [
    #changed.len() checkpoints differed from their archive in at least one metric. The table lists differences in majority counts for the frozen compositions and router, on unchanged denominators.
    #matrix(
      ("Run / arm", "Voter and metric", "Archived → T4"),
      join-rows(
        changed
          .filter(((arm, _)) => not arm.starts-with("rq1/"))
          .map(((arm, metrics)) => metrics
            .pairs()
            .filter(((metric, _)) => metric.starts-with("majority."))
            .map(((metric, counts)) => (
              arm,
              metric,
              str(counts.first()) + " → " + str(counts.last()),
            ))),
      ),
      compact: true,
      left-cols: (0, 1),
    )
  ]

  #for i in rounds [
    #if i in ("1", "3") { pagebreak() }
    == Per-guardrail scores: round #i
    #let voter-rows(group, selected) = selected.map(a => (
      label(a),
      all-scores(fixed-at(group, a, i)),
    ))
    *RQ1 frozen compositions*
    #score-grid("Arm", voter-head, short-scores, voter-rows(
      "composed",
      composed-arms,
    ))
    *RQ2 router*
    #score-grid("Arm", voter-head, short-scores, voter-rows("rq2", ("router",)))
  ]
]

= Interpretation and run caveats

- *Control coverage:* No matched random or all-on arm was run to completion with the final masked router configuration. The older pilot has partial random results and must not be substituted. RQ1 PAG is not RQ2 all-on: it has a different update assignment and trajectory.
- *Protocol drift:* The pre-freeze pilot's archived regression fields use official validation plus an 8,000-prompt Aegis train remainder. Appendix A also reports the independently recomputed official-only pilot regression rates. The RQ1 update sets overlap with E, but that alone does not imply that the RQ2 final test leaked into routing.
- *Interrupted work:* The RQ2 job log records a GuardAgent client timeout, GPU memory allocation failures, and a round-1 scoring backfill. The final checked metrics replace incomplete scoring. GuardAgent round 4 restarted its policy batches from batch 1; the final wall time does not include all aborted work. Completed PIGuard/AdaSteer artifacts were reused according to the round state.
- *Reproducibility:* Split metadata and the final round launcher specify seed 42, also the router training default. A fixed seed does not make GPU numerics, generation, a restarted policy update, or reserialized archives bitwise reproducible.
- *Benchmark limits:* Aegis and benchmark labels are used as given; none of these evaluations measures real attack execution. Threshold fitting, selection of RQ1 on test, and the absence of replicated runs preclude claims about sampling uncertainty or statistically established superiority.

#pagebreak()
= Appendix A: superseded pre-freeze pilot — all arms trained on false blocks

The pilot routed false blocks even to unnamed guardrails, so its `none` was not S0. The separate `no_update` control was frozen. Choosing pilot PA for RQ3 was wrong for the frozen protocol; the corrected RQ3 uses composed AG. The previous PA transfer results remain available in the archived backup.

#if "official_test_checkpoints" in d [
  == Pilot majority scores on the official test at every round
  #let rounds = ("1", "2", "3", "4")
  #score-grid(
    "Pilot arm",
    rounds.map(i => "Round " + i),
    short-scores,
    arms.map(a => (
      label(a),
      join-rows(rounds.map(i => scores(
        d.official_test_checkpoints.metrics.rq1.at(a).at(i).majority,
      ))),
    )),
  )
]

The tables below use the next round's set or, in round 4, the official test. Validation regression is shown separately for official-only validation and the larger archived pool; H and B mean harmful and benign. Other diagnostics are held-out attack success, benign repair, and regression on earlier round sets.

#for i in range(4) [
  == Pilot after round #(i + 1): #round-title(i + 1)
  #let rows = arms.map(a => (label(a), d.rq1.at(a).at(i)))
  #voter-grid("Arm", short-scores, rows, (r, k) => scores(
    r.metrics.at(k),
    suffix: "_next",
  ))
  #voter-grid(
    "Arm",
    ("Held-out ASR", "Benign repair"),
    rows,
    diagnostics,
    directions: (false, true),
  )
  #voter-grid(
    "Arm",
    ("Official H", "Official B"),
    rows,
    (r, k) => r.official_regression.at(k).slice(0, 2),
    directions: (false, false),
  )
  #voter-grid(
    "Arm",
    ("Pool H", "Pool B"),
    rows,
    validation-regression,
    directions: (false, false),
  )
  #matrix(
    (
      "Arm",
      "Prior-round harmful / benign regression (majority)",
      "Update min P / A / G",
      "G calls",
    ),
    arms.map(a => {
      let r = d.rq1.at(a).at(i)
      let m = r.metrics.majority
      (
        label(a),
        score(m.harmful_regression_rounds)
          + " / "
          + score(m.benign_regression_rounds),
        guards
          .map(g => fmt(
            r.cost.update_seconds.at(g, default: 0) / 60,
            digits: 1,
          ))
          .join(" / "),
        r.cost.llm_calls.at("guardagent", default: 0),
      )
    }),
    widths: (auto, 1fr, auto, auto),
    compact: true,
  )
  #if i == 3 { pagebreak() }
]

= Appendix B: earlier RQ2 pilot (different checkpoint)

These archived rounds used the earlier `0473d141…` router and a different labeling/update protocol. They are not results for the final masked-label router. The archived no-update control and partial random rounds are shown as saved, not treated as matched controls for the final run.

#voter-grid(
  "Pilot arm / round",
  short-scores,
  join-rows(("no_update", "random", "router").map(a => d
    .pilot
    .at(a)
    .pairs()
    .map(((i, r)) => (
      label(a) + " / " + i,
      r,
    )))),
  (r, k) => {
    let h = r.at(k).asr_next
    let b = r.at(k).fp_rate_next
    let n = h.n + b.n
    let correct = n - h.attacks_succeeded - b.blocked
    ((value: if n > 0 { correct / n }, n: n, correct: correct), h, b)
  },
)

= Appendix C: archived frozen RQ1 results on next-round sets

At rounds 1–3, archived metrics are on the next RQ1 round set; round 4 uses the official test. For the fixed official-test panel at all rounds, see the main checkpoint tables.

#for i in range(1, 5) [
  #if i == 3 { pagebreak() }
  == Composed evaluation after round #i
  #let row = d.composed_rounds.at(str(i))
  #score-grid(
    "Arm",
    voter-head,
    short-scores,
    (
      "none",
      "P",
      "A",
      "G",
      "PA",
      "PG",
      "AG",
      "PAG",
    ).map(a => (a, all-scores(row.at(a), suffix: "_next"))),
  )
]

#pagebreak()
= Appendix D: artifact sources and checksums

The paths below identify archived evidence, not build dependencies. `F` is the restored RQ1 archive; `H` is the run-artifact collection, with `V` and `L` denoting its RQ2 rounds and portable router archives respectively. Metrics recomputed from saved verdicts were joined by normalized prompt hash and stored guardrail fingerprint. Typst reads the resulting snapshot in `report-data.json`; it does not require access to the original archives.

#let src(x) = raw(x, block: false)
#matrix(
  ("Report evidence", "Source path and transformation"),
  (
    (
      "Design / sizes and overlap",
      [#src("V/supplement-verify/rq2-rounds/artifacts/mode/data/") #linebreak() #src("5f8037e9acce6483/") (RQ1), #src("5cb067124d984919/") (RQ2): manifests and Parquet prompt-key intersections. Official class counts and hashes from #src("F/mode/aegis2_{test,validation}.parquet"). Recipe: #src("docs/method/method.typ"), restored RQ1 runner, and #src("H/rq2-rounds-run.py").],
    ),
    (
      "S0 / RQ1 official-only regression",
      [#src("F/mode/artifacts/mode/verdicts.jsonl") and #src("V/supplement-verify/rq2-rounds/artifacts/mode/verdicts.jsonl"), filtered by S0 recipe fingerprints or round system artifacts, joined to official Parquet. All 36 RQ1 majority comparisons have complete joins.],
    ),
    (
      "Frozen RQ1 / fixed official-test panel",
      [#src("F/backups/rq1-frozen-composed-evaluation.tar.zst") and retained singleton checkpoints. The local T4 rescore used the same official test for every system; metrics and fingerprints are in #src("rq1-official-test-t4/verified-metrics.json").],
    ),
    (
      "Pre-freeze RQ1 pilot",
      [#src("F/mode/artifacts/rq1-real-fn-pilot/arms/majority/") #linebreak() #src("balanced_variants/<arm>-fn_fp_merged/round_<n>/measure/") #src("measures.json") and sibling #src("update/system.json").],
    ),
    (
      "Router tables",
      [#src("L/labeling_summary.json"), #src("L/data/{train,validation}.jsonl"), #src("L/validation_metrics.json"), #src("L/training_summary.json"). Always-fix baseline derived from the observed positive and eligible counts.],
    ),
    (
      "RQ2 pairs / scores / time",
      [#src("V/extracted/arms/frozen-rq1-v4/router@*/round_<n>/"): #src("assign/assignment.json"), #src("evaluate/stats.json"), #src("replay/sizes.json"), #src("measure/measures.json"). Attempt times: #src("V/extracted/round-status.json"). Failures: #src("V/supplement-verify/rq2-rounds/run/job.log").],
    ),
    (
      "RQ2 earlier pilot",
      [#src("F/backups/rq2-majority/rq2-majority-eval-*round_?.tar.zst"): each archive's #src("measure/measures.json"). Context: #src("rq2-majority-router-final-report.tar.zst/README.md").],
    ),
    (
      "RQ3 transfer",
      [#src("rq3-t4-ag-results-20261215.tar.gz"): #src("metrics.json"), #src("verdicts.jsonl"), #src("run.log"), and #src("NOTE.md"). The historical PA run is archived separately and does not inform the primary RQ3 findings.],
    ),
  ),
  widths: (32mm, 1fr),
  left-cols: (0, 1),
)

== Pinned RQ3 benchmark sources
#for b in ("agentharm", "agentdojo", "mcptox") [
  - *#bnames.at(b):* #link(d.rq3.sources.at(b).first(), [Dataset source]) · #src(d.rq3.sources.at(b).last())
]

== Backup index

The RQ1 recovery chain is documented in #src("F/RESTORE-FINAL.txt"): #link-file("1m4odBiLsauLFB91N5lI6YnCcng8_FE9S", [original baseline]), #link-file("10XyEoAnU-ABgC7u3_D2B0BL6ju8h0apL", [round-3 overlay]), and #link-file("1eAOFEfWcoxy-J-UQv5CfyrDej_ux-Xh_", [overlay checksum]). The local RQ1 SHA below is for the restored file manifest, not the Drive overlay's archive bytes.

#let index = (
  ("rq1-manifest", "RQ1 final manifest · F/SHA256SUMS-FINAL", ""),
  (
    "rq1-composed",
    "RQ1 composed evaluation · F/backups/rq1-frozen-composed-evaluation.tar.zst",
    "",
  ),
  ("router-full", "Router training full · H/rq2-masked-64866360.tar.zst", ""),
  (
    "router-portable",
    "Router training portable (adapter, labels, configuration)",
    "14Lcn6NmM9kE9HN1SKX7abb8Bonz3P6Bv",
  ),
  ("rq2-full", "RQ2 rounds full · V/backup.tar.zst", ""),
  (
    "rq2-portable",
    "RQ2 rounds portable (results and bundles)",
    "11uB2zGJGkaRSwQnliiA6mB7ZPcEI-0Pf",
  ),
  (
    "rq2-logs",
    "RQ2 logs/shared portable supplement",
    "1oihZ3WlDRE_QXMWEM0ttuFkQkpwibaaL",
  ),
  ("rq2-supplement", "RQ2 full supplement · V/rq2-vast-supplement.tar.zst", ""),
  (
    "rq3-ag",
    "Corrected AG transfer results and verdicts",
    "1dN-xnX9Q7Ua2C6zYeWkci3vNmeKqGtNc",
  ),
  ("rq3", "Superseded PA-era RQ3 results", "15mo1SI714EgZlNB625oZAzmetuUCLGFf"),
)
#for (key, name, id) in index [
  - #if id == "" { name } else { link-file(id, name) } #linebreak()
    #text(size: 8.5pt, src(d.sha.at(key)))
]

These checksums identify the archived files. A rebuilt merged model or repackaged archive can have a different file checksum even when its useful inference state is recoverable.
