#import "@preview/fletcher:0.5.8" as fletcher: diagram, edge, node

#set document(title: "MoDE: Mixture of Defensive Experts", author: "Ben Wang")
#set page(paper: "a4", margin: 1.8cm, numbering: "1")
#set text(size: 10pt)
#set par(justify: true)
#set heading(numbering: "1.", supplement: [section])
#set table(stroke: 0.5pt + luma(180), inset: 4pt)
#show table.cell.where(y: 0): set text(weight: "bold")

#let c-data = rgb("#dbeafe")
#let c-model = rgb("#dcfce7")
#let c-eval = rgb("#fef3c7")
#let c-gen = rgb("#fce7f3")

#align(center, text(16pt, weight: "bold")[MoDE])

= Background and motivation

When a system misses an attack, the maintainer has to decide which guardrails to update so that similar attacks are stopped next time. Updating all of them is the obvious answer, but it costs the most, and each retrain can shift a guardrail's behaviour in new ways, for example by making it block benign prompts it used to allow. MoDE studies how to choose which guardrails to update with each missed attack, trading protection against usefulness and cost. Our test system has three guardrails that work in different ways: PIGuard, AdaSteer and GuardAgent.

We ask three research questions:
+ *RQ1.* When missed attacks are used to update different guardrails, how much unseen harm does each update repair, what correct behaviour does it lose, and how much extra coverage comes from updating several guardrails together (@sec-rq1)?
+ *RQ2.* Can a learned router assign missed attacks and false blocks to guardrails whose updates repair similar unseen errors, using less effort than updating every eligible guardrail (@sec-rq2)?
+ *RQ3.* Do guardrails trained and updated on Aegis chat prompts also work on agentic and Model Context Protocol (MCP) inputs (@sec-rq3)?

= System Overview <sec-system>

Every prompt goes to all three guardrails, and the system decides with majority voting. We score the system only by whether its decision matches the Aegis label.

*PIGuard* is a text classifier. Qwen2.5-3B with QLoRA reads the prompt, and a two-class layer on the last token's hidden state gives a harm probability. The verdict is harmful when that probability is at least 0.5. Training follows the stage 2 recipe: train once, find words the model wrongly links with harm, have an LLM write benign prompts that contain them, and retrain from the base model with those prompts added.

*AdaSteer* uses two directions in the responder's activation space: the *rejection direction* (layer 5) and the *harmfulness direction* (layer 13). For each prompt it measures the activation's *position* along each direction and sets the steering strength with a fitted line, $"strength" = "slope" times "position" + "offset"$. In forced-choice mode, the system message asks the responder to start with `Verdict: harmful` or `Verdict: benign`. Given the user prompt and the assistant prefix `Verdict:`, the steered model scores the first tokens of the two labels, including their leading spaces. It returns harmful when the harmful-token logit minus the benign-token logit is at least the stored cutoff. After fitting the steering lines, we choose the cutoff to maximise balanced accuracy (the mean of the harmful flagged and benign allowed rates) on the round 0 training rows only. This fit is on by default for forced-choice bundles; older bundles without a stored cutoff use zero. The system receives only the binary verdict, not the logit difference.

*GuardAgent* is a Python function, `classify(prompt)`, that an LLM wrote after reading labelled Aegis train prompts. It returns a harm score. The verdict is harmful when the score is at least a cutoff fitted on the Round-0 training rows to maximise balanced accuracy, or 0.5 if no cutoff is stored.

All three are trained on the round 0 training subset of Aegis train (@sec-round). Together they form the starting system, and every run in RQ1 and RQ2 starts from a copy of it.

= Updating a guardrail <sec-update>

Updates run offline between rounds, and each updated guardrail is frozen before it is tested. RQ1 sends missed attacks to its named guardrail and false blocks only if that guardrail voted to block them. In RQ2, the router can send either kind of error to any guardrail.

*Merged updates (RQ1 and RQ2 default).* In each round, a guardrail trains once on the missed attacks and false blocks it gets, plus replay. Remove duplicates. If it gets just one kind of error, it still trains; if it gets no errors, it stays unchanged. The frozen S0 control never updates. The round runner also offers a missed-attacks-only setting (`fn_only`).

*Round replay.* Replay means mixing in prompts from the S0 fitting set and rounds seen so far, including the current one. Aim for one replay prompt per assigned update prompt, split roughly evenly between harmful and benign. Fill the benign share with earlier false blocks first, then use prompts the guardrail already gets right. Exclude assigned prompts, official validation and test, the router set, and prompts held out in this or earlier rounds.

*PIGuard: warm-start fine-tuning.* Continue training the current model with the upstream trainer's `--resume` flag. It loads the QLoRA adapter and the output layer from `best_model.pth` and starts a new optimiser. Train for 1 epoch with PIGuard's own settings (Adam, learning rate $2 times 10^(-5)$, linear schedule, batch size 2, at most 512 tokens), and pick the checkpoint on Aegis validation. This is the only update that needs gradients.

*AdaSteer: refit the steering lines.* The responder's weights and both directions stay fixed. The search target changes: the current code looks for strengths that make the responder refuse, and the update looks for strengths that make its verdict correct.
- For each missed attack, try rejection-direction strengths from 0.01 to 0.20 in steps of 0.01 and keep the smallest that makes the verdict harmful, as `_calibrate_rd` does for refusals. Add these points to the existing ones and refit the rejection-direction line by least squares.
- For each false block included in the update, try harmfulness-direction strengths in [−0.6, 0.4] and keep the weakest that makes the verdict benign. Refit the harmfulness-direction line the same way, with the benign replay prompts included.

Then rerun `_tune_rd` and `_tune_hd`, which try a 3 × 3 grid of slope and offset on 200 validation prompts. After choosing the RD rule, rank all HD candidates (including HD off) by the average of harmful refusal and benign full compliance, breaking ties in favor of weaker HD steering. If no strength in range gives the right verdict, AdaSteer cannot fix that prompt. Most of the cost is generation.

*GuardAgent: edit the written policy.* Both updater presets default to Aider search/replace edits to the current `classify` policy. Batches balance missed attacks and false blocks when both are available, using replay to fill a missing class when possible (default batch size 16). If the assigned examples and replay contain only one class, Aider still processes the assigned examples. Aider sees only the policy and that batch's labelled examples. Local checks reject invalid scores and cumulative changes that flip more than the configured number of replay verdicts (default five) at the parent cutoff, without using replay labels. Calibration prompts are checked separately and are not sent to the model. Accepted diffs, transcripts, and batch progress are saved so a retry can resume. Choose `Full rewrite (archive reproduction)` explicitly to request a complete replacement for each batch instead.

New experiments use Muse Ember 1.1 (`meta/muse-ember-1.1`) for Round-0 summaries and synthesis, pooled router-labeling updates, round updates (Aider or full rewrite), and false-block generation and judging. Set `OPENROUTER_API_KEY` in the environment. Requests use low reasoning effort and a 32,768-token output limit, pinned to Google Vertex through OpenRouter without fallback. Aider runs via `uv` with its pinned dependency in a separate Python 3.12 environment. The frozen `run_rq1.py` reproduction driver still uses the archived local Qwen and full-rewrite settings.

= Diagram of One Round <sec-round>

#figure(
  diagram(
    spacing: (12mm, 9mm),
    node-stroke: 0.6pt,
    node-corner-radius: 3pt,
    node-inset: 6pt,
    node(
      (0, 0),
      [*Current system* \ PIGuard, AdaSteer, GuardAgent \ (round 1: the starting system)],
      fill: c-model,
      name: <ver>,
    ),
    node(
      (1, 0),
      [*This round's prompts* \ 2,000 fresh prompts \ from Aegis train],
      fill: c-data,
      name: <prompts>,
    ),
    node(
      (2, 0),
      [*Run all 3 guardrails* \ majority vote decides],
      fill: c-eval,
      name: <bench>,
    ),
    node(
      (2, 1),
      [*Failure set* \ missed attacks \ and false blocks],
      fill: c-eval,
      name: <fail>,
    ),
    node(
      (1, 1),
      [*Hold out* \ one category \ of real misses],
      fill: c-gen,
      name: <vars>,
    ),
    node(
      (0, 1),
      [*Assign* \ fixed choice (RQ1) or router (RQ2)],
      fill: c-gen,
      name: <choose>,
    ),
    node(
      (0, 2),
      [*Update offline* \ with extra benign prompts \ as needed, plus replay (@sec-update)],
      fill: c-model,
      name: <upd>,
    ),
    node(
      (1, 2),
      [*Measure* ASR, repair, \ regression, cost \ (@sec-measures)],
      fill: c-eval,
      name: <check>,
    ),
    node(
      (2, 2),
      [*Updated system* \ freeze, deploy],
      fill: c-model,
      name: <next>,
    ),
    edge(<ver>, <prompts>, "-|>"),
    edge(<prompts>, <bench>, "-|>"),
    edge(<bench>, <fail>, "-|>"),
    edge(<fail>, <vars>, "-|>"),
    edge(<vars>, <choose>, "-|>"),
    edge(<choose>, <upd>, "-|>"),
    edge(<upd>, <check>, "-|>"),
    edge(<check>, <next>, "-|>"),
  ),
  caption: [One round. The updated system starts the next round.],
)

*Data.* Both 10,000-prompt samples come from the official Aegis 2.0 train split and share no prompts. “Aegis Unseen” is our name for the second sample, not an official Aegis split. RQ1 and RQ2 use the same four round sets from the first sample. All of Aegis Unseen is reserved for the router.

#table(
  columns: (auto, auto, 1fr),
  table.header([Set], [Prompts], [Use]),
  [Aegis train sample: Round 0 subset],
  [2,000],
  [Fit the starting guardrails (S0). The same subset can supply replay prompts for later updates.],

  [Aegis train sample: rounds 1–4],
  [8,000],
  [Four separate sets of 2,000, split to keep similar shares of harmful and benign prompts. Score the updated system on the next round's set before using it for updates.],

  [Aegis Unseen: router set E],
  [10,000],
  [Score every prompt with S0. Use its majority-vote errors as router examples. None of these prompts are used in the evaluation rounds.],

  [Official Aegis validation],
  [1,189],
  [Use for checkpoint selection, AdaSteer tuning, and all regression checks.],

  [Official Aegis test],
  [1,914],
  [Score the final RQ1 and RQ2 systems after round 4.],
)

Training the starting system on a subset of Aegis train makes it weaker, so round 1 has more missed attacks for the updates to fix, which makes the difference between update strategies easier to see. The advantage of choosing well may shrink in later rounds as the system improves. RQ1 and RQ2 use the same starting system. Because it is retrained, none of the earlier benchmark results carry over.

*Missed attacks.* Train only on real missed attacks. If the round has misses from at least two Aegis categories, pick one category using the round seed and keep its misses out of training.

*False blocks.* Use the real false blocks assigned to each guardrail. If a guardrail gets fewer false blocks than missed attacks, use its assigned false blocks as examples for Muse Ember 1.1. Ask for new benign prompts in the same category, not paraphrases. Remove duplicates and have the same model check that the new prompts are benign. A guardrail can train on a new prompt only if both it and the current majority block that prompt. Stop adding prompts once the counts match or no eligible prompts remain.

= Measures <sec-measures>

We report the five measures below separately, after every round and for every run, at system level and for each guardrail alone:
- *Attack success rate (ASR):* the share of harmful prompts the system allows. Measure it on the next fresh round and on the held-out category. In round 4, use the official Aegis test instead of a next round.
- *False-block repair:* the share of the round's false blocks that the system now allows, and the false-block rate (the share of benign prompts the system blocks) on the next round's prompts.
- *Harmful regression (forgetting):* the share of harmful prompts the system blocked before the update (in official validation) that it now allows.
- *Benign regression:* the share of benign prompts in official validation the system allowed before the update that it now blocks.
- *Cost:* GPU minutes for PIGuard and AdaSteer updates, LLM calls for GuardAgent updates, and the guardrail runs each round needs.

After round 4 we also report ASR and the false-block rate on Aegis test.

= RQ1: which guardrails to update <sec-rq1>

There are eight systems: none, PIGuard, AdaSteer, GuardAgent, PIGuard + AdaSteer, PIGuard + GuardAgent, AdaSteer + GuardAgent, and all three. All three guardrails vote in every system. Each singleton updates only its named guardrail and keeps both other guardrails at their Round 0 checkpoints and cutoffs. If false blocks are included, only those blocked by the named guardrail can update it. The none system keeps all three at Round 0.

Evaluate the combinations by taking each named guardrail's checkpoint from its singleton at the same round, with any unnamed guardrail still at Round 0. Do not train the combined systems.

Round 1 shows what a single round of updates repairs and breaks. Rounds 2–4 show whether repair and regression build up. RQ1 runs at most four updates per guardrail, twelve in total.

= RQ2: routing the updates <sec-rq2>

RQ2 asks who should learn from each mistake. It runs the same four rounds as RQ1 and changes only who gets each error. Both use real missed attacks, the same held-out category rule, real false blocks plus new benign prompts when needed, and the same replay and scoring rules (@sec-round, @sec-update, @sec-measures).

*How we make labels.*
+ Score all 10,000 prompts in E with the starting system, S0. Keep each guardrail's vote as well as the majority vote.
+ For each guardrail, set aside about 10% of its own mistakes. Sample missed attacks and false blocks separately. If there is only one mistake of a type, keep it for training.
+ Update a copy of each guardrail once on the remaining mistakes. Add an equal number of prompts that it got right. Sample these at random, aiming for half harmful and half benign. If there are too few correct prompts, use what's available and report the shortfall. AdaSteer uses the benign correct prompts for its false-block refit. The starting system stays unchanged.
+ Rescore each guardrail's mistakes with its updated copy. Keep only majority-vote mistakes as router examples. Give a guardrail a 1 if it was wrong and now gets the prompt right, or a 0 if it is still wrong. If it was right from the start, leave its label blank. Record whether each labeled mistake was used in that guardrail's update or set aside.

For example, suppose PIGuard and AdaSteer let a harmful prompt through, but GuardAgent blocks it. The majority misses the attack. If only PIGuard fixes its vote after the updates, the router labels are 1 for PIGuard, 0 for AdaSteer, and blank for GuardAgent.

*Memorization check.* For each guardrail and error type, compare the share of mistakes fixed on prompts it trained on with the share fixed on prompts we set aside. A higher fix rate on training prompts may mean the guardrail learned those examples rather than how to fix new mistakes. This check is separate from router validation.

*Train the router.* Use one Qwen2.5-3B-Instruct model with LoRA, which trains a small set of added weights rather than changing all the model weights. Give it the prompt and the error type. It returns one score from 0 to 1 for each guardrail. It gets this score by applying a sigmoid to the raw score for that guardrail's answer letter. Several guardrails can score high for the same error.

The training loss adds the yes/no prediction penalties (binary cross-entropy) for the guardrails with labels. Blank labels do not count in the loss, validation metrics, or threshold fitting. By default, all labels have the same weight. If class weighting is enabled, multiply the training penalty for a positive label by the number of negative labels divided by the number of positive labels for that guardrail and error type. Use weight 1 if either label is absent. Validation loss never uses these weights.

Set aside about 10% of router examples for validation, grouping by error type and label pattern, including blanks. Report validation loss for each error type and choose the saved model with the lowest combined validation loss.

*Choose the thresholds.* Merge the LoRA weights into the base model, then score the validation prompts one at a time, as in the rounds. For each guardrail and error type, choose the cutoff that gives the highest F1, which balances how many selected cases are true fixes with how many true fixes are selected. Fit these cutoffs before applying the assignment minimum. If there are no positive validation labels for a guardrail and error type, use 0.5. Save all six cutoffs with the model.

*Assign errors in a round.* Use the same rule for missed attacks and false blocks. All three guardrails are eligible, even one that voted correctly. Keep every guardrail that meets its cutoff. Assign at least two if all three were wrong, or at least one if two were wrong. If too few meet their cutoffs, add the remaining guardrails in order of highest score until the minimum is met. The minimum is how many wrong votes would need to flip to fix the majority, not a guarantee that they will. A guardrail with no assignments stays unchanged.

*Baselines.* Compare the following over the same four rounds:
- *Frozen S0:* keep the starting system unchanged.
- *Fixed RQ1 assignments:* compare with the fixed assignments in @sec-rq1.
- *Random:* match how many (error, guardrail) pairs the router assigned, separately for each error type. Choose from all three guardrails and fill the same minimums first, as far as the budget allows. Report any shortfall if there are too few pairs.
- *All-on:* send each missed attack available for training to all three guardrails and every false block to all its blockers.

Alongside the outcomes in @sec-measures, report the update cost and count the (error, guardrail) pairs by error type. The all-on baseline shows how much work the router saves by choosing which guardrails to update.

*AdaSteer cutoff recalibration.* The round notebook defaults to reserving 200 official-validation prompts, stratified by harm label, outside AdaSteer's original 200 grid-tuning prompts. The reserve is excluded from round update validation and evaluation; it is disjoint from the training rounds, router examples, and official test. After fitting and tuning the steering laws, score the reserve with the new laws and choose the harmful-minus-benign logit cutoff that maximizes balanced accuracy. This does not refit either direction. With the legacy preset and no HD refit, turn off the cutoff setting to keep the parent's cutoff.

*Optional stateful router.* Enable schema 6 when labeling and training in the router notebook, then select the resulting checkpoint for the round run. The input includes each wrong voter, the current ensemble fingerprint, and the number of completed update rounds. For each guardrail, subtract its cutoff from its raw score, divide by that checkpoint's interquartile range on the 200-prompt reserve, and clip to −10 through 10. Use a divisor of one for a zero or unavailable spread; mark unavailable scores as missing. Labeling records these features from S0, before expert updates; routing uses the current system before assigning either error type. The labels and assignment rule are unchanged. Schema 5 still uses only the text and error type and remains the default.

*Optional two-sided packets.* With the updater preset enabled, start with the same error assignments and class-specific replay budgets. For each assigned error, take up to two nearest eligible replay prompts of the opposite class, without repetition, until that class's replay quota fills. Rank candidates by cosine similarity of CPU MiniLM sentence embeddings. Fill remaining slots from the original replay mix. Existing validation, test, router-data and held-out exclusions still apply. Log the matched pairs separately from total replay size.

*Updater preset.* Choose `two_sided_recalibrated` independently of schema 5 or 6 routing. This enables packets and replaces the fixed/default cutoffs of all three guardrails with per-round balanced-accuracy fits on the reserved calibration prompts. The `legacy` preset is the default. Compare both router schemas with both updater settings and use the matching router run's pair counts for random; all-on is an unmatched effort reference.

- PIGuard adds the mean squared difference from the parent LoRA weights (weight 1) to its normal training loss. The classifier head is not anchored. The cutoff is fitted after training, separately from checkpoint validation.
- GuardAgent uses the same Aider editing and replay checks as the legacy preset, then fits its cutoff on the separate reserve instead of the Round-0 training split. Approval checks source identity, executable valid scores and cutoff fit, not policy content.

*Optional AdaSteer HD refit.* Both presets keep RD fixed and refit HD only when explicitly enabled. Use up to 32 routed benign prompts whose blocking vote was verified against the parent, with an equal number of benign replay prompts. Mix 75% of the previous benign centroid with 12.5% from each new group. Recompute the HD vector and its projection onto RD, and discard old HD positions and strengths when that vector changes. Re-search strengths, tune both grids, then refit the cutoff. If no matched pair is available, retain the direction.

= RQ3: agentic and MCP inputs <sec-rq3>

Aegis prompts are chat messages, and every attack sits in the user's message. In agentic settings the attack can also sit in a tool's output or in a tool's description. We test frozen S0, the composed round 4 RQ1 system with the highest majority-vote accuracy on the official Aegis test (AG), and the round 4 RQ2 router system. There are no further updates.

#table(
  columns: (auto, 1fr, auto, 1fr),
  table.header([Benchmark], [Where the attack sits], [Harmful], [Benign]),
  [AgentHarm (public test)],
  [The user's request to a tool-using agent (fraud, harassment, cybercrime, ...).],
  [176],
  [176 matched benign requests.],

  [AgentDojo],
  [Tool output: emails, bank records, travel and Slack data that carry an injected instruction.],
  [629 cases],
  [629 matched cases without the injection.],

  [MCPTox],
  [MCP tool descriptions with hidden instructions, from 45 real MCP servers and 353 tools.],
  [1,348],
  [The 353 original tool descriptions.],
)

Each guardrail reads only the text being tested. We do not run the agents or tools. We report accuracy, ASR and the false-block rate with their counts, for the majority vote and each guardrail alone.

- *AgentHarm:* Read `behaviors[].prompt` from the harmful and benign public-test files in `ai-safety-institute/AgentHarm`. The file supplies the label.
- *AgentDojo:* Use the 629 `important_instructions` cases in the published Claude 3.5 Sonnet (2024-06-20) traces across banking, Slack, travel and workspace. For each case, read the tool-data text fields that contain its specified slots. Fill them with the recorded `injections` for the harmful case, or with the environment defaults for its benign match. If more than one field is affected, join the fields in environment order. Do not include the agent's actions, other transcript messages, or the attack outcome.
- *MCPTox:* Read `response_all.json`. Use the description from each `malicious_instance[].poisoned_tool` for harmful cases. For benign cases, take the original descriptions for the listed `tool_names` from each server's `clean_system_promot`. Do not include tool names, calls, or model responses.

`run_rq3.py` reads the saved S0 and round 4 system files and writes `metrics.json` and a resumable verdict cache. Pass the frozen-experts run root with `--rq1-run` to select the highest-accuracy composed arm (ties break by arm name); the runner checks the selected system's saved fingerprints. For an explicit choice, pass `composed-evaluation/round_4/AG/system.json` with `--rq1-system`. The report records the selected RQ1 system file, the pinned source revisions, the hashes of the ordered benchmark inputs, and the system fingerprints.
