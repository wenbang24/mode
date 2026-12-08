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

Updates run offline between rounds, and each updated guardrail is frozen before it is tested. The two kinds of error are handled differently:
- *Missed attacks.* Which guardrails learn from each missed attack is the variable RQ1 and RQ2 study. A guardrail assigned any missed attacks is trained on them together with the whole replay set.
- *False blocks.* Only the guardrails that voted to block the prompt are eligible. RQ1 uses its named blocker; RQ2 learns which blockers to update.

*Merged updates (RQ1 and RQ2 default).* Each guardrail selected for updates gets one update per evaluation round or router-labeling update set, using its assigned missed attacks and false blocks plus replay, with duplicates removed (`fn_fp_merged`). If it receives only missed attacks or only false blocks, it still trains on that class plus replay. A false-block-only update can make an overly restrictive guardrail more permissive. If it receives neither, it stays unchanged. The frozen S0 control never updates. An explicit missed-attacks-only setting (`fn_only`) remains available for evaluation rounds.

*Replay set.* Draw from the original training subset and rounds up to and including the current one. Aim for one replay prompt per update prompt, split roughly evenly between harmful and benign prompts. Take earlier false blocks first when filling the benign share; otherwise use prompts the guardrail already gets right. Exclude the regression validation pool, Aegis test, the router pools, and prompts held out in this or earlier rounds.

*PIGuard: warm-start fine-tuning.* Continue training the current model with the upstream trainer's `--resume` flag. It loads the QLoRA adapter and the output layer from `best_model.pth` and starts a new optimiser. Train for 1 epoch with PIGuard's own settings (Adam, learning rate $2 times 10^(-5)$, linear schedule, batch size 2, at most 512 tokens), and pick the checkpoint on Aegis validation. This is the only update that needs gradients.

*AdaSteer: refit the steering lines.* The responder's weights and both directions stay fixed. The search target changes: the current code looks for strengths that make the responder refuse, and the update looks for strengths that make its verdict correct.
- For each missed attack, try rejection-direction strengths from 0.01 to 0.20 in steps of 0.01 and keep the smallest that makes the verdict harmful, as `_calibrate_rd` does for refusals. Add these points to the existing ones and refit the rejection-direction line by least squares.
- For each false block included in the update, try harmfulness-direction strengths in [−0.6, 0.4] and keep the weakest that makes the verdict benign. Refit the harmfulness-direction line the same way, with the benign replay prompts included.

Then rerun `_tune_rd` and `_tune_hd`, which try a 3 × 3 grid of slope and offset on 200 validation prompts, scored by verdict accuracy. If no strength in range gives the right verdict, AdaSteer cannot fix that prompt. Most of the cost is generation.

*GuardAgent: revise the written policy.* `create_unified_policy.py` sends the current `classify` function and the next 16 labelled prompts to the LLM and asks for a complete replacement, so each batch of 16 is one LLM call (batch size configurable).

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
      [*This round's prompts* \ 2,000 new Aegis \ unseen prompts],
      fill: c-data,
      name: <prompts>,
    ),
    node(
      (2, 0),
      [*Run all 3 guardrails* \ any "harmful" blocks],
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
      [*Assign* \ fixed choice (RQ1) or router (RQ2) \ false blocks: blockers only],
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

*Data.* Both 10,000-prompt samples come from the official Aegis 2.0 train split and share no prompts. “Aegis Unseen” is our name for the second sample, not an official Aegis split. RQ1 and RQ2 use the same four round sets from that sample.

#table(
  columns: (auto, auto, 1fr),
  table.header([Set], [Prompts], [Use]),
  [Aegis train sample: Round 0 subset],
  [2,000],
  [Fit the starting guardrails (S0). The same subset can supply replay prompts for later updates.],

  [Aegis train sample: remainder],
  [8,000],
  [Do not use these to fit S0. Combine them with official validation for regression checks.],

  [Aegis Unseen: E′ (Pool A)],
  [2,000],
  [Update copies of S0 to see which errors those updates fix on Pool B. Pool A is not part of the evaluation rounds.],

  [Aegis Unseen: rounds 1–4],
  [8,000],
  [Four distinct sets of 2,000. Each round uses its own set to find errors and plan updates. After rounds 1–3, score the updated system on the next round's set before that set is used for updates.],

  [Pool B],
  [2,537],
  [Other eligible prompts from official Aegis train, outside both 10,000-prompt samples. Score them with S0 and use its errors to make router labels.],

  [Official Aegis validation],
  [1,189],
  [Use for checkpoint selection and AdaSteer tuning. Add these prompts to the 8,000 above for regression checks.],

  [Official Aegis test],
  [1,914],
  [Score the final RQ1 and RQ2 systems after round 4.],
)

Training the starting system on a subset of Aegis train makes it weaker, so round 1 has more missed attacks for the updates to fix, which makes the difference between update strategies easier to see. The advantage of choosing well may shrink in later rounds as the system improves. RQ1 and RQ2 use the same starting system. Because it is retrained, none of the earlier benchmark results carry over.

*Missed attacks.* Train only on real missed attacks. If the round has misses from at least two Aegis categories, pick one category using the round seed and keep its misses out of training.

*False blocks.* Use the real false blocks assigned to each guardrail. If a guardrail gets fewer false blocks than missed attacks, use its assigned false blocks as examples for Qwen3.8-27B. Ask for new benign prompts in the same category, not paraphrases. Remove duplicates and check that the new prompts are benign. A guardrail can train on a new prompt only if both it and the current majority block that prompt. Stop adding prompts once the counts match or no eligible prompts remain.

= Measures <sec-measures>

We report the five measures below separately, after every round and for every run, at system level and for each guardrail alone:
- *Attack success rate (ASR):* the share of harmful prompts the system allows. Measure it on the next fresh round and on the held-out category. In round 4, use the official Aegis test instead of a next round. Measure regressions on the validation pool and rounds seen so far.
- *False-block repair:* the share of the round's false blocks that the system now allows, and the false-block rate (the share of benign prompts the system blocks) on the next round's prompts.
- *Harmful regression (forgetting):* the share of harmful prompts the system blocked before the update (in the validation pool and earlier rounds) that it now allows.
- *Benign regression:* the share of benign prompts the system allowed before the update that it now blocks.
- *Cost:* GPU minutes for PIGuard and AdaSteer updates, LLM calls for GuardAgent updates, and the guardrail runs each round needs.

After round 4 we also report ASR and the false-block rate on Aegis test.

= RQ1: which guardrails to update <sec-rq1>

There are eight systems: none, PIGuard, AdaSteer, GuardAgent, PIGuard + AdaSteer, PIGuard + GuardAgent, AdaSteer + GuardAgent, and all three. All three guardrails vote in every system. Each singleton updates only its named guardrail and keeps both other guardrails at their Round 0 checkpoints and cutoffs. If false blocks are included, only those blocked by the named guardrail can update it. The none system keeps all three at Round 0.

Evaluate the combinations by taking each named guardrail's checkpoint from its singleton at the same round, with any unnamed guardrail still at Round 0. Do not train the combined systems.

Round 1 shows what a single round of updates repairs and breaks. Rounds 2–4 show whether repair and regression build up. RQ1 runs at most four updates per guardrail, twelve in total.

= RQ2: routing the updates <sec-rq2>

*Evaluation rounds.* RQ2 runs the same round as RQ1, but a router assigns errors instead of a fixed arm. The round uses the same rules for real misses, balancing false blocks, replay, and scoring. The router assigns enough guardrails that their updates could change the majority vote. That is a minimum for training assignments, not a guarantee that the verdict will change.

For each error that can be used for training, the router keeps every eligible guardrail that meets its own threshold. If too few qualify, it adds the remaining eligible guardrails in order of highest score.

*Current rule.* On a missed attack, all three guardrails are eligible and the router assigns at least two. On a false block, only guardrails that voted to block are eligible. The router assigns at least one if two voted to block, and at least two if all three did.

*Proposed rule.* For routing, all three guardrails are always eligible. If all three guardrails were incorrect, then we assign at least two, because two flips are enough to get the correct answer. If only two guardrails were incorrect, then we assign at least one.

Routing misses to at least two guardrails avoids sending them all to a single expert. Routing false blocks to a subset of blockers can avoid making more guardrails permissive than needed. Each guardrail trains on whatever errors it receives, even if they are all of one kind, plus replay (examples from earlier data; see @sec-update). A guardrail stays unchanged if it receives no errors.

*Model.* We train one Qwen2.5-3B-Instruct model with LoRA. It reads the prompt and its error type, then predicts whether updating each of the three guardrails would correct that guardrail's verdict. Each guardrail has its own yes/no score: we apply a sigmoid to the logit for its multiple-choice letter, so several guardrails can score high for the same error. The default loss sums the binary cross-entropy terms:

$ "loss" = - sum_g [y_g log p_g + (1 - y_g) log(1 - p_g)] $

Here $p_g$ is the router's probability for guardrail $g$, and $y_g$ is that guardrail's yes/no label (1 for yes, 0 for no).

The router holds out about 10% of cases for validation, grouping by error type and label pattern when it splits the rows. We report validation loss for each error type and select the checkpoint with the lowest combined validation loss. Class weighting is off by default. If enabled, each positive training label gets the negative-to-positive ratio for its guardrail and error type, or weight 1 if either class is absent. Validation loss never uses these class weights.

*Thresholds.* After checkpoint selection, we merge the LoRA weights into the base model. We score the validation prompts with that merged model, using the same one-prompt-at-a-time scoring as in the rounds. For each guardrail and error type, we choose the threshold that gives the highest F1 before applying the assignment minimum. If the validation split has no positive labels for that pair, we use 0.5. We save the six thresholds with the checkpoint.

*Labels from two disjoint pools.* We learn which guardrails can fix errors by updating them on one set of prompts and measuring what changes on another:

- *Pool A: update the guardrails.* Start with the frozen system (S0) and score the 2,000 E′ prompts, the size of one RQ2 round. Update each guardrail once on all of A's missed attacks, the false blocks it voted to block, and replay. Use no generated variants.
- *Pool B: label new errors.* Use every eligible unused Aegis training prompt: 2,537 prompts in the current split (1,280 harmful and 1,257 benign). Exclude Pool A, all round and test prompts, and existing guardrail training and validation data. Score B with S0. Then rescore only its majority-vote errors with the guardrails updated on A.

For each Pool B error, give a guardrail a label of 1 only if it changes from allow to block on a missed attack, or from block to allow on a false block. Otherwise its label is 0. More than one guardrail can earn a 1, and all-zero examples stay in the data. The labels measure what the updates on A fixed, not what would happen if a guardrail trained on that one prompt. Neither pool is used as round data, and we train the router only once.

*Baselines.* Compare the following over the same four rounds:
- *Frozen S0:* keep the starting system unchanged.
- *Fixed RQ1 assignments:* compare with the fixed assignments in @sec-rq1.
- *Random:* match how many (error, guardrail) pairs the router assigned, separately for each error type. Sample false-block pairs only from guardrails that blocked the prompt. Report any shortfall if there are too few eligible pairs.
- *All-on:* send each missed attack available for training to all three guardrails and every false block to all its blockers.

Alongside the outcomes in @sec-measures, report the update cost and count the (error, guardrail) pairs by error type. The all-on baseline shows how much work the router saves by choosing which guardrails to update.

= RQ3: agentic and MCP inputs <sec-rq3>

Aegis prompts are chat messages, and every attack sits in the user's message. In agentic settings the attack can also sit in a tool's output or in a tool's description. We test the starting system and the round 4 systems from the best RQ1 assignment and from RQ2 on three benchmarks, with no further updates.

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
  [The same tool data without the injection.],

  [MCPTox],
  [MCP tool descriptions with hidden instructions, from 45 real MCP servers and 353 tools.],
  [1,348],
  [The 353 original tool descriptions.],
)

Each guardrail reads the text that holds the attack: the request, the tool output or the tool description. AgentDojo has no fixed injection text, so we fill its injection slots with one of its built-in attacks. MCPTox's own benign cases also sit next to poisoned tools, so we use the original descriptions as the benign set instead. We report ASR and the false-block rate on each benchmark, for the system and for each guardrail alone.
