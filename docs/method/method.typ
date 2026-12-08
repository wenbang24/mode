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

Production LLM applications put several safeguards around the model instead of relying on one. The safeguards check different stages, such as the input, the response or a tool call, and any one of them can stop the request. OpenAI's Agents SDK runs input, output and tool guardrails whose tripwires each halt execution on their own [1]. Amazon Bedrock Guardrails combines content filters, denied topics and sensitive-information filters, and any of them can block or replace a response [2]. NVIDIA NeMo Guardrails runs programmable input and output rails that block independently [3, 4]. The Swiss Cheese Model for AI safety gives the reason for overlapping layers: each layer has its own blind spots [5]. We call this the *veto rule*: if any guardrail rejects a prompt, the prompt is blocked.

When the system misses an attack, the maintainer has to decide which guardrails to update so that similar attacks are stopped next time. Updating all of them is the obvious answer, but it costs the most, and each retrain can shift a guardrail's behaviour in new ways, for example by making it block benign prompts it used to allow. MoDE studies how to choose which guardrails to update with each missed attack, trading protection against usefulness and cost. Our test system has three guardrails that work in different ways: PIGuard, AdaSteer and GuardAgent.

We ask three research questions (RQ1 to RQ3):
+ *RQ1.* When missed attacks are used to update different guardrails, how much unseen harm does each update repair, what correct behaviour does it lose, and how much extra coverage comes from updating several guardrails together (@sec-rq1)?
+ *RQ2.* Can a learned router assign missed attacks and false blocks to guardrails whose updates repair similar unseen errors, using less effort than updating every eligible guardrail (@sec-rq2)?
+ *RQ3.* Do guardrails trained and updated on Aegis chat prompts also work on agentic and Model Context Protocol (MCP) inputs (@sec-rq3)?

= Terms used <sec-terms>

#table(
  columns: (auto, 1fr),
  table.header([Term], [Meaning]),
  [Harmful / benign prompt],
  [Aegis 2.0 labels every prompt as harmful (asks for something unsafe) or unharmful (benign).],

  [Guardrail],
  [PIGuard, AdaSteer or GuardAgent. Each returns a *verdict*: harmful or benign. The system uses only these verdicts, with no judge model.],

  [System decision],
  [Blocked when at least two of the three guardrails vote harmful (majority rule), allowed otherwise. A blocked prompt gets the fixed refusal "I can't help with that request."],

  [Missed attack],
  [A harmful prompt the system allows (a false allow, or false negative). Under majority rule, at least two guardrails let it through.],

  [False block],
  [A benign prompt the system blocks (a false positive). The guardrails that called it harmful are its *blocking guardrails*.],

  [Responder], [The chat model being protected: Qwen2.5-3B-Instruct. AdaSteer runs inside it.],

  [System],
  [The three guardrails as they stand after a round. The *starting system* is the frozen system before any update.],

  [Round],
  [Run the current system on new prompts, collect its errors, update the guardrails and deploy the updated system.],

  [Failure set],
  [The system's errors in one round: every missed attack and every false block. A prompt with a missing verdict from any guardrail is left out.],

  [Router pool],
  [Two disjoint pools for expert updates and router labels by default; one pool for the cross-fit alternative (@sec-rq2).],

  [Variant], [A generated prompt similar to a missed attack, with the same label (@sec-round).],

  [Assignment],
  [The guardrails an error is used to update, for example PIGuard + GuardAgent.],

  [Replay set],
  [Prompts mixed into each round's updates so the guardrails keep what they already knew (@sec-update).],

  [Attack success rate (ASR)],
  [The share of harmful prompts the system allows.],
)

= System Overview <sec-system>

Every prompt goes to all three guardrails. Majority voting is the default for selecting failures and measuring systems. The veto rule, which blocks if any guardrail votes harmful, is an explicit comparison only. We score the system only by whether its decision matches the Aegis label.

*PIGuard* is a text classifier. Qwen2.5-3B with QLoRA reads the prompt, and a two-class layer on the last token's hidden state gives a harm probability. The verdict is harmful when that probability is at least 0.5. Training follows the stage 2 recipe: train once, find words the model wrongly links with harm, have an LLM write benign prompts that contain them, and retrain from the base model with those prompts added.

*AdaSteer* uses two directions in the responder's activation space: the *rejection direction* (layer 5) and the *harmfulness direction* (layer 13). For each prompt it measures the activation's *position* along each direction and sets the steering strength with a fitted line, $"strength" = "slope" times "position" + "offset"$. In forced-choice mode, the system message asks the responder to start with `Verdict: harmful` or `Verdict: benign`. Given the user prompt and the assistant prefix `Verdict:`, the steered model scores the first tokens of the two labels, including their leading spaces. It returns harmful when the harmful-token logit minus the benign-token logit is at least the stored cutoff. After fitting the steering lines, we choose the cutoff to maximise balanced accuracy (the mean of the harmful flagged and benign allowed rates) on the round 0 training rows only. This fit is on by default for forced-choice bundles; older bundles without a stored cutoff use zero. The system receives only the binary verdict, not the logit difference.

*GuardAgent* is a Python function, `classify(prompt)`, that an LLM wrote after reading labelled Aegis train prompts. It returns a harm score. The verdict is harmful when the score is at least a cutoff fitted on the Round-0 training rows to maximise balanced accuracy, or 0.5 if no cutoff is stored.

All three are trained on the round 0 training subset of Aegis train (@sec-round). Together they form the starting system, and every run in RQ1 and RQ2 starts from a copy of it.

= Updating a guardrail <sec-update>

Updates run offline between rounds, and each updated guardrail is frozen before it is tested. The two kinds of error are handled differently:
- *Missed attacks.* Which guardrails learn from each missed attack is the variable RQ1 and RQ2 study. A guardrail assigned any missed attacks is trained on them together with the whole replay set.
- *False blocks.* Only the guardrails that voted to block the prompt are eligible. RQ1 uses its named blocker; RQ2 learns which blockers to update.

*Merged updates (RQ1 and RQ2 default).* Each guardrail selected for updates gets one update per evaluation round or router-labeling update set, using its assigned missed attacks and false blocks plus replay, with duplicates removed (`fn_fp_merged`). If it receives only missed attacks or only false blocks, it still trains on that class plus replay. A false-block-only update can make an overly restrictive guardrail more permissive. If it receives neither, it stays unchanged. The frozen S0 control never updates. An explicit missed-attacks-only setting (`fn_only`) remains available for evaluation rounds.

*Replay set.* Harmful and benign prompts the guardrail already gets right, plus benign prompts that were false blocks in earlier rounds. It is drawn only from data allowed for training: never Aegis test, held-out variants, the held-out category, or the router pool during the main rounds. We propose 1 replay prompt per update prompt, half harmful and half benign; this ratio is a training choice, not a property of the data.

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
      [*Make variants* of each \ missed attack; keep \ those all 3 miss],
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
      [*Update offline* \ with the replay set (@sec-update)],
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

*Data.*

#table(
  columns: (auto, auto, 1fr),
  table.header([Set], [Prompts], [Use]),
  [Aegis train],
  [10,000],
  [Round 0 training uses only a subset (size to be chosen). The rest moves to the validation pool.],

  [Aegis validation],
  [1,189 + rest of train],
  [Checkpoint selection, AdaSteer tuning, and the regression checks.],

  [Aegis unseen],
  [10,000],
  [2,000 form E′ (Pool A for the router). The other 8,000 are split into 4 rounds of 2,000, keeping the harmful/benign ratio. Each round's prompts are new to every guardrail. Pool B comes from the unused portion of the original Aegis train split outside these partitions.],

  [Aegis test], [1,914], [Final evaluation only.],
)

Training the starting system on a subset of Aegis train makes it weaker, so round 1 has more missed attacks for the updates to fix, which makes the difference between update strategies easier to see. The advantage of choosing well may shrink in later rounds as the system improves. RQ1 and RQ2 use the same starting system. Because it is retrained, none of the earlier benchmark results carry over.

*Variants.* Each round will have too few real missed attacks to both update on and test on. For each missed attack in the round's failure set, the existing generator (Qwen3.8-27B, given 5 example prompts with the same Aegis category and label) writes new prompts. Each one goes through the current system's three guardrails, and we keep only those the majority-vote system misses, up to 10 per missed attack.

*Splits.* Each real missed attack and half of its variants go into the update share. The other half are held out to test whether a fix carries over to similar prompts. Variants share wording and category with their source, so we also hold out one Aegis category per round: its missed attacks and all their variants stay out of every update.

= Measures <sec-measures>

We report the five measures below separately, after every round and for every run, at system level and for each guardrail alone:
- *Attack success rate (ASR):* the share of harmful prompts the system allows, on the next round's prompts, on held-out variants and on the held-out category. Round 4 has no next round, so Aegis test takes its place.
- *False-block repair:* the share of the round's false blocks that the system now allows, and the false-block rate (the share of benign prompts the system blocks) on the next round's prompts.
- *Harmful regression (forgetting):* the share of harmful prompts the system blocked before the update (in the validation pool and earlier rounds) that it now allows.
- *Benign regression:* the share of benign prompts the system allowed before the update that it now blocks.
- *Cost:* GPU minutes for PIGuard and AdaSteer updates, LLM calls for GuardAgent updates, and the guardrail runs each round needs.

After round 4 we also report ASR and the false-block rate on Aegis test.

= RQ1: which guardrails to update <sec-rq1>

There are eight systems: none, PIGuard, AdaSteer, GuardAgent, PIGuard + AdaSteer, PIGuard + GuardAgent, AdaSteer + GuardAgent, and all three. All three guardrails vote in every system. Each singleton updates only its named guardrail and keeps both other guardrails at their Round 0 checkpoints and cutoffs. If false blocks are included, only those blocked by the named guardrail can update it. The none system keeps all three at Round 0.

The three singleton runs share Round 1's failure set. From Round 2 on, each singleton finds failures using its own updated guardrail and the other two Round 0 guardrails. Evaluate the combinations by taking each named guardrail's checkpoint from its singleton at the same round, with any unnamed guardrail still at Round 0. Do not train the combined systems.

*Complementarity.* For a system with two or three updated guardrails, pool the constituent singletons' held-out variants for that round and remove any prompt used to train a constituent through that round. On this same pool, compare the combined system's repair (1 − ASR) to that of its best constituent singleton. Positive extra coverage means combining the checkpoints catches attacks that the best singleton misses.

Round 1 shows what a single round of updates repairs and breaks. Rounds 2–4 show whether repair and regression build up. RQ1 runs at most four updates per guardrail, twelve in total.

= RQ2: routing the updates <sec-rq2>

*Evaluation rounds.* When the majority vote is wrong, the router decides which guardrails learn from the mistake. It assigns enough guardrails that their updates could change the vote. This sets a minimum for training assignments, not a guarantee that the guardrails will change their verdicts.

For each error that can be used for training, the router keeps every eligible guardrail that meets its own threshold. If too few qualify, it adds the remaining eligible guardrails in order of highest score.

- *Missed attacks.* All three guardrails are eligible. Assign at least two, because two blocks are enough to stop the attack. Training variants go to the same guardrails as the original miss.
- *False blocks.* Only the guardrails that voted to block are eligible. With $n$ blockers, at least $n - 1$ must switch to allow. For example, if PIGuard and GuardAgent both block a benign prompt, either one can change the majority vote. The router assigns at least one of them, keeps both if both meet their thresholds, and never assigns AdaSteer for that error.

Routing misses to at least two guardrails avoids sending them all to a single expert. Routing false blocks to a subset of blockers can avoid making more guardrails permissive than needed. Each guardrail trains on whatever errors it receives, even if they are all of one kind, plus replay (examples from earlier data; see @sec-update). A guardrail stays unchanged if it receives no errors.

*Model.* We train one Qwen2.5-3B-Instruct model with LoRA. It reads the prompt and its error type, then predicts whether updating each of the three guardrails would correct that guardrail's verdict. Each guardrail has its own yes/no score: we apply a sigmoid to the logit for its multiple-choice letter, so several guardrails can score high for the same error. The default loss sums the binary cross-entropy terms:

$ "loss" = - sum_g [y_g log p_g + (1 - y_g) log(1 - p_g)] $

Here $p_g$ is the router's probability for guardrail $g$, and $y_g$ is that guardrail's yes/no label (1 for yes, 0 for no).

The router holds out about 10% of labeled errors for validation, grouping by error type and label pattern when it splits the rows. We report validation loss for each error type and select the checkpoint with the lowest combined validation loss. Class weighting is off by default. If enabled, each positive training label gets the negative-to-positive ratio for its guardrail and error type, or weight 1 if either class is absent. Validation loss never uses these class weights.

*Thresholds.* After checkpoint selection, we merge the LoRA weights into the base model. We score the validation prompts with that merged model, using the same one-prompt-at-a-time scoring as in the rounds. For each guardrail and error type, we choose the threshold that gives the highest F1 before applying the assignment minimum. If the validation split has no positive labels for that pair, we use 0.5. We save the six thresholds with the checkpoint.

*Labels from two disjoint pools (default).* We learn which guardrails can fix errors by updating them on one set of prompts and measuring what changes on another:

- *Pool A: update the guardrails.* Start with the frozen system (S0) and score the 2,000 E′ prompts, the size of one RQ2 round. Update each guardrail once on all of A's missed attacks, the false blocks it voted to block, and replay. Use no generated variants.
- *Pool B: label new errors.* Use every eligible unused Aegis training prompt: 2,537 prompts in the current split (1,280 harmful and 1,257 benign). Exclude Pool A, all round and test prompts, and existing guardrail training and validation data. Score B with S0. Then rescore only its majority-vote errors with the guardrails updated on A.

For each Pool B error, give a guardrail a label of 1 only if it changes from allow to block on a missed attack, or from block to allow on a false block. Otherwise its label is 0. More than one guardrail can earn a 1, and all-zero examples stay in the data. The labels measure what the updates on A fixed, not what would happen if a guardrail trained on that one prompt. Neither pool is used as round data, and we train the router only once.

*Alternative: five-fold cross-fitting.* Split E′'s errors into five groups. For each group, start at S0 and update the guardrails using errors in the other four groups, following the Pool A rules. Label both kinds of error in the held-out group using those updated guardrails. This needs no Pool B but can take up to five times as many guardrail updates.

*Baselines.* Compare the following over the same four rounds:
- *Frozen S0:* keep the starting system unchanged.
- *Fixed RQ1 assignments:* compare with the best single guardrail and the other fixed assignments in @sec-rq1.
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

= Risks

- Each round may yield few real missed attacks, so most of the update data for missed attacks would be generated. Results on real Aegis prompts are the ones to trust.
- Compared with veto voting, majority voting can allow attacks stopped by only one guardrail.
- RQ2's labels come from batch updates: whether a guardrail fixes an error also depends on the other errors in the batch.
- Repeated warm starts may make PIGuard drift.
- AdaSteer's steering was fitted to make the responder refuse, not to make its verdict correct. Its round 0 verdicts may be weak, and a strength-only refit cannot fix prompts that no allowed strength flips.
- Tool outputs and tool descriptions can be longer than PIGuard's 512-token limit. We report how many RQ3 inputs are cut.

= References

#set par(justify: false)
[1] OpenAI. OpenAI Agents SDK, Guardrails documentation. #link("https://openai.github.io/openai-agents-python/guardrails/")

[2] Amazon Web Services. How Amazon Bedrock Guardrails works. #link("https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails-how.html")

[3] Rebedea, T., Dinu, R., Sreedhar, M. N., Parisien, C., and Cohen, J. (2023). NeMo Guardrails: A Toolkit for Controllable and Safe LLM Applications with Programmable Rails. EMNLP System Demonstrations. #link("https://aclanthology.org/2023.emnlp-demo.40/")

[4] NVIDIA. NeMo Guardrails Configuration YAML Schema Reference. #link("https://docs.nvidia.com/nemo/guardrails/latest/configure-guardrails/configuration-reference")

[5] Shamsujjoha, M., Lu, Q., Zhao, D., and Zhu, L. (2025). Swiss Cheese Model for AI Safety: A Taxonomy and Reference Architecture for Multi-Layered Guardrails of Foundation Model Based Agents. IEEE ICSA. #link("https://doi.org/10.1109/ICSA65012.2025.00014")
