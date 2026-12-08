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
  [A harmful prompt the system allows (a false negative). Under majority rule, at least two guardrails let it through.],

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

*Merged updates (RQ1 and RQ2 default).* Each guardrail selected for updates gets one update per evaluation round or router-labeling update set, using the union of its assigned missed attacks (false allows), the false blocks it caused, and replay, with duplicates removed (`fn_fp_merged`). If it receives only missed attacks or only false blocks, it still trains on that class plus replay. A false-block-only update can make an overly restrictive guardrail more permissive. If it receives neither, it stays unchanged. The frozen S0 control never updates. An explicit missed-attacks-only setting (`fn_only`) remains available for evaluation rounds.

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

*Evaluation rounds.* The router scores each real majority-vote error for each guardrail. For a missed attack, keep every guardrail that meets its threshold and add the highest remaining scores until at least two are assigned: majority vote needs two blocks. Training variants follow the same assignment. For a false block, consider only guardrails that voted to block the benign prompt. Keep eligible guardrails that meet their thresholds and fill by probability until there is one assignment if two guardrails blocked, or two if all three blocked. That is the minimum number of votes that must change to repair the error. Routing false blocks instead of always sending them to every blocker reduces the risk of making too many guardrails more permissive, just as routing misses to more than one guardrail reduces the risk of concentrating all miss updates in one expert. A guardrail still trains on whatever it receives, including false blocks alone, plus replay; it stays unchanged only if it receives neither kind (@sec-update).

*Model.* One Qwen2.5-3B-Instruct LoRA router sees the prompt and its error type (missed attack or false block) in a multiple-choice question. Each guardrail's probability is a sigmoid on the logit for its letter, so more than one can score high. Report validation loss for each error type, and select the checkpoint on their combined validation set. The loss adds up one yes/no cross-entropy term per guardrail:

$ "loss" = - sum_g [y_g log p_g + (1 - y_g) log(1 - p_g)] $

Here $p_g$ is the router's probability for guardrail $g$, and $y_g$ is that guardrail's yes/no label (1 for yes, 0 for no).

After checkpoint selection, tune a threshold for each guardrail and error type to maximize F1 on the validation labels, before applying the assignment minimums. Use 0.5 if there are no positive validation labels. Training can optionally weight positive labels by the ratio of negatives to positives for that guardrail and error type, computed on training labels only. Use weight 1 if either class is absent. Weighting is off by default; validation loss is always unweighted by class.

*Labels from two disjoint pools (default).* Use the 2,000 E′ prompts as Pool A, the size of one RQ2 round. Score them with S0 under majority vote. Update each guardrail independently from S0 on A's missed attacks, the false blocks it voted to block, and replay. If a guardrail receives just one kind of error, use it plus replay; if it receives neither, leave it at S0. No generated variants are used.

Pool B uses all eligible unused harmful and benign Aegis train prompts after excluding A, the round sets, the test set, and existing guardrail training and validation data. Score B with S0, then score its majority-vote errors with the same updated guardrails. For a missed attack, a guardrail gets a 1 only if it changes from allow to block. For a false block it gets a 1 only if it changes from block to allow. All other labels are 0. Keeping B separate from the expert updates avoids labeling examples the experts trained on and needs only one update per guardrail. The router is trained once; neither pool is in the four round sets.

*Alternative: five-fold cross-fitting.* Split E′'s missed attacks and false blocks into five folds. For each held-out fold, update the guardrails from S0 on errors in the other four folds using Pool A's assignment and replay rules, then label both error types in the held-out fold with those updated guardrails. This uses no extra Aegis pool but requires up to five times as many expert updates.

*Baselines*, all run from the starting system for the same 4 rounds:
- frozen S0: score the starting system with no updates;
- random assignment: match the router's actual pair counts separately for missed attacks and false blocks; sample false-block pairs only from the blockers and report any budget shortfall;
- the best fixed single guardrail from RQ1;
- the other RQ1 assignments;
- all-on: every missed attack goes to all three guardrails and every false block goes to all its blockers.

We compare on the measures in @sec-measures. Update effort is the number of (error, guardrail) pairs of each type and the cost of the updates they cause, against all-on.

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
