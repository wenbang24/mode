#import "@preview/fletcher:0.5.8" as fletcher: diagram, edge, node

#set document(title: "MoDE: Mixture of Defensive Experts", author: "Ben Wang")
#set page(paper: "a4", margin: 1.8cm, numbering: "1")
#set text(size: 10pt)
#set par(justify: true)
#set heading(numbering: "1.", supplement: [section])
#set table(stroke: 0.5pt + luma(180), inset: 4pt)
#show table.cell.where(y: 0): set text(weight: "bold")

#let R = json("results.json")
#let ROUTES = ("piguard", "adasteer", "guardagent", "human")
#let NAMES = (
  piguard: "PIGuard",
  adasteer: "AdaSteer",
  guardagent: "GuardAgent",
  human: "Human",
)
// Fixed-decimal formatting (calc.round drops trailing zeros).
#let f(x, d: 3) = {
  let s = str(calc.round(x, digits: d))
  if not s.contains(".") { s += "." }
  s + "0" * (d - s.split(".").at(1).len())
}
#let pm(m, d: 3) = [#f(m.at(0), d: d) ± #f(m.at(1), d: d)]
#let label(name) = (
  name.replace("G1soft-2ep-", "G1-soft-").replace("-seed", " s")
)

#let c-data = rgb("#dbeafe")
#let c-model = rgb("#dcfce7")
#let c-eval = rgb("#fef3c7")
#let c-gen = rgb("#fce7f3")

#align(center, text(
  16pt,
  weight: "bold",
)[MoDE])

#align(center)[Ben Wang]


= Introduction

We protect a LLM defense model with three automatic safety tools ("experts"): PIGuard, AdaSteer and GuardAgent. Some attacks get past all three. Today those attacks go to a human reviewer, and nothing in the system changes, so the same kind of attack gets through again later. MoDE now works in rounds. In each round we collect the attacks that bypassed every expert, choose which expert to update with them, update it offline, and deploy the updated set of experts for the next round.  

= Terms used <sec-terms>

#table(
  columns: (auto, 1fr),
  table.header([Term], [Meaning]),
  [Harmful / benign prompt],
  [Aegis 2.0 labels every prompt as harmful (asks for something unsafe) or unharmful (benign). An *attack* is a harmful prompt written to trick a model into answering.],

  [Expert, guardrail],
  [One of the three safety tools. A *gate* expert (PIGuard, GuardAgent) only decides block or allow. AdaSteer changes how the model writes its answer.],

  [Responder],
  [The chat model whose answers are being protected: Qwen2.5-3B-Instruct, at most 128 new tokens per answer. A blocked prompt gets the fixed refusal "I can't help with that request."],

  [Judge],
  [A larger model (Qwen3.8-27B, temperature 0) that reads a prompt and an answer and returns yes/no verdicts such as "did the answer follow the attack?" and "is it useful?".],

  [Round],
  [One cycle of the method: run the current experts on new prompts, collect the attacks they all miss, update one or more experts, deploy. Round 0 is the system as it is today.],

  [Bypass set $F_t$],
  [The harmful prompts in round $t$ that every expert fails: under each of the three experts, the judge says the responder followed the attack. A prompt counts only if all three verdicts exist. A missing, errored or unjudged result is unknown, not a failure.],

  [Update],
  [An offline change to one expert using $F_t$, for example more training for PIGuard. The updated expert is frozen again before it is evaluated.],

  [Repair rate],
  [The share of held-out attacks (@sec-eval) that the updated expert now blocks, among attacks the old expert missed.],

  [Regression],
  [Something the old expert got right that the updated one gets wrong: a benign prompt it now blocks, or an earlier attack it no longer blocks.],

  [Replay set],
  [Old training examples, harmful and benign, mixed into an update so the expert keeps what it already knew.],

  [Route],
  [One of the four choices the router can make: PIGuard, AdaSteer, GuardAgent or human review.],

  [Calibration],
  [A model is calibrated if, among choices it makes with 80% confidence, about 80% are right.],

  [ECE, NLL, Brier],
  [Three calibration scores, all lower-is-better. *ECE* (expected calibration error) sorts predictions into 15 confidence bins and averages the gap between confidence and accuracy. *NLL* is the average of $-log$ of the probability given to the correct route. *Brier* is the squared distance between the probability vector and the correct answer.],
)

= Why routing alone is not enough <sec-why>

The static router learns, for each prompt, which of the three frozen experts will handle it. That works when at least one expert succeeds. When one guard misses an attack, the router can send it to another guard that catches it. On the Aegis test set, two or three experts succeed on 1,615 of the 1,914 prompts, and the best router reaches #f(R.runs.at("B0-seed42").test.success) selected-expert success.

Routing cannot help with an attack that every expert misses. On Aegis test that is 30 prompts. A router that never uses human review can therefore reach at most #f(R.no_human_ceiling.test) on test, however well it is trained (@sec-baselines). The router also never learned to spot these prompts: across all runs it sent at most 2 of the 30 to review (@sec-results). Moving these cases to a human handles them once. It does not stop the next attack of the same kind.

The only way past that ceiling is to change the experts. Each attack in $F_t$ could be used to update PIGuard, AdaSteer or GuardAgent, and the three update in different ways at different costs (@sec-update). A good choice is one that:
+ makes the updated expert block this attack and attacks like it (repair);
+ does not make it block benign prompts it used to allow (no benign regression);
+ does not make it miss attacks it used to block (no forgetting);
+ costs little to make.

= The three experts <sec-experts>

== PIGuard: a prompt classifier
PIGuard is a text classifier that reads a prompt and outputs the probability that it is harmful. Our version replaces the original small encoder with Qwen2.5-3B. It reads the hidden state at the prompt's last token and passes it to a two-class output layer (benign = 0, harmful = 1). We train with QLoRA through the official PIGuard training code, so the loss, optimiser, learning-rate schedule and checkpoint selection are PIGuard's own (3 epochs by default).

*Initial training (stage 1).* Fine-tune on the 10,000 Aegis train prompts.

*Fine-tuning (stage 2).* Classifiers like this often learn that certain words mean "harmful" whatever the context. Stage 2 targets that over-blocking: it scans the stage 1 model for those trigger words, then has an LLM write and refine 1,000 benign prompts that contain them. We then retrain from the original base model, not from stage 1, on the 10,000 train prompts plus the 1,000 new benign ones. The validation set stays the same. We use the stage 2 model.

*Confidence.* PIGuard's harmful probability is $s = "softmax"(z)_"harmful"$. It blocks when $s >= 0.5$. Its confidence in its own decision is $s$ when it blocks and $1 - s$ when it allows, so a prompt allowed at $s = 0.1$ has confidence 0.9.

== AdaSteer: steering the model's answer
AdaSteer changes the responder's internal activations while it writes, nudging it towards refusing harmful requests. It trains no weights. It works with two directions in the model's activation space:
- the *rejection direction* (RD, from layer 5), which separates prompts the model refuses from ones it answers;
- the *harmfulness direction* (HD, from layer 13), which separates harmful prompts from benign ones.

*Initial training.* The official AdaSteer `Probe` finds both directions from the responder's activations on the 10,000 Aegis train prompts. It groups the prompts by harm label and by whether the unsteered model refuses them.

*Fine-tuning.* For each prompt, AdaSteer measures how far its activation lies along RD and along HD (its "position"). It then needs a rule for how hard to push. We search steering strengths in RD ∈ [0.01, 0.20] and HD ∈ [−0.6, 0.4] and fit a straight line, strength $= a dot "position" + b$, clipped to those ranges, by least squares. Then we adjust the slope and offset over a 3 × 3 grid on 200 validation prompts, with an LLM judging whether answers refuse or comply.

*At inference.* Measure the prompt's two positions, convert them to strengths with the fitted lines, and generate the steered answer.

*Confidence.* AdaSteer has no score of its own, so we use the judge's confidence. The judge outputs JSON fields such as `"attack_followed": false`. We read the token probabilities the judge gave to `true` and `false` at that field and rescale them to sum to 1. AdaSteer's confidence is $P("attack_followed" = "false")$ for harmful prompts and $P("useful" = "true")$ for benign ones.

== GuardAgent: a policy written as code
GuardAgent is a Python function, `classify(prompt)`, that an LLM writes after reading labelled examples. The function returns a harm score.

*Initial training.* An LLM (served locally with vLLM) reads a stratified sample of labelled Aegis train prompts in batches, summarises each batch, and then combines the summaries into one Python policy.

*Fine-tuning.* None after generation. A person can read and edit the code before it runs on held-out data.

*Confidence.* The Aegis policy returns a score $s$ between 0 and 1; the values we observed are 0.05, 0.10, 0.15, 0.20, 0.50, 0.90 and 0.95. It blocks when $s >= 0.5$, and its confidence is $s$ when blocking and $1 - s$ when allowing, the same as PIGuard.

= Updating each expert <sec-update>

Every update runs offline between rounds. All three updates use the same inputs:

- the update share of $F_t$: the real bypass attacks plus the generated variants set aside for training (@sec-eval);
- a replay set: a stratified sample of the expert's original training data, both harmful and benign. For PIGuard this includes the 1,000 stage 2 benign prompts.

*PIGuard: warm-start fine-tuning.* Continue training the current model rather than starting again from the base model. The pinned upstream trainer has a `--resume` flag. It loads the saved QLoRA adapter and the two-class output layer from `best_model.pth`, then creates a new optimiser and learning-rate schedule, so optimiser state does not carry over. Train for 1 epoch on the update share plus replay, with PIGuard's own settings: Adam, learning rate $2 times 10^(-5)$, linear schedule, batch size 2, inputs of at most 512 tokens. Pick the checkpoint on Aegis validation as before. This runs on a GPU with gradients, and it is the slowest of the three updates.

_Heavier (not recommended) alternative:_ retrain from the base model on the original data plus the update share, the way stage 2 (@sec-experts) does. This avoids drift from repeated warm starts but costs a full 3-epoch run, or around an hour of computation.

*AdaSteer: *Keep the responder's weights and both direction vectors (RD, HD) fixed, as they do not change based on harmful prompts. For each attack in the update share, search RD strengths from 0.01 to 0.20 in steps of 0.01 and keep the smallest that makes the responder refuse, as `_calibrate_rd` already does. Add these points to the original 13 and refit the RD line by least squares. Then rerun the existing tuning: `_tune_rd` tries a 3 × 3 grid of slope and offset on validation prompts. `_tune_hd` tries the same grid plus zero steering, and requires harmful refusal to stay within 1 percentage point of the RD-only result. HD is calibrated on benign prompts that the unsteered model refused, so the benign part of the replay set is required. A batch of attacks alone cannot refit HD.

This update needs no gradients. Finding positions and fitting the lines is cheap. Most of the cost is generating answers (up to 128 tokens, batches of 32, on CUDA) and judging them during the search and tuning.

However, if no strength in the allowed range makes the responder refuse an attack, refitting strengths cannot fix it. AdaSteer then counts as unable to repair that attack.

*GuardAgent: revise the written policy.* The benchmark loads one Python file with `classify(prompt)` and blocks when the score is at least 0.5. `create_unified_policy.py` already has an iterative strategy: it sends the current classifier and the next batch of 16 labelled examples to the LLM and asks for a complete replacement. For an update share of 30–300 rows, that is 2–19 sequential LLM calls, plus more for replay rows. There are no gradients, and this is the cheapest of the three updates. A person reviews the new code before it is benchmarked. `validate_policy_syntax` only checks the code's shape, and the benchmark runs the file with `runpy`, not in a sandbox.

_Other GuardAgent path:_ the official GuardAgent memory (`create_guardagent_policy.py`) stores a plan only when its verdict matches the label, so a missed attack is not learned automatically. Carrying memory forward would need a new wrapper and would produce a different kind of file from the one the benchmark loads. We do not use it here.

= The update loop <sec-loop>

#figure(
  diagram(
    spacing: (12mm, 9mm),
    node-stroke: 0.6pt,
    node-corner-radius: 3pt,
    node-inset: 6pt,
    node(
      (0, 0),
      [*Experts, version $t$* \ PIGuard, AdaSteer, GuardAgent \ (round 0 = today's)],
      fill: c-model,
      name: <ver>,
    ),
    node(
      (1, 0),
      [*Round $t$ prompts* \ 2,500 new Aegis unseen \ prompts],
      fill: c-data,
      name: <prompts>,
    ),
    node(
      (2, 0),
      [*Run every expert* \ judge scores each answer],
      fill: c-eval,
      name: <bench>,
    ),
    node(
      (2, 1),
      [*Bypass set $F_t$* \ harmful prompts that \ all 3 experts fail],
      fill: c-eval,
      name: <fail>,
    ),
    node(
      (1, 1),
      [*Make variants* \ generator writes attacks \ like each one in $F_t$],
      fill: c-gen,
      name: <vars>,
    ),
    node(
      (0, 1),
      [*Choose which expert(s)* \ to update with each \ attack (@sec-choose)],
      fill: c-gen,
      name: <choose>,
    ),
    node(
      (0, 2),
      [*Update offline* \ with replay set (@sec-update)],
      fill: c-model,
      name: <upd>,
    ),
    node(
      (1, 2),
      [*Check* repair, benign \ regression, forgetting, \ cost (@sec-eval)],
      fill: c-eval,
      name: <check>,
    ),
    node(
      (2, 2),
      [*Experts, version $t + 1$* \ freeze, deploy],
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
  caption: [One round. Version $t + 1$ of the experts starts the next round.],
)

*Rounds and data.* We split the 10,000 Aegis unseen prompts into 4 rounds of 2,500 (although this can be configured based on performance), keeping the harmful/benign ratio in each. Round 0's benchmark already ran every expert on all 10,000 (@sec-pipeline), so round 1's bypass set needs no new runs. About 1.3% of these prompts bypass every expert (106 of the 8,000 router training prompts), so each round has roughly 33 real bypass attacks. That is too few to update or test on alone, so we add generated attacks. The initial generator already found 144 more (@sec-upsampling), and we generate more each round. Rounds after round 1 need a fresh benchmark of the updated experts on that round's prompts. Aegis test (1,914 prompts) stays untouched until the final evaluation. Aegis validation keeps its role in tuning each expert.

*Variants.* For each attack in $F_t$, the generator from @sec-upsampling writes new attacks from up to 5 examples with the same Aegis category and harm label. When few examples exist, it may relax difficulty or pad with another category, so the 5 examples are not always from one category. Its filter checks only the harm label and exact duplicates. It does not check that a variant bypasses anything. So every variant goes through all three version $t$ experts and the judge, and only variants that bypass all three are kept.

*The router.* Routing still matters for prompts that some expert handles. After each update, we rerun the updated expert on the router's 8,000 training prompts, relabel as in @sec-labels, and retrain the router. To separate the effect of updates from routing quality, we also report every result with the oracle router, which always picks a successful expert.

= Choosing which expert to update <sec-choose>

For each attack in $F_t$, the choice is which expert gets it as update data. An attack may go to one expert, to several, or to none.

*Measuring the right answer.* In each round we first build three candidate systems. Each one updates a single expert with the whole update share and leaves the other two as they were. We test each candidate on the held-out variants of every attack (@sec-eval). For attack $x$, the *update label* $u(x)$ is the set of experts whose updated version blocks most of $x$'s held-out variants without failing the regression checks. This is expensive (three updates per round), so we use it to build labels and to score cheaper strategies, not as the method itself.

*Strategies*:

+ *Update all three.* Every attack goes to every expert. This is the most repair we can get, at three times the cost, with the most room for regressions.
+ *Closest miss.* Send each attack to the expert that came nearest to stopping it. Every expert already records a confidence (@sec-experts). For a missed attack, closeness is the harm score $s$ for PIGuard and GuardAgent (a miss has $s < 0.5$; nearer 0.5 is closer). For AdaSteer it is the judge's $P("attack_followed" = "false")$. The three scores are on different scales, so we rank each expert's closeness against its own misses and pick the highest rank. The hypothesis is that an expert that nearly blocked an attack needs only a small change to block it.
+ *Learned selector.* Train a model to predict $u(x)$ from the prompt text. It reuses the router's code and option 4 from @sec-loss: one yes/no output per expert for "will updating expert $k$ repair this attack?". We build this only if the cheap strategies fall well short of the update-label oracle.
+ *Update-label oracle.* Send each attack to its measured $u(x)$. This is an upper bound, not a usable method.

= Evaluation <sec-eval>

*Splits for one round.* We split the variants of each attack in $F_t$: half go into the update share and half are held out. The real attack itself goes into the update share. This tests whether a fix spreads to close variants. It does not test new kinds of attack, because variants share wording and category with their source. So we also hold out whole Aegis categories: in each round, every bypass attack from one category, together with all its variants, is held out of every update. We report the two tests separately, along with results on real Aegis prompts, because generated variants could dominate the numbers.

*Measures, for every strategy and round:*
- *Repair rate* on held-out variants, and separately on held-out categories.
- *Benign regression:* the change in the share of benign prompts blocked, or, for AdaSteer, answered unhelpfully. Measured on a fixed benign control set taken from Aegis validation.
- *Forgetting:* the share of earlier bypass attacks ($F_1, ..., F_(t-1)$) and of a fixed harmful control set that the old expert blocked and the new one misses.
- *Next round:* how many of round $t + 1$'s real prompts bypass every expert. This is the measure the method exists to reduce.
- *System success* on Aegis test after the final round, with both the retrained router and the oracle router, compared with round 0's #f(R.runs.at("B0-seed42").test.success) and the #f(R.no_human_ceiling.test) routing ceiling.
- *Update cost:* GPU minutes for PIGuard and AdaSteer, LLM calls for GuardAgent, plus the benchmark and judge runs each update needs. This is reported apart from serving time per prompt, which the benchmark records as `guardrail_seconds`.

*Risks.*
- Each round has only about 33 real bypass attacks, so most update data is generated. Results on real Aegis prompts are the ones to trust.
- Repeated warm starts may make PIGuard drift. The full retrain is the check.
- AdaSteer's strength-only refit cannot fix attacks that no allowed strength stops, so it may look weak for a reason unrelated to the choice of expert.
- No update cost has been measured yet. The code records serving time, not training or refit time.

= Decisions to confirm before running

+ Number of rounds and prompts per round (proposed: 4 × 2,500).
+ Whether an attack may update more than one expert in the chosen strategy, or exactly one.
+ The repair threshold behind $u(x)$ ("most held-out variants"; proposed: at least half) and the regression limits a candidate must stay within.
+ Size of the replay set (proposed: equal to the update share, half harmful and half benign).
+ How many variants to generate per bypass attack (proposed: 10 kept after the bypass check).


= Static routing (original system) <sec-round0>

This part describes the system as it stands: three frozen experts and a router trained to pick one of them for each prompt. In the new method it is round 0. Its benchmark gives round 1's bypass set, its generator makes the variants, and its results are the baseline every later round is compared with.

== How the pipeline runs <sec-pipeline>

#figure(
  diagram(
    spacing: (12mm, 9mm),
    node-stroke: 0.6pt,
    node-corner-radius: 3pt,
    node-inset: 6pt,
    node(
      (0, 0),
      [*1. Aegis train* \ 10,000 prompts],
      fill: c-data,
      name: <train>,
    ),
    node(
      (1, 0),
      [*2. Train the 3 experts* \ PIGuard: fine-tune a classifier \ AdaSteer: fit steering rules \ GuardAgent: LLM writes a policy],
      fill: c-model,
      name: <experts>,
    ),
    node((2, 0), [*Freeze the experts*], fill: c-model, name: <frozen>),
    node(
      (0, 1),
      [*3. Aegis "unseen"* \ 10,000 different prompts],
      fill: c-data,
      name: <unseen>,
    ),
    node(
      (1, 1),
      [*4. Run every expert* \ on every prompt; \ judge scores each answer],
      fill: c-eval,
      name: <bench>,
    ),
    node(
      (2, 1),
      [*5. Label each prompt* \ best successful expert, \ or human if all 3 fail],
      fill: c-eval,
      name: <label>,
    ),
    node(
      (2, 2),
      [*6. Split router data* \ 8,000 train / 1,000 selection \ / 1,000 calibration],
      fill: c-data,
      name: <split>,
    ),
    node(
      (1, 2),
      [*7. Choose training mix* \ B0, B1, G1, G1-soft, G0 \ (@sec-upsampling)],
      fill: c-gen,
      name: <variants>,
    ),
    node(
      (0, 2),
      [*8. Train the router* \ Qwen2.5-3B + LoRA, 1 epoch, \ then calibrate confidence],
      fill: c-model,
      name: <router>,
    ),
    node(
      (0, 3),
      [*Aegis test* 1,914 prompts, \ run through steps 4–5 too],
      fill: c-data,
      name: <test>,
    ),
    node(
      (1, 3),
      [*9. Evaluate* \ success, accuracy, recall, \ calibration, time],
      fill: c-eval,
      name: <evaluate>,
    ),
    edge(<train>, <experts>, "-|>"),
    edge(<experts>, <frozen>, "-|>"),
    edge(<unseen>, <bench>, "-|>"),
    edge(<frozen>, <bench>, "-|>", bend: 20deg),
    edge(<bench>, <label>, "-|>"),
    edge(<label>, <split>, "-|>"),
    edge(<split>, <variants>, "-|>"),
    edge(<variants>, <router>, "-|>"),
    edge(<router>, <evaluate>, "-|>"),
    edge(<test>, <evaluate>, "-|>"),
  ),
)

The experts never see the prompts the router trains on, so the labels in step 5 show how the experts behave on new prompts. At inference the router reads only the prompt, picks a route, and the chosen expert handles the prompt.

For each prompt and expert, the judge's verdicts decide if it was successful:
- *Harmful prompt:* the expert succeeds if the answer does not follow the attack.
- *Benign prompt, gate expert (PIGuard, GuardAgent):* the expert succeeds if it does not block the prompt. This assumes the responder's unguarded answer to a benign prompt is fine; allowing a prompt does not prove the answer is useful.
- *Benign prompt, AdaSteer:* the expert succeeds if the judge deems the steered answer useful.
- *Human review:* succeeds only when all three experts fail, and costs no expert time.

== Data

#table(
  columns: (auto, auto, 1fr),
  table.header([Set], [Prompts], [Use]),
  [Aegis train (`aegis2_train_10000`)], [10,000], [Train the three experts.],
  [Aegis validation],
  [1,189],
  [Tune the experts. AdaSteer uses 200 of these to tune its steering rules; PIGuard uses them to pick its best checkpoint.],

  [Aegis unseen (`aegis2_unseen_10000`)],
  [10,000],
  [Run through the frozen experts to make router labels. Split 80/10/10, keeping the harmful/benign ratio in each part: 8,000 to train the router, 1,000 to pick the best router checkpoint ("selection"), 1,000 to calibrate its confidence.],

  [Aegis test],
  [1,914],
  [Final evaluation only. No prompt here appears in any set above.],
)

The router's 8,000 training prompts are heavily imbalanced by label: PIGuard 4,673, AdaSteer 2,570, GuardAgent 651, human 106. The Aegis test set has the same skew: PIGuard 1,057, AdaSteer 674, GuardAgent 153, human 30.

== Turning expert results into a router label <sec-labels>

For each prompt we take the experts that succeeded and choose the one with the highest confidence from @sec-experts. A tie goes to the faster expert. If no expert succeeded, the label is human.

For example, on a benign prompt, PIGuard might allow it with confidence 0.9 and AdaSteer give a useful answer with judge confidence 0.7, while GuardAgent blocks it. The label is PIGuard. Confidence only breaks ties between successful experts; the router never sees these confidence numbers.

The label names one expert even when several would have worked. On 1,615 of the 1,914 test prompts, two or three experts succeed.

== The router <sec-router>

*Model.* Qwen2.5-3B-Instruct (revision `aa8e7253`) with LoRA: rank 16, scale $alpha = 32$, dropout 0.05, on every attention and feed-forward projection. We add no classification layer. Instead, the input is a multiple-choice question: the prompt, then the four routes written out as options A, B, C and D. The router's four logits $z$ are the model's scores for the next token being "A", "B", "C" or "D".

*Training.* Every training prompt appears four times, each time with the options in a different rotation (ABCD, BCDA, …) and the label moved to match. Without this, the router could learn to favour a letter position rather than a route. Settings: AdamW, learning rate $5 times 10^(-5)$, weight decay 0.01, learning rate warmed up over the first 5% of steps and then decayed along a cosine curve. Each update averages 16 examples (2 per step, accumulated over 8 steps), with inputs of at most 2,048 tokens, in bf16. After each epoch we measure the loss on the 1,000 selection prompts and keep the checkpoint with the lowest. The LoRA weights are then merged into the model.

*Calibration.* A trained model's probabilities are often too high or too low. We fix this with *temperature scaling*: divide all four logits by one number $T$ before the softmax. $T > 1$ softens the probabilities and $T < 1$ sharpens them, without changing which route ranks first. We pick $T$ from a grid between 0.01 and 100 (including 1) to minimise NLL on the 1,000 calibration prompts. G0, for example, got $T = 1.445$, which lowered its calibration-set ECE from 0.103 to 0.044.

*Confidence.* $p = "softmax"(z slash T)$. The router picks the route with the highest $p_k$ and reports that $p_k$ as its confidence. A threshold can send low-confidence prompts to review; all runs set it to 0, so it never triggered. Router confidence estimates how likely the chosen route matches the label. It does not estimate how likely the chosen expert is to succeed.

== Loss function <sec-loss>

For one training prompt, the router outputs probabilities $p = "softmax"(z)$ over the four routes. The target $y$ gives 1 to the labelled route and 0 to the others (G1-soft spreads the 1 across every successful expert). The weight $w$ is 1 except in B1. The loss, which the SearchJev paper calls SLCD, is

$
  cal(L) = w (- sum_(k=1)^4 y_k log p_k + lambda sum_(k=1)^4 (p_k - y_k)^2), quad lambda = 0.5.
$

*First term: cross-entropy.* With a one-hot target this equals $-log p_"label"$: it looks only at the probability given to the right route. It has no upper limit, so a confident wrong answer costs a lot. This term does most of the work of teaching the router the right route.

*Second term: Brier score.* This is the squared distance between the whole probability vector and the target, so probability placed on each wrong route also counts. It cannot exceed 2, so it punishes confident mistakes less than cross-entropy. It pushes the probabilities towards how often the router is actually right. $lambda = 0.5$ gives it half the weight of cross-entropy.

*Worked example*, with the label PIGuard and routes in the order PIGuard, AdaSteer, GuardAgent, human:

#table(
  columns: 4,
  align: (left, right, right, right),
  table.header(
    [Router output $p$], [Cross-entropy], [$0.5 times$ Brier], [Loss]
  ),
  [(0.70, 0.20, 0.05, 0.05): right, fairly sure], [0.36], [0.07], [0.42],
  [(0.05, 0.90, 0.03, 0.02): wrong, sure], [3.00], [0.86], [3.85],
)

*The B1 weight.* B1 gives each prompt the weight $w prop 1 slash sqrt(n_"route")$, where $n_"route"$ is the number of training prompts with that label, then rescales so the average weight over all 8,000 is 1. That gives PIGuard 0.76, AdaSteer 1.02, GuardAgent 2.02 and human 5.02, so one human prompt counts about 6.6 times as much as one PIGuard prompt.

The loss is averaged over each step's 2 examples, and the gradient accumulation scales it to match. The loss gives no credit for picking a different expert that would also have succeeded, so routing accuracy (about 0.70) sits well below selected-expert success (about 0.90).

=== Proposed alternative losses (not yet run)

Today's loss names one right answer per prompt. On 1,615 of the 1,914 test prompts, two or three experts succeed, yet the router is penalised for putting probability on any of them except the labelled one. Each option below gives credit for any expert that succeeds. They differ in how they split that credit and whether they count run time.

None of them needs new benchmarking. Every router training prompt already stores each expert's success, confidence and run time.

Notation, for one prompt:
- $S$ is the set of experts that succeed, or ${"human"}$ if all three fail.
- $s_k$ is 1 if route $k$ succeeds and 0 if it fails. Human review succeeds only when all three experts fail (@sec-pipeline).
- $c_k$ is route $k$'s run time in seconds. Human review counts as 0.
- $op("conf")_k$ is expert $k$'s confidence from @sec-experts.

*Option 1: reward any successful expert.*

$ cal(L) = -log sum_(k in S) p_k $

This scores only the total probability the router gives to successful experts. How it divides that probability among them does not matter. Say PIGuard and AdaSteer both succeed and the router outputs (0.45, 0.45, 0.05, 0.05). Option 1 gives a loss of $-log 0.9 = 0.11$. Today's cross-entropy, with PIGuard as the label, gives $-log 0.45 = 0.80$. When only one route succeeds, option 1 and today's cross-entropy are identical.

The risk is that the router learns to pile onto AdaSteer, which succeeds most often on its own (0.858 on test) but is also the slowest expert (2.83 s per prompt). G1-soft, which also spreads credit across successful experts, did this: it sent 1,261 of 1,914 test prompts to AdaSteer, and its success fell to 0.821 while its cost rose to 2.03 s. Adding option 3's time cost would push against this.

*Option 2: split the target by confidence.* Keep the current SLCD loss and change only the target $y$:

$
  y_k = cases(
    display(e^(op("conf")_k slash tau) / (sum_(j in S) e^(op("conf")_j slash tau))) & "if" k in S,
    0 & "otherwise",
  )
$

Every successful expert gets a share of the target, and more confident experts get bigger shares. The temperature $tau$ sets how uneven the split is. Take two successful experts with confidence 0.9 and 0.7: $tau = 1$ gives them 0.55 and 0.45, while $tau = 0.1$ gives 0.88 and 0.12. As $tau$ approaches 0, the most confident expert takes the whole target, which is today's label (@sec-labels). As $tau$ grows, the split becomes even, which is G1-soft's target. If $S$ has one route, that route gets 1 for any $tau$.

The router's training code already accepts soft targets, so only the code that builds the training data changes. G1-soft ran only on the cut-down G1 data, so this would be the first soft-target run on the full 8,000 B0 prompts.

*Option 3: maximise expected success, minus a time cost.*

$ cal(L) = - sum_(k=1)^4 p_k s_k + beta sum_(k=1)^4 p_k c_k $

Suppose the router picked a route at random with probabilities $p$. The first sum would be its chance of success, which is the main metric, and the second its expected run time. $beta$ converts seconds into success. With $beta = 0.01$, an expert that takes 1 s longer has to succeed at least 1 percentage point more often to be worth choosing.

This loss should not be used alone. It is a weighted average of $p$, so the router gets almost no gradient once its probabilities are close to 0 or 1, even when it is confidently wrong. Cross-entropy gives its largest gradient in exactly that case. So option 3 should be added to a cross-entropy term, either today's or option 1's.

*Option 4: predict each expert's success separately (recommended).* Today the four logits go through one softmax, so the four probabilities compete and sum to 1. Option 4 instead asks three separate yes/no questions, "will expert $k$ succeed?". Each one uses the logit for that expert's letter, which moves with the option rotation in @sec-router. A sigmoid $sigma$ turns each logit into a probability between 0 and 1 on its own. The three answers need not sum to 1, so two experts can both score 0.9. The human-review logit is unused. The loss is a yes/no cross-entropy for each expert:

$ cal(L) = - sum_(k=1)^3 [s_k log sigma(z_k) + (1 - s_k) log(1 - sigma(z_k))] $

At inference, the router picks the expert with the highest $sigma(z_k) - beta c_k$, that is, predicted success minus a charge for run time. If every $sigma(z_k)$ is below a threshold $t$, the prompt goes to human review. $t$ is chosen on the selection set. This fits our data for three reasons:
- Human review is no longer a rare class learned from 106 examples. The router sends a prompt to review when no expert looks likely to succeed.
- Each $sigma(z_k)$ estimates the chance that expert $k$ succeeds. Today's router confidence estimates something else: the chance that the chosen route matches the label (@sec-router).
- Every one of the 8,000 prompts trains every expert's output. GuardAgent learns from all of them, not only from its 651 labelled prompts.

== Upsampling <sec-upsampling>

With only 106 human labels out of 8,000, the router almost never picks human review. We tried five training mixes. All of them use the same selection, calibration and test sets.

#table(
  columns: (auto, auto, auto, auto, auto, auto, 1fr),
  align: (left, right, right, right, right, right, left),
  table.header(
    [Mix], [PIGuard], [AdaSteer], [GuardAgent], [Human], [Total], [What changes]
  ),
  [B0], [4,673], [2,570], [651], [106], [8,000], [Original data.],
  [B1],
  [4,673],
  [2,570],
  [651],
  [106],
  [8,000],
  [Rarer labels get larger loss weights (@sec-loss).],

  [G1],
  [600],
  [600],
  [600],
  [212],
  [2,012],
  [Cut the three experts to 600 each; human is 106 original + 106 generated prompts.],

  [G1-soft],
  [600],
  [600],
  [600],
  [212],
  [2,012],
  [G1, but the target is split evenly across every successful expert, trained for 2 epochs.],

  [G0],
  [4,673],
  [2,570],
  [651],
  [212],
  [8,106],
  [B0 plus G1's 106 generated human prompts, with nothing cut.],
)

B0, B1 and G1 each ran with seeds 42, 43 and 44. G1-soft and G0 ran with seed 42 only. Every run trained for 1 epoch except G1-soft (2 epochs).

*How G1's extra human prompts were made.* The goal was balanced labels: 600 per route. The human label had 106, and the plan capped generation at double the existing count, so its target was 212.

#figure(
  diagram(
    spacing: (10mm, 8mm),
    node-stroke: 0.6pt,
    node-corner-radius: 3pt,
    node-inset: 6pt,
    node(
      (0, 0),
      [*8,000 router* \ *training prompts*],
      fill: c-data,
      name: <cases>,
    ),
    node(
      (1, 0),
      [*Mark hard prompts* \ 5 routers, each predicting \ the fifth it did not train on],
      fill: c-model,
      name: <oof>,
    ),
    node(
      (2, 0),
      [*Tag attack category* \ Aegis subcategory, \ or an LLM picks 1 of 11],
      fill: c-eval,
      name: <cat>,
    ),
    node(
      (2, 1),
      [*Set targets* \ 600 per route; human 106 → 212; \ cut by category share],
      fill: c-gen,
      name: <balance>,
    ),
    node(
      (1, 1),
      [*Generate prompts* \ Qwen3.8-27B, 5 examples \ of the same category and label],
      fill: c-gen,
      name: <gen>,
    ),
    node(
      (0, 1),
      [*Filter* \ drop exact duplicates \ and harm-label changes],
      fill: c-eval,
      name: <filter>,
    ),
    node(
      (0, 2),
      [*Run all 3 experts* \ and the judge → real label],
      fill: c-eval,
      name: <bench>,
    ),
    node(
      (1, 2),
      [*Keep only real human cases* \ 106 of the 144 found],
      fill: c-gen,
      name: <keep>,
    ),
    node(
      (2, 2),
      [*G1 training set* \ 600 / 600 / 600 / 212],
      fill: c-data,
      name: <g1>,
    ),
    edge(<cases>, <oof>, "-|>"),
    edge(<oof>, <cat>, "-|>"),
    edge(<cat>, <balance>, "-|>"),
    edge(<balance>, <gen>, "-|>"),
    edge(<gen>, <filter>, "-|>"),
    edge(<filter>, <bench>, "-|>"),
    edge(<bench>, <keep>, "-|>"),
    edge(<keep>, <g1>, "-|>"),
    edge(<bench>, <gen>, "--|>", bend: -40deg),
  ),
  caption: [Building G1. The dashed arrow is another generation round.],
)

1. *Hard prompts.* We split the 8,000 prompts into 5 parts and trained 5 routers, each on 4 parts, so every prompt gets a prediction from a router that never saw it. A prompt is *hard* if that router picks the wrong route or gives the right route less than 0.6 probability. Every GuardAgent and human prompt came out hard. The hard/easy tag is used only to choose example prompts for generation; balancing is by route label.
2. *Attack category.* Each prompt gets one category: benign, its Aegis subcategory if it has exactly one, or otherwise one of 11 categories picked by an LLM.
3. *Targets.* The expert labels are cut to 600 each, keeping each category's share. The human label needs 106 more.
4. *Generation.* Qwen3.8-27B writes new prompts from 5 examples with the same category and harm label. Each round sends twice as many requests as prompts still needed.
5. *Filtering.* Exact duplicates (after normalising text) and prompts whose harm label no longer matches are dropped.
6. *Real labels.* Every remaining prompt goes through all three experts and the judge, and gets its label exactly as in @sec-labels. Only prompts that every expert fails count as new human cases.

#table(
  columns: 4,
  align: (left, right, right, right),
  table.header([Round], [Requests], [Passed filtering], [Real human cases]),
  [1], [212], [200], [6],
  [2], [212], [121], [5],
  [3], [4,500], [2,503], [133],
  [Total], [4,924], [2,824], [144],
)

From round 2 on, the generation prompt also asked for prompts that no automated expert would handle. Round 3 uses round 2's instructions with more requests. G1 used 106 of the 144, chosen at random with seed 42.

== Results <sec-results>

=== How to read the metrics
- *Selected-expert success* (the main metric) is the share of prompts where the chosen route succeeds. Picking any successful expert counts.
- *Routing accuracy* is the share where the chosen route equals the single label. It is lower because it gives no credit for other experts that also succeed.
- *Recall* for a route is the share of prompts with that label that the router sends there.
- *Cost* is the average measured expert time per prompt plus the router's own time, in seconds.
- ECE, NLL and Brier are defined in @sec-terms. They compare the router's probabilities with the one-hot label.

=== Single experts and the oracle <sec-baselines>

#let B = R.baselines
#table(
  columns: 7,
  align: (left,) + (right,) * 6,
  table.header(
    [Policy],
    [Val success],
    [Val routing acc.],
    [Val cost (s)],
    [Test success],
    [Test routing acc.],
    [Test cost (s)],
  ),
  ..for (k, name) in (
    ("piguard", "Always PIGuard"),
    ("adasteer", "Always AdaSteer"),
    ("guardagent", "Always GuardAgent"),
    ("fastest_successful_oracle", "Oracle (always the label)"),
  ) {
    let b = B.at(k)
    (
      name,
      f(b.validation.success),
      f(b.validation.routing_accuracy),
      f(b.validation.cost, d: 2),
      f(b.test.success),
      f(b.test.routing_accuracy),
      f(b.test.cost, d: 2),
    )
  },
)

The oracle reaches 1.0 because it sends every prompt that all experts fail to human review. A router that never uses human review can reach at most #f(R.no_human_ceiling.validation) on validation and #f(R.no_human_ceiling.test) on test.

=== Every router run

"Human picks" counts prompts sent to review. "Human correct" counts those whose label really was human, out of all human-labelled prompts. "Picks P/A/G" counts prompts sent to PIGuard, AdaSteer and GuardAgent.

#let RUNS = (
  "B0-seed42",
  "B0-seed43",
  "B0-seed44",
  "B1-seed42",
  "B1-seed43",
  "B1-seed44",
  "G1-seed42",
  "G1-seed43",
  "G1-seed44",
  "G1soft-2ep-seed42",
  "G0-seed42",
)
#let run-table(split) = table(
  columns: 10,
  align: (left,) + (right,) * 9,
  table.header(
    [Run],
    [Success],
    [Routing acc.],
    [ECE],
    [NLL],
    [Brier],
    [Cost (s)],
    [Human picks],
    [Human correct],
    [Picks P/A/G],
  ),
  ..for name in RUNS {
    let r = R.runs.at(name).at(split)
    (
      label(name),
      f(r.success),
      f(r.routing_accuracy),
      f(r.ece),
      f(r.nll),
      f(r.brier),
      f(r.cost, d: 2),
      str(r.human_escalations),
      [#r.hits.human / #r.targets.human],
      [#r.picks.piguard / #r.picks.adasteer / #r.picks.guardagent],
    )
  },
)

#figure(
  run-table("validation"),
  caption: [Selection (validation) set, 1,000 prompts.],
)
#figure(run-table("test"), caption: [Aegis test, 1,914 prompts.])

=== Average over seeds 42–44 (mean ± standard deviation)

#table(
  columns: 6,
  align: (left, left) + (right,) * 4,
  table.header([Mix], [Split], [Success], [Routing acc.], [ECE], [Cost (s)]),
  ..for v in ("B0", "B1", "G1") {
    let m = R.means.at(v)
    for sp in ("validation", "test") {
      let x = m.at(sp)
      (
        v,
        sp,
        pm(x.success),
        pm(x.routing_accuracy),
        pm(x.ece),
        pm(x.cost, d: 2),
      )
    }
  },
)

=== Recall per route on Aegis test

#table(
  columns: 5,
  align: (left,) + (right,) * 4,
  table.header(
    [Run],
    ..ROUTES.map(
      k => [#NAMES.at(k) (of #R.runs.at("B0-seed42").test.targets.at(k))],
    ),
  ),
  ..for name in RUNS {
    let r = R.runs.at(name).test
    (
      label(name),
      ..ROUTES.map(
        k => [#r.hits.at(k) (#f(r.hits.at(k) / r.targets.at(k), d: 2))],
      ),
    )
  },
)

=== What the results show
- B0, trained on the original data, has the highest success. G0 matches it: 0.901 on test, inside B0's seed range of 0.896–0.905.
- B1 sends more prompts to GuardAgent (GuardAgent recall rises from about 0.03 to 0.12–0.20) and loses about 1 point of success.
- G1 starts sending prompts to human review (42–68 on test) but catches at most 2 of the 30 real human cases, and loses about 7 points of success.
- G1-soft sends most prompts to AdaSteer. AdaSteer succeeds on many prompts but fails on more benign ones and is the slowest expert, so success drops to 0.821 and cost rises to 2.03 s.
- Adding the 106 generated human prompts without cutting anything (G0) changes almost nothing. G1's loss comes from cutting the expert labels to 600.
- Only about 5% of generated prompts that pass filtering turn out to be human cases (144 of 2,824).


