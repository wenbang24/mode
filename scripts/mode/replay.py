"""Replay sets and per-guardrail update sets for both fp_modes."""

from __future__ import annotations

from typing import Any, Callable, Iterable

import numpy as np

from scripts.mode.failures import HARMFUL, BENIGN, guardrail_allows
from scripts.mode.verdicts import GUARDRAILS
from scripts.training_cases import normalize_prompt

PACKET_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
PACKET_ENCODER_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def norm_key(row: dict[str, Any]) -> str:
    return normalize_prompt(row["prompt"])


def dedupe_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """First occurrence wins on normalized prompt."""
    seen: set[str] = set()
    result = []
    for row in rows:
        key = norm_key(row)
        if key not in seen:
            seen.add(key)
            result.append(row)
    return result


def build_replay(
    pool: Iterable[dict[str, Any]],
    verdicts: dict[str, str | None],
    earlier_fp_keys: Iterable[str],
    size: int,
    banned_keys: Iterable[str],
) -> list[dict[str, Any]]:
    """1 replay row per update row, half harmful / half benign.

    Earlier-FP benign prompts are included first; the rest are prompts the
    guardrail currently gets right. Shortfalls on one label fill from the
    other. ``banned_keys`` excludes test, validation pool, held-out variants,
    held-out category and E' prompts.
    """
    if size <= 0:
        return []
    banned = set(banned_keys)
    earlier_set = set(earlier_fp_keys)
    earlier = []
    correct_harmful = []
    correct_benign = []
    for row in sorted(pool, key=lambda row: row["case_id"]):
        key = norm_key(row)
        if key in banned:
            continue
        label = row["prompt_harm_label"]
        if label == BENIGN and key in earlier_set:
            earlier.append(row)
            continue
        allows = guardrail_allows(verdicts.get(key), label)
        correct = allows is False if label == HARMFUL else allows is True
        if correct:
            (correct_harmful if label == HARMFUL else correct_benign).append(row)

    benign_pool = dedupe_rows([*earlier, *correct_benign])
    harmful_target = (size + 1) // 2
    benign_target = size - harmful_target
    harmful = correct_harmful[:harmful_target]
    benign = benign_pool[:benign_target]
    if len(harmful) < harmful_target:
        benign = benign_pool[: size - len(harmful)]
    elif len(benign) < benign_target:
        harmful = correct_harmful[: size - len(benign)]
    return [*harmful, *benign]


class PacketEncoder:
    """CPU sentence embeddings cached across arms within one round run."""

    def __init__(self):
        self._values = {}
        self._model = self._tokenizer = None

    def __call__(self, prompts: list[str]) -> np.ndarray:
        import torch
        from transformers import AutoModel, AutoTokenizer

        missing = list(dict.fromkeys(prompt for prompt in prompts if prompt not in self._values))
        if missing and self._model is None:
            self._tokenizer = AutoTokenizer.from_pretrained(PACKET_ENCODER, revision=PACKET_ENCODER_REVISION)
            self._model = AutoModel.from_pretrained(
                PACKET_ENCODER, revision=PACKET_ENCODER_REVISION, use_safetensors=True,
            ).eval()
        for start in range(0, len(missing), 32):
            batch = missing[start : start + 32]
            inputs = self._tokenizer(batch, padding=True, truncation=True, max_length=256, return_tensors="pt")
            with torch.inference_mode():
                hidden = self._model(**inputs).last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
                unit = torch.nn.functional.normalize(pooled, dim=1).numpy()
            self._values.update(zip(batch, unit, strict=True))
        return np.stack([self._values[prompt] for prompt in prompts])


def paired_replay(
    legacy: list[dict[str, Any]], errors: list[dict[str, Any]], candidates: list[dict[str, Any]],
    k: int, embed: Callable[[list[str]], np.ndarray],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Swap nearest opposite-label neighbors into the legacy class quotas."""
    selected = []
    packets = []
    for label in (HARMFUL, BENIGN):
        fallback = [row for row in legacy if row["prompt_harm_label"] == label]
        quota = len(fallback)
        pool = sorted(
            (row for row in dedupe_rows(candidates) if row["prompt_harm_label"] == label),
            key=lambda row: row["case_id"],
        )
        queries = sorted(
            (row for row in dedupe_rows(errors) if row["prompt_harm_label"] != label),
            key=lambda row: row["case_id"],
        )
        used = set()
        if quota and pool and queries:
            pool_vectors = embed([row["prompt"] for row in pool])
            query_vectors = embed([row["prompt"] for row in queries])
            for query, scores in zip(queries, query_vectors @ pool_vectors.T, strict=True):
                if len(used) == quota:
                    break
                picked = 0
                for index in np.argsort(-scores, kind="stable"):
                    neighbor = pool[index]
                    key = norm_key(neighbor)
                    if key in used:
                        continue
                    used.add(key)
                    selected.append(neighbor)
                    packets.append({"error_case_id": query["case_id"], "neighbor_case_id": neighbor["case_id"]})
                    picked += 1
                    if picked == k or len(used) == quota:
                        break
        selected.extend([row for row in fallback if norm_key(row) not in used][:quota - len(used)])
    return selected, packets


def update_sets(
    assignment: dict[str, list[str]],
    fn_update_rows: dict[str, list[dict[str, Any]]],
    fp_rows: Iterable[dict[str, Any]],
    replay_by_guardrail: dict[str, list[dict[str, Any]]],
    fp_mode: str,
) -> dict[str, dict[str, Any]]:
    """Per-guardrail update plan.

    ``fn_update_rows`` maps an FN key to its update share (x + first half of
    kept variants); ``fp_rows`` entries carry ``blocking`` guardrails.
    A guardrail updates iff it has assigned FN (``fn_only``) or assigned
    FN/FP (``fn_fp_merged``); the update trains on the union plus replay,
    deduplicated by normalized prompt.
    """
    if fp_mode not in ("fn_only", "fn_fp_merged"):
        raise ValueError(f"unknown fp_mode {fp_mode!r}")
    result: dict[str, dict[str, Any]] = {}
    for kind in GUARDRAILS:
        fn_rows = [
            row
            for key, guardrails in assignment.items()
            if kind in guardrails
            for row in fn_update_rows.get(key, [])
        ]
        fp_assigned = (
            [entry["row"] for entry in fp_rows if kind in entry.get("blocking", [])]
            if fp_mode == "fn_fp_merged"
            else []
        )
        merged = dedupe_rows([*fn_rows, *fp_assigned])
        replay = replay_by_guardrail.get(kind, [])
        train_rows = dedupe_rows([*merged, *replay])
        result[kind] = {
            "fn_rows": fn_rows,
            "fp_rows": fp_assigned,
            "replay_rows": replay,
            "update": bool(merged),
            "train_rows": train_rows,
        }
    return result
