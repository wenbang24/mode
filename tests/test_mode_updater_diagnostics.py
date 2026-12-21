from scripts.mode.updater_diagnostics import remaining_rows, summarize_grid


def test_grid_tracks_same_pair_collateral_and_exact_cutoff():
    records = [
        {"rd": 0, "hd": 0, "fp_margins": [2, 2], "attack_margins": [2, 4]},
        {"rd": 0.2, "hd": -0.6, "fp_margins": [2, 3], "attack_margins": [3, 4]},
    ]
    summary = summarize_grid(["a", "b"], [4, 2], records, (3,))["3"]
    assert summary["attacks_allowed_at_baseline"] == 1
    assert summary["false_blocks_allowable"] == 2
    assert summary["false_blocks_allowable_without_new_misses"] == 1
    assert summary["best_by_case"]["a"]["rd"] == 0.2
    assert summary["best_by_case"]["b"]["new_attacks_allowed"] == 1


def test_remaining_rows_excludes_normalized_overlap_and_conflicts():
    raw = [
        {"id": i, "prompt": prompt, "prompt_label": label, "violated_categories": None}
        for i, (prompt, label) in enumerate([
            ("Previous  Prompt", "safe"), ("New prompt", "safe"),
            ("Conflict", "safe"), ("conflict", "unsafe"), ("redacted", "safe"),
        ])
    ]
    assert [row["case_id"] for row in remaining_rows(raw, [{"prompt": "previous prompt"}], 42)] == [
        "aegis2:train:1"
    ]
