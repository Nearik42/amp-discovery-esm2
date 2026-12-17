from __future__ import annotations

import csv

import pytest
import torch

import scripts.mlp_candidate_counterfactuals as cf
from scripts.mlp_candidate_counterfactuals import mean_pool_residue_tokens, read_candidates, write_csv


def test_mean_pool_residue_tokens_excludes_special_and_padding_tokens() -> None:
    hidden = torch.tensor(
        [
            [
                [100.0, 100.0],  # CLS, excluded
                [1.0, 3.0],      # residue
                [5.0, 7.0],      # residue
                [200.0, 200.0],  # EOS, excluded
                [999.0, 999.0],  # padding, excluded
            ]
        ]
    )
    attention_mask = torch.tensor([[1, 1, 1, 1, 0]])
    special_tokens_mask = torch.tensor([[1, 0, 0, 1, 1]])

    pooled = mean_pool_residue_tokens(hidden, attention_mask, special_tokens_mask)

    assert torch.allclose(pooled, torch.tensor([[3.0, 5.0]]))


def test_mean_pool_residue_tokens_rejects_empty_residue_sequence() -> None:
    hidden = torch.ones((1, 2, 2))
    attention_mask = torch.tensor([[1, 1]])
    special_tokens_mask = torch.tensor([[1, 1]])

    with pytest.raises(ValueError, match="empty residue"):
        mean_pool_residue_tokens(hidden, attention_mask, special_tokens_mask)


def test_embed_sequences_does_not_pass_special_tokens_mask_to_model(monkeypatch) -> None:
    class FakeTokenizer:
        def __call__(self, batch, **kwargs):
            return {
                "input_ids": torch.tensor([[0, 1, 2, 3]]),
                "attention_mask": torch.tensor([[1, 1, 1, 1]]),
                "special_tokens_mask": torch.tensor([[1, 0, 0, 1]]),
            }

    class FakeModel:
        def __call__(self, **kwargs):
            assert "special_tokens_mask" not in kwargs
            assert set(kwargs) == {"input_ids", "attention_mask"}
            return type("Output", (), {"last_hidden_state": torch.tensor([[[10.0], [1.0], [3.0], [20.0]]])})()

    def fake_load_esm2(device: str = "cpu"):
        cf.ESM_TOKENIZER = FakeTokenizer()
        cf.ESM_MODEL = FakeModel()

    monkeypatch.setattr(cf, "load_esm2", fake_load_esm2)

    embeddings = cf.embed_sequences(["AC"], batch_size=1, device="cpu")

    assert embeddings.shape == (1, 1)
    assert embeddings[0, 0] == pytest.approx(2.0)


def test_read_candidates_stamps_source_run(tmp_path) -> None:
    input_csv = tmp_path / "candidates.csv"
    with input_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["candidate_id", "biome", "sequence", "esm2_score"])
        writer.writeheader()
        writer.writerow({"candidate_id": "cand-1", "biome": "test", "sequence": "ACDZZK", "esm2_score": "0.9"})

    rows = read_candidates(input_csv, limit=10, source_run="full_pool")

    assert rows == [
        {
            "run": "full_pool",
            "rank": "1",
            "candidate_id": "cand-1",
            "biome": "test",
            "sequence": "ACDK",
            "length": "4",
            "source_score": "0.9",
        }
    ]


def test_write_csv_writes_audit_compatible_headers(tmp_path) -> None:
    output_csv = tmp_path / "combined_counterfactual_summary.csv"
    rows = [
        {
            "run": "full_pool",
            "rank": 1,
            "candidate_id": "cand-1",
            "counterfactual_verdict": "PASS_COUNTERFACTUAL",
        }
    ]

    write_csv(output_csv, rows)

    assert output_csv.read_text().splitlines()[0] == "run,rank,candidate_id,counterfactual_verdict"
