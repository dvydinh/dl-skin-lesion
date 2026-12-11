"""Leakage tests for metadata field masking and the m = 000 fallback (guide step 5)."""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import ALL_FIELD_MASKS, MetadataProcessor, parse_field_mask  # noqa: E402
from src.models import (  # noqa: E402
    DecoupledUncertaintyGatedNet,
    apply_field_mask,
    fuse_logits_variant,
    sample_modality_dropout,
)

FIELDS = ("age", "sex", "loc")


@pytest.fixture(scope="module")
def proc() -> MetadataProcessor:
    train_df = pd.DataFrame(
        {
            "age": [40.0, 60.0, np.nan, 50.0, 35.0],
            "sex": ["male", "female", "unknown", "male", "female"],
            "localization": ["back", "face", "unknown", "chest", "trunk"],
        }
    )
    return MetadataProcessor().fit(train_df)


def _encode(proc: MetadataProcessor, rows):
    vecs, masks = zip(*(proc.transform_row(*r) for r in rows))
    return torch.tensor(np.stack(vecs)), torch.tensor(np.stack(masks))


def test_field_blocks_cover_vector(proc: MetadataProcessor) -> None:
    blocks = proc.field_blocks
    assert blocks[0] == (0, 2)
    assert blocks[1] == (2, 2 + len(proc.sex_vocab))
    assert blocks[2] == (2 + len(proc.sex_vocab), proc.meta_dim)


@pytest.mark.parametrize("raw", ["", "unknown", float("nan"), None, "martian"])
def test_missing_or_oov_categories_flag_absent(proc: MetadataProcessor, raw) -> None:
    _, mask = proc.transform_row(50.0, raw, raw)
    assert mask.tolist() == [1.0, 0.0, 0.0]


@pytest.mark.parametrize("age", [float("inf"), float("-inf"), "abc", float("nan")])
def test_nonfinite_age_absent(proc: MetadataProcessor, age) -> None:
    vec, mask = proc.transform_row(age, "male", "back")
    assert mask[0] == 0.0 and vec[0] == 0.0 and vec[1] == 1.0


def test_parse_field_mask() -> None:
    assert parse_field_mask("101") == (True, False, True)
    assert parse_field_mask(None) is None
    with pytest.raises(ValueError):
        parse_field_mask("12")


def test_masked_field_leaves_no_trace(proc: MetadataProcessor) -> None:
    """Two records differing only in field j must be identical once j is masked."""
    unk = torch.tensor(proc.unknown_vector())
    alternatives = {
        0: [(40.0, "male", "back"), (70.0, "male", "back")],
        1: [(40.0, "male", "back"), (40.0, "female", "back")],
        2: [(40.0, "male", "back"), (40.0, "male", "face")],
    }
    for j, rows in alternatives.items():
        meta, pres = _encode(proc, rows)
        meta_in, pres_in = meta.clone(), pres.clone()
        drop = torch.zeros((2, 3), dtype=torch.bool)
        drop[:, j] = True
        out, flags = apply_field_mask(meta, pres, drop, unk, proc.field_blocks)
        assert torch.equal(out[0], out[1]), f"field {FIELDS[j]} leaks after masking"
        assert torch.equal(flags[0], flags[1])
        assert flags[0, j] == 0
        # Inputs must not be modified in place.
        assert torch.equal(meta, meta_in) and torch.equal(pres, pres_in)


def test_masked_equals_naturally_missing(proc: MetadataProcessor) -> None:
    """Masking a field must give exactly the encoding of a naturally missing field."""
    unk = torch.tensor(proc.unknown_vector())
    meta, pres = _encode(proc, [(40.0, "male", "back")])
    for bits in itertools.product([0, 1], repeat=3):
        drop = torch.tensor([[b == 0 for b in bits]])
        out, flags = apply_field_mask(meta, pres, drop, unk, proc.field_blocks)
        ref_vec, ref_mask = proc.transform_row(
            40.0 if bits[0] else None,
            "male" if bits[1] else None,
            "back" if bits[2] else None,
        )
        assert torch.equal(out[0], torch.tensor(ref_vec)), bits
        assert torch.equal(flags[0], torch.tensor(ref_mask)), bits


def test_mask_never_restores_missing_field(proc: MetadataProcessor) -> None:
    unk = torch.tensor(proc.unknown_vector())
    meta, pres = _encode(proc, [(40.0, None, "back")])  # m = (1, 0, 1)
    drop = torch.tensor([[True, False, False]])  # d = (1, 0, 0)
    _, flags = apply_field_mask(meta, pres, drop, unk, proc.field_blocks)
    assert flags[0].tolist() == [0.0, 0.0, 1.0]


def test_partial_dropout_patterns() -> None:
    g = torch.Generator().manual_seed(0)
    d = sample_modality_dropout(20000, 1.0, torch.device("cpu"), generator=g)
    n_drop = d.sum(dim=1)
    all_rows = n_drop == 3
    partial = (n_drop > 0) & (n_drop < 3)
    assert (n_drop > 0).all(), "p=1 must drop something for every row"
    assert abs(all_rows.float().mean().item() - 0.5) < 0.03
    pats = {tuple(r.tolist()) for r in d[partial]}
    assert len(pats) == 6


def _model(proc: MetadataProcessor, variant: str = "full") -> DecoupledUncertaintyGatedNet:
    torch.manual_seed(0)
    m = DecoupledUncertaintyGatedNet(
        backbone="resnet18",
        meta_dim=proc.meta_dim,
        pretrained=False,
        unknown_meta_vec=proc.unknown_vector(),
        meta_blocks=proc.field_blocks,
        gate_variant=variant,
    )
    return m.eval()


@pytest.mark.parametrize("variant", ["full", "mask_only", "fixed"])
def test_end_to_end_masked_field_identical_logits(proc: MetadataProcessor, variant: str) -> None:
    model = _model(proc, variant)
    unk = torch.tensor(proc.unknown_vector())
    torch.manual_seed(1)
    img = torch.randn(1, 3, 64, 64).repeat(2, 1, 1, 1)
    alternatives = {
        0: [(40.0, "male", "back"), (70.0, "male", "back")],
        1: [(40.0, "male", "back"), (40.0, "female", "back")],
        2: [(40.0, "male", "back"), (40.0, "male", "face")],
    }
    for fmask in ALL_FIELD_MASKS:
        allowed = parse_field_mask(fmask)
        for j, rows in alternatives.items():
            if allowed[j]:
                continue
            meta, pres = _encode(proc, rows)
            drop = torch.tensor([[not a for a in allowed]] * 2)
            meta_m, pres_m = apply_field_mask(meta, pres, drop, unk, proc.field_blocks)
            with torch.no_grad():
                out = model(img, meta_m, pres_m)
            assert torch.equal(out["meta_logits"][0], out["meta_logits"][1]), (fmask, FIELDS[j])
            assert torch.equal(out["logits"][0], out["logits"][1]), (fmask, FIELDS[j])


@pytest.mark.parametrize("variant", ["full", "mask_only", "fixed"])
def test_all_missing_returns_visual_logits_exactly(proc: MetadataProcessor, variant: str) -> None:
    model = _model(proc, variant)
    img = torch.randn(3, 3, 64, 64)
    meta = torch.randn(3, proc.meta_dim) * 5
    pres = torch.zeros(3, 3)
    with torch.no_grad():
        out = model(img, meta, pres)
    assert torch.equal(out["logits"], out["vis_logits"])
    assert out["gate_mean"].item() == 0.0


def test_full_mask_keeps_complete_record(proc: MetadataProcessor) -> None:
    unk = torch.tensor(proc.unknown_vector())
    meta, pres = _encode(proc, [(40.0, "male", "back")])
    out, flags = apply_field_mask(meta, pres, torch.zeros((1, 3), dtype=torch.bool), unk, proc.field_blocks)
    assert torch.equal(out, meta) and torch.equal(flags, pres)


def test_mask_only_ignores_entropy() -> None:
    torch.manual_seed(0)
    zv = torch.randn(5, 7)
    zm = torch.randn(5, 7)
    mask = torch.ones(5, 3)
    params = dict(
        gate_w_u=torch.tensor(3.0),
        gate_w_mask=torch.full((3,), 0.3),
        gate_bias=torch.tensor(-1.0),
        raw_alpha=torch.tensor(0.0),
    )
    a, _ = fuse_logits_variant(zv, zm, mask, variant="mask_only", **params)
    b, _ = fuse_logits_variant(zv * 10, zm, mask, variant="mask_only", **params)
    # Gate must be identical even though entropy differs.
    assert torch.allclose(a - zv, b - zv * 10, atol=1e-6)

