import numpy as np
import pytest

from anr.train_data import IGNORE, N_PROMPT, MixPolicy, collate, length_buckets


def test_collate_supervises_only_text_and_eot():
    sot, lang, task, nots, eot = 1, 2, 3, 4, 9
    seqs = [[sot, lang, task, nots, 10, 11, 12, eot], [sot, lang, task, nots, 20, eot]]
    feats = [np.zeros((80, 3000), np.float32)] * 2
    out = collate(feats, seqs, pad_id=eot)
    assert out["decoder_input_ids"][0].tolist() == [sot, lang, task, nots, 10, 11, 12]
    assert out["labels"][0].tolist() == [IGNORE] * (N_PROMPT - 1) + [10, 11, 12, eot]
    assert out["labels"][1].tolist() == [IGNORE] * (N_PROMPT - 1) + [20, eot, IGNORE, IGNORE]
    assert out["decoder_input_ids"][1].tolist()[-2:] == [eot, eot]  # padding, never a target


def test_collate_rejects_overlong_labels():
    with pytest.raises(ValueError):
        collate([np.zeros((80, 3000), np.float32)], [list(range(500))], pad_id=0)


def test_mix_policy_is_deterministic_and_respects_clean_rate():
    p = MixPolicy(p_clean=0.3, snr_choices=(0.0, 5.0), seed=0)
    noise = ["a", "b", "c"]
    draws = [p.draw(0, f"u{i}", noise) for i in range(2000)]
    assert draws == [p.draw(0, f"u{i}", noise) for i in range(2000)]
    clean = sum(d[0] is None for d in draws) / len(draws)
    assert 0.27 < clean < 0.33
    assert {d[0] for d in draws if d[0] is not None} == {0.0, 5.0}
    assert p.draw(0, "u1", noise) != p.draw(1, "u1", noise) or p.draw(0, "u2", noise) != p.draw(
        1, "u2", noise
    )


def test_length_buckets_cover_every_item_once():
    items = [{"utt_id": str(i), "text": "x" * (i % 17)} for i in range(50)]
    batches = length_buckets(items, 8, np.random.default_rng(0))
    assert sorted(u["utt_id"] for b in batches for u in b) == sorted(u["utt_id"] for u in items)
