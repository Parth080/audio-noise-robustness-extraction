"""Deterministic group-level split assignment and leakage checks.

Splits are assigned per group (e.g. a speaker) so that no group appears in two splits.
`assert_disjoint` checks finished manifests for any key (speaker, sentence, utterance,
source recording) that leaks across splits.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

from anr.mixing import derive_seed

SPLITS = ("train", "devel", "test")  # canonical order, earliest first


def assign_groups(
    groups: Iterable[str], seed: int, fractions: dict[str, float], salt: str = ""
) -> dict[str, str]:
    """Assign each group (e.g. a speaker) to one split.

    Groups are ordered by a seeded hash, then cut by cumulative fraction. The result
    depends only on the set of groups, the seed and the fractions, not on input order.
    """
    if abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError(f"fractions must sum to 1, got {fractions}")
    ordered = sorted(set(groups), key=lambda g: derive_seed(seed, salt, g))
    out, start = {}, 0
    names = list(fractions)
    for i, name in enumerate(names):
        end = len(ordered) if i == len(names) - 1 else start + round(fractions[name] * len(ordered))
        for g in ordered[start:end]:
            out[g] = name
        start = end
    return out


def find_leaks(rows: Iterable[dict], key: str, split_key: str = "split") -> dict[str, set[str]]:
    """Values of `key` that occur in more than one split, mapped to those splits."""
    seen: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        seen[str(r[key])].add(r[split_key])
    return {k: v for k, v in seen.items() if len(v) > 1}


def assert_disjoint(rows: list[dict], keys: Iterable[str], split_key: str = "split") -> None:
    """Raise AssertionError if any value of any `key` occurs in more than one split."""
    for key in keys:
        leaks = find_leaks(rows, key, split_key)
        if leaks:
            sample = dict(list(leaks.items())[:3])
            raise AssertionError(
                f"{len(leaks)} values of '{key}' appear in more than one split, e.g. {sample}"
            )
