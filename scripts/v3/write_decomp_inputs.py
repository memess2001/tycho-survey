"""Frozen balanced crossed Token x Position x Prefix inputs for v3 Stage-1 Sensor #2.

Implements the balanced 4-way orthogonal write decomposition design requested in
`notes/v3_next_sensor_choice_2026-12-16.md` (956a37e):
  - V = 16 diverse single-token English words (8 function + 8 content, verified single non-special
    token across Pythia/gpt_neox, OLMo-1/olmo, and OLMo-2/olmo2 tokenizers).
  - P = 4 target positions: [4, 16, 36, 64] inside T = 65 sequences (<BOS> at index 0).
  - K = 8 disjoint prefixes per suite:
      * `core_pref`: CORE_PASSAGES[0:8] + 16 English targets
      * `alt_pref`:  ALT_PASSAGES[0:8]  + 16 English targets (disjoint multi-genre real prefixes)
      * `rand_pref`: D_rand_bos[0:8]    + 16 English targets (IID random prefixes, matched targets)
      * `rand_pure`: D_rand_bos[8:16]   + 8 IID random non-special targets (pure random-word control)
  - Behavioral anchor (`D_core_bos`, 64 matched target positions across 32 passages):
      * Exact same 64 target tokens evaluated with context length k = 1, 8, 64 (plus <BOS> at t=0).

All permutations across prefixes k = 0..K-1 are independent and reject within-sequence duplicate
target tokens across the P = 4 probe slots, guaranteeing exact balance and cross-prefix independence.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import handle_probe_inputs as hpi  # noqa: E402

PROBE_POSITIONS: tuple[int, ...] = (4, 16, 36, 64)
PROBE_SEQ_LEN: int = 65  # indices 0..64, with sep_id at 0
N_PREFIXES: int = 8

TARGET_WORDS: list[str] = [
    # 8 function words
    " the", " and", " in", " to", " of", " is", " for", " with",
    # 8 common content nouns/verbs
    " time", " water", " system", " world", " work", " people", " number", " year",
]

ANCHOR_CONTEXT_LENGTHS: tuple[int, ...] = (1, 8, 64)
ANCHOR_TARGET_POSITIONS: tuple[int, ...] = (65, 97)  # 2 matched targets per passage x 32 = 64 targets (seq[0]=BOS)

SEED_PERM: int = 20261216
SEED_RAND_TARGETS: int = 20261217


def generate_independent_deranged_permutations(
    n_tokens: int, n_pos: int, n_prefixes: int, seed: int = SEED_PERM
) -> list[list[list[int]]]:
    """Return perms[k][p][i] in 0..n_tokens-1 such that:
      - For every (k, p), perms[k][p] is a bijection of 0..n_tokens-1 (balanced!).
      - For every (k, i), {perms[k][p][i] : p=0..n_pos-1} are all distinct (no within-seq duplicates!).
      - Independent across prefixes k = 0..n_prefixes-1.
    """
    rng = random.Random(seed)
    out: list[list[list[int]]] = []
    for _k in range(n_prefixes):
        k_perms: list[list[int]] = []
        for p in range(n_pos):
            while True:
                cand = list(range(n_tokens))
                rng.shuffle(cand)
                ok = True
                for prev in k_perms:
                    if any(cand[i] == prev[i] for i in range(n_tokens)):
                        ok = False
                        break
                if ok:
                    k_perms.append(cand)
                    break
        out.append(k_perms)
    return out


def generate_rand_target_ids(model_type: str, n_tokens: int = 8, seed: int = SEED_RAND_TARGETS) -> list[int]:
    """Deterministic IID random non-special target token IDs for pure random-word control."""
    sep_id, lo, hi = hpi.D_RAND_VOCAB_RANGES[model_type]
    rng = random.Random(seed + sum(ord(c) for c in model_type))
    chosen: list[int] = []
    seen = {sep_id}
    while len(chosen) < n_tokens:
        tid = rng.randint(lo, hi)
        if tid not in seen:
            seen.add(tid)
            chosen.append(tid)
    return chosen


def build_crossed_batch(
    prefix_seqs: list[list[int]],
    target_ids: list[int],
    positions: tuple[int, ...] = PROBE_POSITIONS,
    seq_len: int = PROBE_SEQ_LEN,
    seed: int = SEED_PERM,
) -> dict[str, Any]:
    """Construct balanced (K * V, seq_len) token ID matrix and gather map for Y[v, p, k]."""
    K = len(prefix_seqs)
    V = len(target_ids)
    P = len(positions)
    assert all(len(s) >= seq_len for s in prefix_seqs), f"Prefix shorter than {seq_len}"
    perms = generate_independent_deranged_permutations(V, P, K, seed=seed)

    seqs: list[list[int]] = []
    # gather_seq_idx[v][p][k] = row index in seqs (0..K*V-1) where target v sits at positions[p]
    gather_seq_idx = [[[0 for _ in range(K)] for _ in range(P)] for _ in range(V)]
    for k in range(K):
        base = prefix_seqs[k][:seq_len]
        for i in range(V):
            row = list(base)
            row_idx = k * V + i
            for p, pos in enumerate(positions):
                v = perms[k][p][i]
                row[pos] = target_ids[v]
                gather_seq_idx[v][p][k] = row_idx
            seqs.append(row)

    # Verify exact balance: every (v, p, k) points to exact target_ids[v] at positions[p]
    for v in range(V):
        for p, pos in enumerate(positions):
            for k in range(K):
                ridx = gather_seq_idx[v][p][k]
                assert seqs[ridx][pos] == target_ids[v]
                assert ridx // V == k

    return {
        "input_ids": seqs,
        "gather_seq_idx": gather_seq_idx,
        "V": V,
        "P": P,
        "K": K,
        "positions": list(positions),
        "target_ids": list(target_ids),
    }


def encode_target_words(tokenizer: Any, words: list[str] = TARGET_WORDS) -> list[int]:
    special = set(getattr(tokenizer, "all_special_ids", []) or [])
    ids: list[int] = []
    for w in words:
        enc = tokenizer.encode(w, add_special_tokens=False)
        if len(enc) != 1 or enc[0] in special:
            raise ValueError(f"Target word {w!r} encoded to {enc} (special={enc[0] in special if enc else None})")
        ids.append(int(enc[0]))
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate target IDs: {ids}")
    return ids


def encode_real_prefixes(tokenizer: Any, passages: list[str], sep_id: int, seq_len: int = PROBE_SEQ_LEN) -> list[list[int]]:
    out: list[list[int]] = []
    for text in passages:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) < seq_len - 1:
            raise ValueError(f"Passage too short ({len(ids)} < {seq_len - 1})")
        out.append([int(sep_id)] + [int(x) for x in ids[: seq_len - 1]])
    return out


def build_behavioral_anchor_batches(
    tokenizer: Any,
    sep_id: int,
    context_lengths: tuple[int, ...] = ANCHOR_CONTEXT_LENGTHS,
    target_positions: tuple[int, ...] = ANCHOR_TARGET_POSITIONS,
) -> dict[int, dict[str, Any]]:
    """Build matched k = 1, 8, 64 evaluation batches on the exact same 64 targets from CORE_PASSAGES."""
    full_seqs = encode_real_prefixes(tokenizer, hpi.CORE_PASSAGES, sep_id=sep_id, seq_len=112)
    batches: dict[int, dict[str, Any]] = {}
    for k in context_lengths:
        inp_seqs: list[list[int]] = []
        targets: list[int] = []
        for seq in full_seqs:
            for tpos in target_positions:
                assert tpos >= k + 1, f"tpos={tpos} < k+1={k+1}"
                # Prefix has <BOS> + exact k preceding real tokens -> predicts seq[tpos]
                ctx = [int(sep_id)] + seq[tpos - k : tpos]
                assert len(ctx) == k + 1
                inp_seqs.append(ctx)
                targets.append(int(seq[tpos]))
        batches[int(k)] = {"input_ids": inp_seqs, "targets": targets, "n_targets": len(targets)}
    return batches


def build_all_suites_for_model(tokenizer: Any, model_type: str) -> dict[str, Any]:
    sep_id, _, _ = hpi.D_RAND_VOCAB_RANGES[model_type]
    target_ids_real = encode_target_words(tokenizer, TARGET_WORDS)
    target_ids_rand = generate_rand_target_ids(model_type, n_tokens=8, seed=SEED_RAND_TARGETS)

    core_prefixes = encode_real_prefixes(tokenizer, hpi.CORE_PASSAGES[:N_PREFIXES], sep_id=sep_id, seq_len=PROBE_SEQ_LEN)
    alt_prefixes = encode_real_prefixes(tokenizer, hpi.ALT_PASSAGES[:N_PREFIXES], sep_id=sep_id, seq_len=PROBE_SEQ_LEN)
    rand_all = hpi.generate_d_rand_bos(model_type, n_seqs=2 * N_PREFIXES, seq_len=PROBE_SEQ_LEN)
    rand_prefixes_a = rand_all[:N_PREFIXES]
    rand_prefixes_b = rand_all[N_PREFIXES : 2 * N_PREFIXES]

    suites = {
        "core_pref": build_crossed_batch(core_prefixes, target_ids_real, seed=SEED_PERM),
        "alt_pref": build_crossed_batch(alt_prefixes, target_ids_real, seed=SEED_PERM + 100),
        "rand_pref": build_crossed_batch(rand_prefixes_a, target_ids_real, seed=SEED_PERM + 200),
        "rand_pure": build_crossed_batch(rand_prefixes_b, target_ids_rand, seed=SEED_PERM + 300),
    }
    anchor = build_behavioral_anchor_batches(tokenizer, sep_id=sep_id)
    return {
        "sep_id": int(sep_id),
        "target_ids_real": target_ids_real,
        "target_ids_rand": target_ids_rand,
        "suites": suites,
        "anchor": anchor,
    }


def compute_suite_hashes() -> dict[str, str]:
    def h(obj: Any) -> str:
        return hashlib.sha256(json.dumps(obj, ensure_ascii=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    return {
        "TARGET_WORDS_sha256": h(TARGET_WORDS),
        "PROBE_POSITIONS_sha256": h(list(PROBE_POSITIONS)),
        "PERMS_16x4x8_sha256": h(generate_independent_deranged_permutations(16, 4, 8, SEED_PERM)),
        "CORE_PASSAGES_sha256": h(hpi.CORE_PASSAGES),
        "ALT_PASSAGES_sha256": h(hpi.ALT_PASSAGES),
    }


if __name__ == "__main__":
    print(json.dumps(compute_suite_hashes(), indent=2))
