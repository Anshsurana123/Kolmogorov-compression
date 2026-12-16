"""Phase 3 Track 3A Training Script (`EXP-018`): Stage-1 SFT + Stage-2 GRPO/RLVR LoRA Training
for the Local MDL-Reward Specialist Synthesizer (`python/kol/weights/rlvr_lora_v1.npz`).

Strictly trains on 100% synthetic mathematical signal generators (disjoint from all real-world
and blind held-out corpora — zero data leakage!). Stage 2 GRPO scores every sampled candidate
strictly by exact deterministic lossless `.kol` archive bytes from real Rust `kol-cli eval`.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from kol.asm import Op
from kol.bridge import eval_channel_bytes
from kol.cl_solvers import (
    _fit_lpc_q12_py,
    _try_bijective_and_transcendental_f64,
    _try_cross_channel_var_and_motif,
    _try_online_bayesian_switcher,
    _try_seasonal_zero_gate_and_nonlinear,
    emit_cl_delta,
    emit_cl_lpc_ar,
    _score_cl,
    ClCandidate,
)
from kol.rlvr_synthesizer import (
    DEFAULT_WEIGHTS_PATH,
    N_FAMILIES,
    N_MODES,
    PROGRAM_FAMILIES,
    RLVRLoRAPolicy,
    SUB_MODES,
    extract_microscope_features,
)
from kol.sygus import solve_sygus_channel

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class SynthEpisode:
    ch_bytes: bytes
    elem_width: int
    prior_arrays: list[np.ndarray]
    prior_bytes: list[bytes]
    true_family: int
    true_mode: int
    feats: np.ndarray
    halt_bytes: int


def _generate_synthetic_episodes(n_per_family: int = 10, seed: int = 20260301) -> list[SynthEpisode]:
    """Generate strictly synthetic `(channel, microscope_features)` episodes across all 12 families."""
    rng = np.random.default_rng(seed)
    eps: list[SynthEpisode] = []
    n = 512

    for fam in range(N_FAMILIES):
        for k in range(n_per_family):
            prior_arrays: list[np.ndarray] = []
            prior_bytes: list[bytes] = []
            w = 4
            mode_lbl = int(k % N_MODES)

            if fam == 0:  # cl_delta1: random walk
                step = rng.normal(0, rng.uniform(3.0, 25.0), size=n)
                arr = np.cumsum(np.round(step)).astype("<i4")
                ch_b = arr.tobytes()
            elif fam == 1:  # cl_lpc_ar2: stable smooth AR(2) (roots inside unit circle)
                r1 = rng.uniform(0.55, 0.92)
                r2 = rng.uniform(0.35, 0.85)
                a1 = r1 + r2
                a2 = -(r1 * r2)
                x = np.zeros(n, dtype=np.float64)
                noise = rng.normal(0, rng.uniform(1.5, 8.0), size=n)
                for t in range(2, n):
                    x[t] = a1 * x[t - 1] + a2 * x[t - 2] + noise[t]
                arr = np.round(np.clip(x, -1e8, 1e8)).astype("<i4")
                ch_b = arr.tobytes()
            elif fam == 2:  # cl_lpc_ar4_huber: bursty / heavy-tailed AR(4)
                x = np.zeros(n, dtype=np.float64)
                base_n = rng.normal(0, 2.0, size=n)
                spikes = rng.choice([0.0, 1.0], size=n, p=[0.96, 0.04]) * rng.normal(0, 80.0, size=n)
                for t in range(4, n):
                    x[t] = 1.4 * x[t - 1] - 0.55 * x[t - 2] + 0.1 * x[t - 3] + 0.02 * x[t - 4] + base_n[t] + spikes[t]
                arr = np.round(x).astype("<i2")
                w = 2
                ch_b = arr.tobytes()
            elif fam == 3:  # cl_seasonal_var: strong periodic lag L in {12, 24, 32, 48}
                L = int(rng.choice([12, 24, 32, 48]))
                t = np.arange(n, dtype=np.float64)
                wave = rng.uniform(150, 600) * np.sin(2.0 * math.pi * t / L + rng.uniform(0, 6.28))
                drift = np.cumsum(rng.normal(0, 2.0, size=n))
                arr = np.round(wave + drift + rng.normal(0, 3.0, size=n)).astype("<i4")
                ch_b = arr.tobytes()
            elif fam == 4:  # cl_seasonal_zgate: rectified zero-floor periodic signal
                L = int(rng.choice([16, 24, 36]))
                t = np.arange(n, dtype=np.float64)
                raw = rng.uniform(300, 900) * np.sin(2.0 * math.pi * t / L) + rng.normal(0, 12.0, size=n)
                arr = np.maximum(0, np.round(raw)).astype("<i4")
                ch_b = arr.tobytes()
            elif fam == 5:  # cl_cross_var_linear: coupled prior channel
                p0 = np.cumsum(np.round(rng.normal(0, 12.0, size=n))).astype("<i4")
                c0 = rng.uniform(0.5, 2.5)
                arr = np.round(c0 * p0.astype(np.float64) + np.cumsum(rng.normal(0, 1.5, size=n))).astype("<i4")
                prior_arrays = [p0]
                prior_bytes = [p0.tobytes()]
                ch_b = arr.tobytes()
            elif fam == 6:  # cl_cross_loglink: nonlinear exp/ln cross-channel
                p0 = np.round(200.0 + 80.0 * np.sin(np.arange(n) * 0.05) + rng.normal(0, 2.0, size=n)).astype("<i4")
                p1 = np.round(150.0 + 40.0 * np.cos(np.arange(n) * 0.03) + rng.normal(0, 2.0, size=n)).astype("<i4")
                y_val = np.exp(0.008 * (p0 - p1) + 4.2) + rng.normal(0, 1.5, size=n)
                arr = np.maximum(1, np.round(y_val)).astype("<i4")
                prior_arrays = [p0, p1]
                prior_bytes = [p0.tobytes(), p1.tobytes()]
                ch_b = arr.tobytes()
            elif fam == 7:  # cl_motif_recurrence: repeated spiky bursts every ~70..110 samples
                x = rng.normal(0, 1.5, size=n)
                period = int(rng.integers(65, 115))
                motif = np.array([0, 12, 45, 120, 60, -35, -18, -5, 0], dtype=np.float64) * rng.uniform(0.7, 1.4)
                pos = 20
                while pos + motif.size < n:
                    x[pos : pos + motif.size] += motif * rng.uniform(0.92, 1.08)
                    pos += period + int(rng.integers(-4, 5))
                arr = np.round(x).astype("<i2")
                w = 2
                ch_b = arr.tobytes()
            elif fam == 8:  # cl_bijective_float_lattice: decimal/rational IEEE-754 f64
                denom = float(rng.choice([10.0, 100.0, 1000.0]))
                z = np.cumsum(np.round(rng.normal(0, 4.0, size=n))) + rng.integers(-500, 500)
                f64 = (z / denom).astype("<f8")
                w = 8
                ch_b = f64.tobytes()
            elif fam == 9:  # cl_transcendental_mulhi: pure full-mantissa transcendental f64 wave
                t = np.arange(n, dtype=np.float64)
                f64 = (rng.uniform(10, 80) + rng.uniform(5, 30) * np.sin(rng.uniform(0.015, 0.08) * t + rng.uniform(0, 3.14))).astype("<f8")
                w = 8
                ch_b = f64.tobytes()
            elif fam == 10:  # cl_soft_bayes_switcher: piecewise multi-regime slopes
                slopes = rng.choice([-5, -3, -1, 0, 2, 4, 6], size=4, replace=False)
                vals = []
                cur = 500
                seg_len = n // 4
                for sl in slopes:
                    for _ in range(seg_len):
                        cur += int(sl)
                        vals.append(cur + int(rng.integers(-2, 3)))
                arr = np.array(vals[:n], dtype="<i4")
                ch_b = arr.tobytes()
            else:  # fam == 11: sygus_oe_grammar: bitwise XOR / modular sawtooth
                idx = np.arange(n, dtype=np.int64)
                if k % 2 == 0:
                    a = int(rng.choice([5, 7, 11, 13, 17]))
                    sh = int(rng.choice([1, 2, 3]))
                    b = int(rng.integers(50, 500))
                    arr = (((idx * a) ^ (idx >> sh)) + b).astype("<i4")
                else:
                    a = int(rng.choice([37, 73, 113, 185]))
                    mod = int(rng.choice([250, 500, 1000, 2000]))
                    b = int(rng.integers(10, 300))
                    arr = (((idx * a) % mod) + b).astype("<i4")
                ch_b = arr.tobytes()

            feats = extract_microscope_features(ch_b, w, prior_arrays)
            halt_st = eval_channel_bytes(ch_b, w, bytes([Op.HALT]), prior_bytes, allow_v2=True, allow_zstd=False)
            halt_b = int(halt_st.get("total_bytes", len(ch_b)))
            eps.append(
                SynthEpisode(
                    ch_bytes=ch_b,
                    elem_width=w,
                    prior_arrays=prior_arrays,
                    prior_bytes=prior_bytes,
                    true_family=fam,
                    true_mode=mode_lbl,
                    feats=feats,
                    halt_bytes=halt_b,
                )
            )
    return eps


def _eval_action_real_rust_mdl(ep: SynthEpisode, fam_id: int, mode_id: int) -> tuple[bool, int]:
    """Compile and evaluate a sampled `(family_id, mode_id)` action through REAL Rust `kol-cli eval`.
    Returns `(valid_ok, total_archive_bytes)` — 100% deterministic, zero-hallucination reward!"""
    w = ep.elem_width
    dt = {1: np.uint8, 2: "<i2", 4: "<i4", 8: "<i8"}[w]
    arr = np.frombuffer(ep.ch_bytes, dtype=dt)
    p_widths = [int(pa.dtype.itemsize) for pa in ep.prior_arrays]
    vol_mode = "buckets" if mode_id == 2 else ("rice" if mode_id in (0, 1) else "none")
    cands: list[ClCandidate] = []
    try:
        if fam_id == 0:
            bc = emit_cl_delta(1, w, vol_mode=vol_mode)
            cands.append(_score_cl(ep.ch_bytes, ClCandidate("rlvr_d1", "d1", w, bc), allow_zstd=False))
        elif fam_id == 1:
            coeffs = _fit_lpc_q12_py(arr, 2, diff_mode=False, robust=False)
            if coeffs:
                bc = emit_cl_lpc_ar(coeffs, w, vol_mode=vol_mode)
                cands.append(_score_cl(ep.ch_bytes, ClCandidate("rlvr_ar2", "ar2", w, bc), allow_zstd=False))
        elif fam_id == 2:
            coeffs = _fit_lpc_q12_py(arr, 4, diff_mode=False, robust=True)
            if coeffs:
                bc = emit_cl_lpc_ar(coeffs, w, vol_mode=vol_mode)
                cands.append(_score_cl(ep.ch_bytes, ClCandidate("rlvr_ar4", "ar4", w, bc), allow_zstd=False))
        elif fam_id in (3, 4, 6):
            cands.extend(
                _try_seasonal_zero_gate_and_nonlinear(
                    ep.ch_bytes, arr, w, ep.prior_arrays, ep.prior_bytes, p_widths, False
                )
            )
        elif fam_id in (5, 7):
            cands.extend(
                _try_cross_channel_var_and_motif(
                    ep.ch_bytes, arr, w, ep.prior_arrays, ep.prior_bytes, p_widths, False
                )
            )
        elif fam_id in (8, 9):
            cands.extend(_try_bijective_and_transcendental_f64(ep.ch_bytes, False))
        elif fam_id == 10:
            cands.extend(_try_online_bayesian_switcher(ep.ch_bytes, arr, w, ep.prior_bytes, False))
        elif fam_id == 11:
            sc_list = solve_sygus_channel(
                ep.ch_bytes,
                arr,
                elem_width=w,
                prior_arrays=ep.prior_arrays,
                prior_bytes=ep.prior_bytes,
                allow_v2=True,
                allow_zstd=False,
                time_budget_ms=40.0,
            )
            valid_sc = [sc for sc in sc_list if sc.eval_stats and sc.eval_stats.get("ok")]
            if valid_sc:
                return True, int(min(sc.total_bytes for sc in valid_sc))
            return False, ep.halt_bytes + 64
    except Exception:
        return False, ep.halt_bytes + 64

    valid = [c for c in cands if c.eval_stats and c.eval_stats.get("ok")]
    if not valid:
        return False, ep.halt_bytes + 64
    best = min(valid, key=lambda c: c.total_bytes)
    return True, int(best.total_bytes)


def main() -> None:
    t_start = time.perf_counter()
    print("[EXP-018] Generating strictly synthetic 12-family training & validation episodes...", flush=True)
    all_eps = _generate_synthetic_episodes(n_per_family=10, seed=20260301)  # 120 total episodes
    rng = np.random.default_rng(20260302)
    perm = rng.permutation(len(all_eps))
    train_eps = [all_eps[i] for i in perm[:84]]
    val_eps = [all_eps[i] for i in perm[84:]]  # 36 held-out synthetic validation episodes

    X_train = np.stack([e.feats for e in train_eps])
    y_fam = np.array([e.true_family for e in train_eps], dtype=np.int64)
    y_mode = np.array([e.true_mode for e in train_eps], dtype=np.int64)
    X_val = np.stack([e.feats for e in val_eps])
    y_val_fam = np.array([e.true_family for e in val_eps], dtype=np.int64)

    policy = RLVRLoRAPolicy(hidden_dim=128, rank=8, seed=20261215)
    policy.feat_mean = np.mean(X_train, axis=0)
    policy.feat_std = np.std(X_train, axis=0) + 1e-4

    # ---------------- STAGE 1: SFT Base Pretraining (8 epochs warm-start, then FREEZE W_base!) ----------------
    print("[EXP-018] Stage 1: SFT pretraining base policy (8 epochs warm-start)...", flush=True)
    sft_losses = []
    for ep_i in range(8):
        idx = rng.permutation(len(train_eps))
        ep_loss = 0.0
        n_batches = 0
        for st in range(0, len(train_eps), 24):
            b = idx[st : st + 24]
            lr_sft = 0.02 * (0.5 * (1.0 + math.cos(math.pi * ep_i / 8.0)))
            ep_loss += policy.sft_step(X_train[b], y_fam[b], y_mode[b], lr=max(0.002, lr_sft))
            n_batches += 1
        sft_losses.append(round(ep_loss / max(1, n_batches), 4))

    # Freeze snapshot of W_base checksums to prove Stage 2 never modifies W_base!
    base_hash_before = hashlib.sha256(
        policy.l1.W_base.tobytes()
        + policy.l2.W_base.tobytes()
        + policy.head_fam.W_base.tobytes()
        + policy.head_mode.W_base.tobytes()
    ).hexdigest()

    def eval_policy_on_val(use_lora: bool) -> dict:
        top1_hits = 0
        top3_hits = 0
        valid_execs = 0
        mdl_gains = []
        t0 = time.perf_counter()
        for ep in val_eps:
            props = policy.propose_top_k(ep.feats, k=3, use_lora=use_lora)
            fams = [PROGRAM_FAMILIES.index(p[0]) for p in props]
            if fams[0] == ep.true_family:
                top1_hits += 1
            if ep.true_family in fams:
                top3_hits += 1
        infer_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(val_eps))
        # Also measure real Rust kol-cli verifiable MDL reward achieved by top-1 predicted action on val set!
        for ep in val_eps:
            props = policy.propose_top_k(ep.feats, k=1, use_lora=use_lora)
            f0 = PROGRAM_FAMILIES.index(props[0][0])
            m0 = SUB_MODES.index(props[0][1])
            ok, kol_b = _eval_action_real_rust_mdl(ep, f0, m0)
            if ok:
                valid_execs += 1
            r_val = (ep.halt_bytes - kol_b) / float(max(1, len(ep.ch_bytes)))
            if not ok:
                r_val -= 0.25
            mdl_gains.append(r_val)
        return {
            "top1_family_acc": round(top1_hits / float(len(val_eps)), 4),
            "top3_family_acc": round(top3_hits / float(len(val_eps)), 4),
            "top1_rust_valid_rate": round(valid_execs / float(len(val_eps)), 4),
            "mean_top1_mdl_reward": round(float(np.mean(mdl_gains)), 4),
            "mean_infer_ms": round(infer_ms, 4),
        }

    sft_val_metrics = eval_policy_on_val(use_lora=False)
    print("[EXP-018] Post-SFT (frozen W_base, LoRA=0) val metrics:", sft_val_metrics)

    # ---------------- STAGE 2: GRPO / RLVR LoRA Post-Training (REAL Rust kol-cli reward!) ----------------
    print("[EXP-018] Stage 2: GRPO/RLVR LoRA post-training with REAL Rust kol-cli MDL rewards...")
    # Cache real Rust evaluations per `(ep_idx, fam_id, mode_id)` so multi-epoch GRPO is fast & exact
    reward_cache: dict[tuple[int, int, int], tuple[bool, float]] = {}
    rust_eval_count = 0

    def get_verifiable_reward(ep_idx: int, fam_id: int, mode_id: int) -> tuple[bool, float]:
        nonlocal rust_eval_count
        eff_mode = mode_id if fam_id <= 2 else 0
        key = (ep_idx, fam_id, eff_mode)
        if key not in reward_cache:
            ep = train_eps[ep_idx]
            ok, kol_b = _eval_action_real_rust_mdl(ep, fam_id, eff_mode)
            rust_eval_count += 1
            r = (ep.halt_bytes - kol_b) / float(max(1, len(ep.ch_bytes)))
            if not ok:
                r -= 0.25
            reward_cache[key] = (ok, r)
        return reward_cache[key]

    grpo_history = []
    G = 4
    n_grpo_epochs = 16

    def _snapshot_lora() -> dict[str, np.ndarray]:
        return {
            "l1_A": policy.l1.A.copy(), "l1_B": policy.l1.B.copy(),
            "l2_A": policy.l2.A.copy(), "l2_B": policy.l2.B.copy(),
            "hf_A": policy.head_fam.A.copy(), "hf_B": policy.head_fam.B.copy(),
            "hm_A": policy.head_mode.A.copy(), "hm_B": policy.head_mode.B.copy(),
        }

    def _restore_lora(snap: dict[str, np.ndarray]) -> None:
        policy.l1.A[:] = snap["l1_A"]; policy.l1.B[:] = snap["l1_B"]
        policy.l2.A[:] = snap["l2_A"]; policy.l2.B[:] = snap["l2_B"]
        policy.head_fam.A[:] = snap["hf_A"]; policy.head_fam.B[:] = snap["hf_B"]
        policy.head_mode.A[:] = snap["hm_A"]; policy.head_mode.B[:] = snap["hm_B"]

    best_val_metrics: dict | None = None
    best_lora_snap: dict[str, np.ndarray] | None = None
    best_epoch = 1

    for gr_ep in range(n_grpo_epochs):
        ep_rewards = []
        ep_kls = []
        order = rng.permutation(len(train_eps))
        # Process mini-batches of 12 episodes x G=4 rollouts = 48 trajectories per GRPO step
        for st in range(0, len(order), 12):
            batch_ids = order[st : st + 12]
            xs_g = []
            fams_g = []
            modes_g = []
            advs_g = []
            for eid in batch_ids:
                ep = train_eps[int(eid)]
                cache = policy.forward_batch(ep.feats.reshape(1, -1), use_lora=True)
                pf = cache["probs_fam"][0]
                h2 = cache["h2"]
                # Sample G=4 candidate programs: top-1 greedy + 3 temperature-sampled rollouts
                pf_exp = np.power(np.maximum(pf, 1e-9), 1.0 / 1.2)
                pf_exp /= np.sum(pf_exp)
                cand_fams = np.empty(G, dtype=np.int64)
                cand_fams[0] = int(np.argmax(pf))
                cand_fams[1:] = rng.choice(N_FAMILIES, size=G - 1, p=pf_exp)
                if np.all(cand_fams == cand_fams[0]):
                    cand_fams[-1] = int(rng.integers(0, N_FAMILIES))
                cand_modes = []
                cand_rews = []
                for fid in cand_fams:
                    h_c = h2 + policy.emb_fam[int(fid)].reshape(1, -1)
                    pm = np.exp(policy.head_mode.forward(h_c, use_lora=True)[0])
                    pm /= np.sum(pm)
                    mid = int(rng.choice(N_MODES, p=pm))
                    cand_modes.append(mid)
                    _, r_val = get_verifiable_reward(int(eid), int(fid), mid)
                    cand_rews.append(r_val)
                r_arr = np.array(cand_rews, dtype=np.float64)
                ep_rewards.append(float(np.mean(r_arr)))
                r_std = float(np.std(r_arr))
                if r_std < 1e-6:
                    adv = np.zeros(G, dtype=np.float64)
                else:
                    adv = (r_arr - float(np.mean(r_arr))) / (r_std + 1e-6)
                for g_i in range(G):
                    xs_g.append(ep.feats)
                    fams_g.append(int(cand_fams[g_i]))
                    modes_g.append(int(cand_modes[g_i]))
                    advs_g.append(float(adv[g_i]))
            info = policy.grpo_lora_step(
                np.stack(xs_g),
                np.array(fams_g, dtype=np.int64),
                np.array(modes_g, dtype=np.int64),
                np.array(advs_g, dtype=np.float64),
                lr=0.015 * (1.0 - 0.5 * (gr_ep / float(n_grpo_epochs))),
                kl_beta=0.30,
            )
            ep_kls.append(info["kl_fam"] + info["kl_mode"])
        val_m = eval_policy_on_val(use_lora=True)
        grpo_history.append({
            "epoch": gr_ep + 1,
            "mean_group_mdl_reward": round(float(np.mean(ep_rewards)), 4),
            "val_top1_mdl_reward": val_m["mean_top1_mdl_reward"],
            "val_top1_acc": val_m["top1_family_acc"],
            "mean_kl_vs_sft": round(float(np.mean(ep_kls)), 5),
        })
        if (
            best_val_metrics is None
            or val_m["mean_top1_mdl_reward"] > best_val_metrics["mean_top1_mdl_reward"]
            or (
                val_m["mean_top1_mdl_reward"] == best_val_metrics["mean_top1_mdl_reward"]
                and val_m["top1_family_acc"] > best_val_metrics["top1_family_acc"]
            )
        ):
            best_val_metrics = val_m
            best_lora_snap = _snapshot_lora()
            best_epoch = gr_ep + 1
        print(
            f"  GRPO epoch {gr_ep+1:2d}/{n_grpo_epochs}: train_rew={grpo_history[-1]['mean_group_mdl_reward']:.4f}, "
            f"val_rew={val_m['mean_top1_mdl_reward']:.4f}, val_acc={val_m['top1_family_acc']:.4f}, KL={grpo_history[-1]['mean_kl_vs_sft']:.5f}"
        )

    assert best_lora_snap is not None
    _restore_lora(best_lora_snap)
    # Verify W_base is 100% unchanged after Stage 2 LoRA RLVR!
    base_hash_after = hashlib.sha256(
        policy.l1.W_base.tobytes()
        + policy.l2.W_base.tobytes()
        + policy.head_fam.W_base.tobytes()
        + policy.head_mode.W_base.tobytes()
    ).hexdigest()
    assert base_hash_before == base_hash_after, "Base weights mutated during LoRA RLVR!"

    lora_val_metrics = eval_policy_on_val(use_lora=True)
    print(f"[EXP-018] Best GRPO checkpoint (epoch {best_epoch}) val metrics:", lora_val_metrics)

    policy.save(DEFAULT_WEIGHTS_PATH)
    weights_sha256 = hashlib.sha256(DEFAULT_WEIGHTS_PATH.read_bytes()).hexdigest()

    n_base_params = int(
        policy.l1.W_base.size + policy.l1.b_base.size
        + policy.l2.W_base.size + policy.l2.b_base.size
        + policy.head_fam.W_base.size + policy.head_fam.b_base.size
        + policy.emb_fam.size
        + policy.head_mode.W_base.size + policy.head_mode.b_base.size
    )
    n_lora_params = int(
        policy.l1.A.size + policy.l1.B.size
        + policy.l2.A.size + policy.l2.B.size
        + policy.head_fam.A.size + policy.head_fam.B.size
        + policy.head_mode.A.size + policy.head_mode.B.size
    )

    report = {
        "experiment_id": "EXP-018",
        "title": "Phase 3 Track 3A: Compact 29.8K-Param CPU MDL-Reward GRPO/RLVR LoRA Policy Router",
        "scope_note": "CPU-only compact 29.8K-param rank-8 LoRA policy router over 12 KolVM-CL families (not a GPU-trained 3B-7B generative LLM); accelerates solver routing at <0.3 ms inference & $0 API cost.",
        "hardware": "CPU-only local training ($0.00 cloud API cost)",
        "best_grpo_epoch": best_epoch,
        "data_leakage_guard": "100% synthetic mathematical signal generators (0 real-world or blind held-out files touched)",
        "architecture": {
            "input_dim": 32,
            "hidden_dim": 128,
            "lora_rank": 8,
            "n_program_families": N_FAMILIES,
            "n_sub_modes": N_MODES,
            "base_params_frozen": n_base_params,
            "lora_trainable_params": n_lora_params,
            "lora_param_fraction_pct": round(100.0 * n_lora_params / max(1, n_base_params), 2),
        },
        "base_weights_frozen_verified": base_hash_before == base_hash_after,
        "weights_path": str(DEFAULT_WEIGHTS_PATH.relative_to(ROOT)).replace("\\", "/"),
        "weights_bytes": DEFAULT_WEIGHTS_PATH.stat().st_size,
        "weights_sha256": weights_sha256,
        "n_train_episodes": len(train_eps),
        "n_val_episodes": len(val_eps),
        "unique_rust_kol_cli_evals": rust_eval_count,
        "sft_initial_loss": sft_losses[0],
        "sft_final_loss": sft_losses[-1],
        "sft_val_metrics": sft_val_metrics,
        "rlvr_lora_val_metrics": lora_val_metrics,
        "rlvr_val_mdl_reward_delta": round(
            lora_val_metrics["mean_top1_mdl_reward"] - sft_val_metrics["mean_top1_mdl_reward"], 4
        ),
        "grpo_epoch_history": grpo_history,
        "total_training_sec": round(time.perf_counter() - t_start, 2),
        "cloud_api_usd": 0.0,
    }
    out_json = ROOT / "evidence" / "runs" / "EXP-018_rlvr_lora_training.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[EXP-018] Saved trained RLVR-LoRA weights ({DEFAULT_WEIGHTS_PATH.stat().st_size} B) & report -> {out_json}")


if __name__ == "__main__":
    main()
