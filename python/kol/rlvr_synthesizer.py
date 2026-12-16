"""Phase 3 Track 3A: Local MDL-Reward RLVR / LoRA Specialist Program Synthesizer (`$0` API cost).

Architecture:
- Input: 32-dim domain-agnostic feature vector extracted strictly from the 10-Instrument
  Mathematical Diagnostic Panel (`microscope.py`).
- Backbone: 2-layer residual MLP/attention-gated neural policy (`d_hidden = 128`) with frozen
  SFT base weights `W_base` + trainable **Rank-8 Low-Rank Adaptation (`LoRA`)** matrices `(A, B)`
  (`W_eff = W_base + (alpha / r) * (A @ B)`) on every linear projection.
- Autoregressive 2-Token Program-Grammar Action Head:
  - Token 1 (`family_id` in `0..11`): selects the executable `KolVM-CL` synthesis family
  - Token 2 (`mode_id` in `0..3`, conditioned on Token 1 embedding): selects coding/context mode
- Training Pipeline:
  1. Stage 1 (SFT): Supervised pretraining on synthetic `(Microscope -> KolVM-CL Program)` traces;
     freezes `W_base` permanently.
  2. Stage 2 (GRPO / RLVR LoRA): Samples groups of `G = 4` candidate programs from the LoRA
     policy, compiles each to real `KolVM-CL` bytecode, evaluates each via **real Rust `kol-cli eval`**,
     and updates ONLY the LoRA `(A, B)` weights using exact deterministic lossless `.kol` archive
     size as a 100% verifiable, zero-hallucination reward (`R = (L_halt - L_kol) / L_raw`) with
     KL regularization to the frozen SFT reference policy.

Zero domain-named branches. Runs inference locally in `< 0.5 ms` at `$0.00` API cost.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from kol.microscope import profile_channel, run_10_instrument_panel

DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "rlvr_lora_v1.npz"

PROGRAM_FAMILIES: tuple[str, ...] = (
    "cl_delta1",                 # 0: 1st-order causal delta + adaptive volatility
    "cl_lpc_ar2",                # 1: 2nd-order causal LPC-AR + adaptive Rice
    "cl_lpc_ar4_huber",          # 2: Huber-robust 4th-order LPC + volatility buckets
    "cl_seasonal_var",           # 3: ACF-lag seasonal diff-VAR
    "cl_seasonal_zgate",         # 4: Seasonal diff-VAR + support-boundary zero gate
    "cl_cross_var_linear",       # 5: Cross-channel causal linear VAR
    "cl_cross_loglink",          # 6: Cross-channel nonlinear log/exp GLM
    "cl_motif_recurrence",       # 7: Unsupervised MAD-burst EMA motif template
    "cl_bijective_float_lattice",# 8: Unsupervised rational-lattice STEP_LATENT + MUL_HI_U
    "cl_transcendental_mulhi",   # 9: Q2.61 MUL_HI_S transcendental harmonic
    "cl_soft_bayes_switcher",    # 10: Soft-KolVM leaky-Bayes multi-regime switcher
    "sygus_oe_grammar",          # 11: Bottom-up observational-equivalence SyGuS
)

SUB_MODES: tuple[str, ...] = (
    "rice_fast",
    "rice_smooth",
    "multi_ctx_buckets",
    "ar2_enhanced",
)

FEAT_DIM = 32
N_FAMILIES = len(PROGRAM_FAMILIES)
N_MODES = len(SUB_MODES)

_DTYPE_FOR_WIDTH = {1: np.uint8, 2: "<i2", 4: "<i4", 8: "<i8"}


def _safe_log1p(v: float) -> float:
    return math.log1p(max(0.0, float(v))) if math.isfinite(v) else 0.0


def extract_microscope_features(
    ch_bytes: bytes,
    elem_width: int,
    prior_arrays: Sequence[np.ndarray] = (),
) -> np.ndarray:
    """Extract a fixed 32-dim strictly domain-agnostic feature vector from the 10-Instrument
    Microscope Panel for any channel."""
    dt = _DTYPE_FOR_WIDTH.get(elem_width, np.uint8)
    arr = np.frombuffer(ch_bytes, dtype=dt)
    n = int(arr.size)
    feats = np.zeros(FEAT_DIM, dtype=np.float64)
    if n < 16:
        return feats

    prof = profile_channel(0, arr, elem_width=elem_width)
    panel = run_10_instrument_panel(arr, elem_width=elem_width, prior_arrays=list(prior_arrays))

    af = arr[: min(n, 4096)].astype(np.float64)
    d1 = np.diff(af)
    d2 = np.diff(af, n=2) if af.size >= 4 else np.zeros(1)
    d1_mad = float(np.median(np.abs(d1))) if d1.size else 0.0
    d2_mad = float(np.median(np.abs(d2))) if d2.size else 0.0
    d1_abs_p99 = float(np.percentile(np.abs(d1), 99)) if d1.size else 0.0
    burst_ratio = d1_abs_p99 / (d1_mad + 1.0)

    # Periodic ACF peak check (domain-agnostic lags 4..96)
    acf_peak_lag = 0.0
    acf_peak_val = 0.0
    if d1.size >= 128:
        dc = d1 - float(np.mean(d1))
        denom = float(np.dot(dc, dc)) + 1e-12
        max_l = min(96, d1.size // 3)
        best_r = -1.0
        best_l = 0
        for lag in range(4, max_l):
            r = float(np.dot(dc[:-lag], dc[lag:]) / denom)
            if r > best_r:
                best_r = r
                best_l = lag
        acf_peak_val = max(0.0, best_r)
        acf_peak_lag = float(best_l) / 96.0

    # Lag-2 ACF
    lag2_acf = 0.0
    if af.size >= 16:
        ac = af - float(np.mean(af))
        dn = float(np.dot(ac, ac)) + 1e-12
        lag2_acf = float(np.dot(ac[:-2], ac[2:]) / dn)

    # Zero-inflation / support boundary indicator
    zero_frac = float(np.mean(af == 0.0))
    min_is_zero = 1.0 if float(np.min(af)) == 0.0 else 0.0

    # IEEE-754 f64 candidate & rational lattice indicator (strictly bit-level, domain-agnostic)
    is_f64 = 0.0
    lat_match = 0.0
    f64_harm_snr = 0.0
    if elem_width == 8 and len(ch_bytes) % 8 == 0:
        f64 = np.frombuffer(ch_bytes[: min(len(ch_bytes), 4096 * 8)], dtype="<f8")
        if np.all(np.isfinite(f64)):
            u64 = f64.view(np.uint64)
            exps = ((u64 >> 52) & 0x7FF).astype(np.int64) - 1023
            nz = (u64 & 0x7FFF_FFFF_FFFF_FFFF) != 0
            if int(np.sum(nz)) >= f64.size // 4 and float(np.mean((exps[nz] >= -50) & (exps[nz] <= 50))) >= 0.85:
                is_f64 = 1.0
                from kol.cl_solvers import _discover_float_lattice
                lat = _discover_float_lattice(f64)
                if lat is not None:
                    lat_match = float(lat[4])
                xc = f64 - float(np.mean(f64))
                if float(np.std(xc)) > 1e-12:
                    sp = np.abs(np.fft.rfft(xc * np.hanning(f64.size)))
                    sp[0] = 0.0
                    if sp.size > 4:
                        f64_harm_snr = float(np.max(sp) / (float(np.median(sp)) + 1e-15))

    # Cross-channel linear and log correlation with prior channels
    max_p_corr = 0.0
    max_p_log_corr = 0.0
    if prior_arrays:
        y0 = af
        y0_c = y0 - float(np.mean(y0))
        y0_n = float(np.linalg.norm(y0_c)) + 1e-12
        y_pos = y0 > 0
        yl = np.log(np.maximum(y0, 1.0)) if float(np.mean(y_pos)) > 0.8 else None
        yl_c = (yl - float(np.mean(yl))) if yl is not None else None
        yl_n = (float(np.linalg.norm(yl_c)) + 1e-12) if yl_c is not None else 1.0
        for pa in prior_arrays:
            if pa.size < af.size:
                continue
            pf = pa[: af.size].astype(np.float64)
            pc = pf - float(np.mean(pf))
            pn = float(np.linalg.norm(pc)) + 1e-12
            max_p_corr = max(max_p_corr, abs(float(np.dot(y0_c, pc) / (y0_n * pn))))
            if yl_c is not None:
                max_p_log_corr = max(max_p_log_corr, abs(float(np.dot(yl_c, pc) / (yl_n * pn))))
            if float(np.mean(pf > 0)) > 0.8:
                pl = np.log(np.maximum(pf, 1.0))
                plc = pl - float(np.mean(pl))
                pln = float(np.linalg.norm(plc)) + 1e-12
                max_p_log_corr = max(max_p_log_corr, abs(float(np.dot(y0_c, plc) / (y0_n * pln))))

    # Regime non-stationarity across K=8 windows
    distinct_slope_count = 0
    if af.size >= 256:
        ws = []
        wlen = min(256, af.size // 8)
        for k in range(8):
            st = (k * (af.size - wlen)) // 7
            ws.append(int(round(float(np.median(np.diff(af[st : st + wlen]))))))
        ds: list[int] = []
        for s in sorted(ws):
            if not ds or abs(s - ds[-1]) >= max(1, int(0.15 * abs(s))):
                ds.append(s)
        distinct_slope_count = len(ds)

    wht = panel["inst3_wht_bitwise"]
    bm = panel["inst4_berlekamp_massey"]
    wrap = panel["inst9_wrap_jumps"]
    bitp = panel["inst8_bit_byte_plane_mi"]
    vol = panel["inst10_changepoints_volatility"]

    feats[0] = _safe_log1p(prof.std)
    feats[1] = _safe_log1p(abs(prof.diff1_median))
    feats[2] = _safe_log1p(d1_mad)
    feats[3] = _safe_log1p(d2_mad)
    feats[4] = min(5.0, d2_mad / (d1_mad + 1.0))
    feats[5] = float(np.clip(prof.lag1_acf, -1.0, 1.0))
    feats[6] = float(np.clip(lag2_acf, -1.0, 1.0))
    feats[7] = _safe_log1p(prof.fft_peak_snr)
    feats[8] = _safe_log1p(f64_harm_snr)
    feats[9] = acf_peak_lag
    feats[10] = acf_peak_val
    feats[11] = min(1.0, len(panel["inst5_matrix_pencil_poles"]) / 4.0)
    feats[12] = _safe_log1p(wht["wht_peak_snr"])
    feats[13] = min(2.0, float(wht["best_shift_xor_ratio"]))
    feats[14] = _safe_log1p(bm["f2_lsb"]["linear_complexity"])
    feats[15] = min(1.0, float(bm["z32_order"] or 0) / 8.0)
    feats[16] = 1.0 if wrap["wrap_modulus"] is not None else 0.0
    feats[17] = _safe_log1p(abs(float(wrap["dominant_step"] or 0)))
    feats[18] = is_f64
    feats[19] = lat_match
    feats[20] = zero_frac
    feats[21] = min_is_zero
    feats[22] = 1.0 if (panel["inst6_lll_gcd_lattice"]["diff_gcd"] or 1) > 1 else 0.0
    feats[23] = float(bitp["active_bit_count"]) / float(max(1, elem_width * 8))
    feats[24] = _safe_log1p(vol["local_volatility_contrast"])
    feats[25] = min(1.0, len(prof.change_points) / 6.0)
    feats[26] = min(1.0, float(distinct_slope_count) / 6.0)
    feats[27] = 1.0 if len(prior_arrays) > 0 else 0.0
    feats[28] = max_p_corr
    feats[29] = max_p_log_corr
    feats[30] = _safe_log1p(burst_ratio)
    feats[31] = float(elem_width) / 8.0
    return np.nan_to_num(feats, nan=0.0, posinf=5.0, neginf=-5.0)


# ==================== 2. FROZEN-BASE + RANK-8 LORA NEURAL POLICY ====================


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(np.clip(z, -40.0, 40.0))
    return e / np.sum(e, axis=-1, keepdims=True)


@dataclass
class LoRALayer:
    """Linear layer `y = x @ (W_base + (alpha/r) * (A @ B)) + b` with frozen `W_base` and
    trainable low-rank LoRA adapters `A: (in_dim, rank)` and `B: (rank, out_dim)`."""

    W_base: np.ndarray
    b_base: np.ndarray
    A: np.ndarray
    B: np.ndarray
    alpha: float = 16.0

    @property
    def rank(self) -> int:
        return int(self.A.shape[1])

    @property
    def scale(self) -> float:
        return self.alpha / float(max(1, self.rank))

    def effective_W(self) -> np.ndarray:
        return self.W_base + self.scale * (self.A @ self.B)

    def forward(self, x: np.ndarray, use_lora: bool = True) -> np.ndarray:
        if use_lora:
            return x @ self.W_base + self.scale * ((x @ self.A) @ self.B) + self.b_base
        return x @ self.W_base + self.b_base

    def backward_base(self, x: np.ndarray, dy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Stage 1 SFT gradient w.r.t. `(dx, dW_base, db_base)`."""
        dW = x.T @ dy
        db = np.sum(dy, axis=0)
        dx = dy @ self.W_base.T
        return dx, dW, db

    def backward_lora(self, x: np.ndarray, dy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Stage 2 RLVR/GRPO gradient w.r.t. `(dx, dA, dB)` while keeping `W_base` 100% FROZEN!"""
        s = self.scale
        xA = x @ self.A                  # (N, r)
        dB = s * (xA.T @ dy)             # (r, out)
        d_xA = s * (dy @ self.B.T)       # (N, r)
        dA = x.T @ d_xA                  # (in, r)
        dx = dy @ self.effective_W().T   # (N, in)
        return dx, dA, dB


class RLVRLoRAPolicy:
    """2-Token Autoregressive Neural Program Policy with Frozen Base + Rank-8 LoRA Adapters.

    Forward:
      h1 = tanh(L1(x_norm))
      h2 = tanh(L2(h1)) + h1                  # residual hidden block (d = 128)
      p_fam = softmax(HeadFam(h2))            # Token 1: program family (12 classes)
      p_mode(fam) = softmax(HeadMode(h2 + EmbFam[fam]))  # Token 2: conditioned on Token 1
    """

    def __init__(self, hidden_dim: int = 128, rank: int = 8, seed: int = 20261215) -> None:
        rng = np.random.default_rng(seed)
        self.hidden_dim = hidden_dim
        self.rank = rank
        self.feat_mean = np.zeros(FEAT_DIM, dtype=np.float64)
        self.feat_std = np.ones(FEAT_DIM, dtype=np.float64)

        def make_layer(d_in: int, d_out: int) -> LoRALayer:
            lim = math.sqrt(2.0 / (d_in + d_out))
            W = rng.normal(0.0, lim, size=(d_in, d_out))
            b = np.zeros(d_out, dtype=np.float64)
            A = rng.normal(0.0, 0.05, size=(d_in, rank))
            B = np.zeros((rank, d_out), dtype=np.float64)  # Standard LoRA zero-init on B!
            return LoRALayer(W, b, A, B, alpha=float(2 * rank))

        self.l1 = make_layer(FEAT_DIM, hidden_dim)
        self.l2 = make_layer(hidden_dim, hidden_dim)
        self.head_fam = make_layer(hidden_dim, N_FAMILIES)
        self.emb_fam = rng.normal(0.0, 0.1, size=(N_FAMILIES, hidden_dim))
        self.head_mode = make_layer(hidden_dim, N_MODES)

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.feat_mean) / np.maximum(self.feat_std, 1e-4), -6.0, 6.0)

    def forward_batch(
        self,
        x_raw: np.ndarray,
        fam_ids: Optional[np.ndarray] = None,
        use_lora: bool = True,
    ) -> dict[str, np.ndarray]:
        x = self.normalize(x_raw)
        z1 = self.l1.forward(x, use_lora=use_lora)
        h1 = np.tanh(z1)
        z2 = self.l2.forward(h1, use_lora=use_lora)
        h2 = np.tanh(z2) + h1
        logits_fam = self.head_fam.forward(h2, use_lora=use_lora)
        probs_fam = _softmax(logits_fam)

        if fam_ids is None:
            fam_ids = np.argmax(probs_fam, axis=-1)
        h_cond = h2 + self.emb_fam[fam_ids]
        logits_mode = self.head_mode.forward(h_cond, use_lora=use_lora)
        probs_mode = _softmax(logits_mode)
        return {
            "x": x,
            "h1": h1,
            "h2": h2,
            "z2": z2,
            "h_cond": h_cond,
            "fam_ids": fam_ids,
            "logits_fam": logits_fam,
            "probs_fam": probs_fam,
            "logits_mode": logits_mode,
            "probs_mode": probs_mode,
        }

    def propose_top_k(
        self,
        feats: np.ndarray,
        k: int = 4,
        use_lora: bool = True,
    ) -> list[tuple[str, str, float]]:
        """Return top-`k` `(family_name, sub_mode, joint_prob)` proposals in `< 0.5 ms`."""
        x = feats.reshape(1, -1)
        cache = self.forward_batch(x, use_lora=use_lora)
        pf = cache["probs_fam"][0]
        h2 = cache["h2"]
        scored: list[tuple[str, str, float]] = []
        top_fams = np.argsort(pf)[::-1][: max(k, 6)]
        for fid in top_fams:
            h_c = h2 + self.emb_fam[int(fid)].reshape(1, -1)
            pm = _softmax(self.head_mode.forward(h_c, use_lora=use_lora))[0]
            best_m = int(np.argmax(pm))
            scored.append((PROGRAM_FAMILIES[int(fid)], SUB_MODES[best_m], float(pf[int(fid)] * pm[best_m])))
        scored.sort(key=lambda t: t[2], reverse=True)
        return scored[:k]

    def sft_step(
        self,
        x_batch: np.ndarray,
        fam_targets: np.ndarray,
        mode_targets: np.ndarray,
        lr: float = 0.02,
    ) -> float:
        """Stage 1 SFT cross-entropy step updating base weights `W_base` (before freezing!)."""
        n = x_batch.shape[0]
        c = self.forward_batch(x_batch, fam_ids=fam_targets, use_lora=False)
        pf = c["probs_fam"]
        pm = c["probs_mode"]
        loss = -float(
            np.mean(
                np.log(np.maximum(pf[np.arange(n), fam_targets], 1e-12))
                + np.log(np.maximum(pm[np.arange(n), mode_targets], 1e-12))
            )
        )
        # Gradients of cross-entropy w.r.t. logits
        dl_fam = pf.copy()
        dl_fam[np.arange(n), fam_targets] -= 1.0
        dl_fam /= float(n)

        dl_mode = pm.copy()
        dl_mode[np.arange(n), mode_targets] -= 1.0
        dl_mode /= float(n)

        dh_cond, dW_m, db_m = self.head_mode.backward_base(c["h_cond"], dl_mode)
        dh2_f, dW_f, db_f = self.head_fam.backward_base(c["h2"], dl_fam)
        dh2 = dh2_f + dh_cond

        # Update family embeddings
        d_emb = np.zeros_like(self.emb_fam)
        np.add.at(d_emb, fam_targets, dh_cond)

        dz2 = dh2 * (1.0 - np.tanh(c["z2"]) ** 2)
        dh1_from_l2, dW_2, db_2 = self.l2.backward_base(c["h1"], dz2)
        dh1 = dh1_from_l2 + dh2  # residual skip!
        dz1 = dh1 * (1.0 - c["h1"] ** 2)
        _, dW_1, db_1 = self.l1.backward_base(c["x"], dz1)

        for layer, dW, db in (
            (self.head_mode, dW_m, db_m),
            (self.head_fam, dW_f, db_f),
            (self.l2, dW_2, db_2),
            (self.l1, dW_1, db_1),
        ):
            layer.W_base -= lr * (dW + 1e-4 * layer.W_base)
            layer.b_base -= lr * db
        self.emb_fam -= lr * d_emb
        return loss

    def grpo_lora_step(
        self,
        x_group: np.ndarray,
        fam_actions: np.ndarray,
        mode_actions: np.ndarray,
        advantages: np.ndarray,
        lr: float = 0.015,
        kl_beta: float = 0.02,
    ) -> dict[str, float]:
        """Stage 2 GRPO / RLVR policy-gradient update on LoRA `(A, B)` ONLY (W_base 100% FROZEN!).

        Objective per sampled trajectory `(f, m)` with group-relative advantage `A_g`:
            J = E[ A_g * (log pi_lora(f, m | x)) ] - kl_beta * KL(pi_lora || pi_sft_ref)
        """
        n = x_group.shape[0]
        ref = self.forward_batch(x_group, fam_ids=fam_actions, use_lora=False)
        cur = self.forward_batch(x_group, fam_ids=fam_actions, use_lora=True)

        pf = cur["probs_fam"]
        pm = cur["probs_mode"]
        pf_ref = np.maximum(ref["probs_fam"], 1e-9)
        pm_ref = np.maximum(ref["probs_mode"], 1e-9)

        # KL(pi_cur || pi_ref) for monitoring
        kl_fam = float(np.mean(np.sum(pf * (np.log(np.maximum(pf, 1e-9)) - np.log(pf_ref)), axis=-1)))
        kl_mode = float(np.mean(np.sum(pm * (np.log(np.maximum(pm, 1e-9)) - np.log(pm_ref)), axis=-1)))

        # Gradient of negative objective (-J) w.r.t. logits:
        # d(-A * log p_a)/d_logits = A * (p - one_hot(a))
        # d(kl_beta * KL)/d_logits = kl_beta * p * (log(p/p_ref) - E_p[log(p/p_ref)])
        adv = advantages.reshape(-1, 1)
        oh_f = np.zeros_like(pf)
        oh_f[np.arange(n), fam_actions] = 1.0
        lr_f = np.log(np.maximum(pf, 1e-9)) - np.log(pf_ref)
        dkl_f = pf * (lr_f - np.sum(pf * lr_f, axis=-1, keepdims=True))
        dl_fam = (adv * (pf - oh_f) + kl_beta * dkl_f) / float(n)

        oh_m = np.zeros_like(pm)
        oh_m[np.arange(n), mode_actions] = 1.0
        lr_m = np.log(np.maximum(pm, 1e-9)) - np.log(pm_ref)
        dkl_m = pm * (lr_m - np.sum(pm * lr_m, axis=-1, keepdims=True))
        dl_mode = (adv * (pm - oh_m) + kl_beta * dkl_m) / float(n)

        dh_cond, dA_m, dB_m = self.head_mode.backward_lora(cur["h_cond"], dl_mode)
        dh2_f, dA_f, dB_f = self.head_fam.backward_lora(cur["h2"], dl_fam)
        dh2 = dh2_f + dh_cond
        dz2 = dh2 * (1.0 - np.tanh(cur["z2"]) ** 2)
        dh1_2, dA_2, dB_2 = self.l2.backward_lora(cur["h1"], dz2)
        dh1 = dh1_2 + dh2
        dz1 = dh1 * (1.0 - cur["h1"] ** 2)
        _, dA_1, dB_1 = self.l1.backward_lora(cur["x"], dz1)

        # Clip gradients and update ONLY LoRA (A, B) matrices!
        for layer, dA, dB in (
            (self.head_mode, dA_m, dB_m),
            (self.head_fam, dA_f, dB_f),
            (self.l2, dA_2, dB_2),
            (self.l1, dA_1, dB_1),
        ):
            layer.A -= lr * np.clip(dA, -2.0, 2.0)
            layer.B -= lr * np.clip(dB, -2.0, 2.0)

        return {"kl_fam": kl_fam, "kl_mode": kl_mode}

    def save(self, path: Path = DEFAULT_WEIGHTS_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            feat_mean=self.feat_mean,
            feat_std=self.feat_std,
            emb_fam=self.emb_fam,
            l1_W=self.l1.W_base, l1_b=self.l1.b_base, l1_A=self.l1.A, l1_B=self.l1.B,
            l2_W=self.l2.W_base, l2_b=self.l2.b_base, l2_A=self.l2.A, l2_B=self.l2.B,
            hf_W=self.head_fam.W_base, hf_b=self.head_fam.b_base, hf_A=self.head_fam.A, hf_B=self.head_fam.B,
            hm_W=self.head_mode.W_base, hm_b=self.head_mode.b_base, hm_A=self.head_mode.A, hm_B=self.head_mode.B,
            meta=np.array([self.hidden_dim, self.rank], dtype=np.int64),
        )

    @classmethod
    def load(cls, path: Path = DEFAULT_WEIGHTS_PATH) -> "RLVRLoRAPolicy":
        d = np.load(path)
        hd, rk = int(d["meta"][0]), int(d["meta"][1])
        pol = cls(hidden_dim=hd, rank=rk)
        pol.feat_mean = d["feat_mean"].astype(np.float64)
        pol.feat_std = d["feat_std"].astype(np.float64)
        pol.emb_fam = d["emb_fam"].astype(np.float64)
        for prefix, layer in (("l1", pol.l1), ("l2", pol.l2), ("hf", pol.head_fam), ("hm", pol.head_mode)):
            layer.W_base = d[f"{prefix}_W"].astype(np.float64)
            layer.b_base = d[f"{prefix}_b"].astype(np.float64)
            layer.A = d[f"{prefix}_A"].astype(np.float64)
            layer.B = d[f"{prefix}_B"].astype(np.float64)
        return pol


_CACHED_POLICY: Optional[RLVRLoRAPolicy] = None


def get_frozen_rlvr_policy(weights_path: Path = DEFAULT_WEIGHTS_PATH) -> Optional[RLVRLoRAPolicy]:
    """Load the frozen RLVR-LoRA specialist policy (cached in memory; `< 0.5 ms` inference)."""
    global _CACHED_POLICY
    if _CACHED_POLICY is not None:
        return _CACHED_POLICY
    if weights_path.exists():
        _CACHED_POLICY = RLVRLoRAPolicy.load(weights_path)
        return _CACHED_POLICY
    return None
