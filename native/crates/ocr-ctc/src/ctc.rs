//! Numerically stable log-space CTC forward-backward loss, greedy decoder, and CER metrics.

const NEG_INF: f32 = f32::NEG_INFINITY;

#[inline]
fn log_add_exp(a: f32, b: f32) -> f32 {
    if a == NEG_INF {
        b
    } else if b == NEG_INF {
        a
    } else if a > b {
        a + (b - a).exp().ln_1p()
    } else {
        b + (a - b).exp().ln_1p()
    }
}

/// Minimum input frames required for CTC to emit `target` (accounts for adjacent repeats).
pub fn min_ctc_frames(target: &[usize]) -> usize {
    if target.is_empty() {
        return 0;
    }
    let mut repeats = 0usize;
    for w in target.windows(2) {
        if w[0] == w[1] {
            repeats += 1;
        }
    }
    target.len() + repeats
}

/// Compute log-softmax in place for a single frame `[n_classes]`.
/// Uses `f64` for the sum-exp reduction to eliminate catastrophic cancellation at large `V`.
pub fn log_softmax_row(logits: &[f32], log_probs: &mut [f32]) {
    debug_assert_eq!(logits.len(), log_probs.len());
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum_exp = 0.0f64;
    for &v in logits {
        sum_exp += ((v - max_v) as f64).exp();
    }
    let lse = max_v + (sum_exp.ln() as f32);
    for (o, &v) in log_probs.iter_mut().zip(logits.iter()) {
        *o = v - lse;
    }
}

/// Exact log-space CTC loss and gradient with respect to raw logits for ONE sequence.
///
/// - `logits`: row-major `[t_max, n_classes]`, only first `input_len` frames are active.
/// - `target`: sequence of class IDs (must NOT contain `blank_id`).
/// - `dlogits`: output buffer `[t_max, n_classes]`, overwritten with `d(loss)/d(logits)`
///   scaled by `grad_scale` (typically `1.0 / (batch_size * max(1, target.len()))` or `1.0 / batch_size`).
///
/// Returns `Some(nll)` on success, or `None` if `input_len < min_ctc_frames(target)` or `target` is empty.
pub fn ctc_loss_and_grad_single(
    logits: &[f32],
    input_len: usize,
    n_classes: usize,
    blank_id: usize,
    target: &[usize],
    grad_scale: f32,
    dlogits: &mut [f32],
    log_probs_scratch: &mut Vec<f32>,
) -> Option<f32> {
    let t_len = input_len;
    let l_len = target.len();
    if t_len == 0 || l_len == 0 || t_len < min_ctc_frames(target) {
        dlogits.fill(0.0);
        return None;
    }
    debug_assert!(logits.len() >= t_len * n_classes);
    debug_assert!(dlogits.len() >= t_len * n_classes);

    let needed_lp = t_len * n_classes;
    if log_probs_scratch.len() < needed_lp {
        log_probs_scratch.resize(needed_lp, 0.0);
    }
    let log_probs = &mut log_probs_scratch[..needed_lp];

    for t in 0..t_len {
        let off = t * n_classes;
        log_softmax_row(&logits[off..off + n_classes], &mut log_probs[off..off + n_classes]);
    }

    // Extended label sequence: [blank, y0, blank, y1, ..., y_{L-1}, blank] of length S = 2*L + 1.
    let s_len = 2 * l_len + 1;
    let mut ext = Vec::with_capacity(s_len);
    for &c in target {
        ext.push(blank_id);
        debug_assert_ne!(c, blank_id, "target must not contain blank_id");
        debug_assert!(c < n_classes, "target class out of range");
        ext.push(c);
    }
    ext.push(blank_id);

    // Precompute skip transitions: s >= 2 && ext[s] != blank && ext[s] != ext[s-2].
    let mut can_skip = vec![false; s_len];
    for s in 2..s_len {
        can_skip[s] = ext[s] != blank_id && ext[s] != ext[s - 2];
    }

    // Forward DP (alpha[t * s_len + s]) in log space.
    let mut alpha = vec![NEG_INF; t_len * s_len];
    alpha[0] = log_probs[ext[0]];
    if s_len > 1 {
        alpha[1] = log_probs[ext[1]];
    }
    for t in 1..t_len {
        let lp_row = &log_probs[t * n_classes..(t + 1) * n_classes];
        let (prev_slice, cur_slice) = alpha.split_at_mut(t * s_len);
        let prev = &prev_slice[(t - 1) * s_len..];
        let cur = &mut cur_slice[..s_len];
        for s in 0..s_len {
            let mut a = prev[s];
            if s > 0 {
                a = log_add_exp(a, prev[s - 1]);
            }
            if can_skip[s] {
                a = log_add_exp(a, prev[s - 2]);
            }
            if a != NEG_INF {
                cur[s] = a + lp_row[ext[s]];
            }
        }
    }

    let last_alpha = &alpha[(t_len - 1) * s_len..t_len * s_len];
    let log_z = if s_len > 1 {
        log_add_exp(last_alpha[s_len - 1], last_alpha[s_len - 2])
    } else {
        last_alpha[s_len - 1]
    };
    if !log_z.is_finite() {
        dlogits.fill(0.0);
        return None;
    }

    // Backward DP (beta[t * s_len + s]) in log space (excludes emission at time t).
    let mut beta = vec![NEG_INF; t_len * s_len];
    let last_beta_off = (t_len - 1) * s_len;
    beta[last_beta_off + s_len - 1] = 0.0;
    if s_len > 1 {
        beta[last_beta_off + s_len - 2] = 0.0;
    }
    for t in (0..t_len - 1).rev() {
        let lp_next = &log_probs[(t + 1) * n_classes..(t + 2) * n_classes];
        let next_off = (t + 1) * s_len;
        let cur_off = t * s_len;
        for s in 0..s_len {
            let mut b = beta[next_off + s] + lp_next[ext[s]];
            if s + 1 < s_len {
                b = log_add_exp(b, beta[next_off + s + 1] + lp_next[ext[s + 1]]);
            }
            if s + 2 < s_len && can_skip[s + 2] {
                b = log_add_exp(b, beta[next_off + s + 2] + lp_next[ext[s + 2]]);
            }
            beta[cur_off + s] = b;
        }
    }

    // Exact gradient: dL/d(logits[t, c]) = grad_scale * (softmax(logits[t])[c] - gamma(t, c)).
    for t in 0..t_len {
        let off = t * n_classes;
        let lp_row = &log_probs[off..off + n_classes];
        let d_row = &mut dlogits[off..off + n_classes];
        for c in 0..n_classes {
            d_row[c] = lp_row[c].exp() * grad_scale;
        }
        let ab_off = t * s_len;
        for s in 0..s_len {
            let a = alpha[ab_off + s];
            let b = beta[ab_off + s];
            if a != NEG_INF && b != NEG_INF {
                let gamma = (a + b - log_z).exp();
                d_row[ext[s]] -= gamma * grad_scale;
            }
        }
    }
    // Zero out padded frames beyond input_len.
    if dlogits.len() > t_len * n_classes {
        dlogits[t_len * n_classes..].fill(0.0);
    }

    Some(-log_z)
}

/// Greedy CTC collapse decoding: argmax per frame, collapse consecutive duplicates, strip blank.
pub fn ctc_greedy_decode(
    logits: &[f32],
    input_len: usize,
    n_classes: usize,
    blank_id: usize,
) -> Vec<usize> {
    let mut out = Vec::new();
    let mut prev = usize::MAX;
    for t in 0..input_len {
        let row = &logits[t * n_classes..(t + 1) * n_classes];
        let mut best_c = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (c, &v) in row.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_c = c;
            }
        }
        if best_c != prev {
            if best_c != blank_id {
                out.push(best_c);
            }
            prev = best_c;
        }
    }
    out
}

/// Levenshtein edit distance on Unicode scalar sequences.
pub fn edit_distance(a: &[char], b: &[char]) -> usize {
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for (i, &ac) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, &bc) in b.iter().enumerate() {
            let cost = usize::from(ac != bc);
            cur[j + 1] = (prev[j + 1] + 1)
                .min(cur[j] + 1)
                .min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

/// Aggregate CER and LineExact metrics.
#[derive(Debug, Clone, Default)]
pub struct CerStats {
    pub total_edits: usize,
    pub total_ref_chars: usize,
    pub exact_lines: usize,
    pub total_lines: usize,
}

impl CerStats {
    pub fn record(&mut self, pred: &str, reference: &str) {
        let p: Vec<char> = pred.chars().collect();
        let r: Vec<char> = reference.chars().collect();
        let ed = edit_distance(&p, &r);
        self.total_edits += ed;
        self.total_ref_chars += r.len();
        self.total_lines += 1;
        if ed == 0 {
            self.exact_lines += 1;
        }
    }

    pub fn cer_pct(&self) -> f64 {
        if self.total_ref_chars == 0 {
            0.0
        } else {
            100.0 * self.total_edits as f64 / self.total_ref_chars as f64
        }
    }

    pub fn line_exact_pct(&self) -> f64 {
        if self.total_lines == 0 {
            0.0
        } else {
            100.0 * self.exact_lines as f64 / self.total_lines as f64
        }
    }
}
