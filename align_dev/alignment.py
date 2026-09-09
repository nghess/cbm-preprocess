"""Robust, TTL-free alignment of Bonsai event data to Open Ephys time.

Fits an affine map (offset + drift) between Bonsai wall-clock time and Open
Ephys time, calibrated from many matched reward_state/iti transitions spread
across the session (excluding trial 0, since every session starts with reward
already available), with iterative outlier rejection. The camera TTL signal
is not used anywhere in this module - debug_camera_sync.ipynb showed the
video-frame timestamps are unreliable right at the start of a session (a
multi-second frame-drop burst), which is exactly the region a TTL-anchored
cleanup would lean on most.

reward_state.npy / iti_state.npy (ephys side) are now saved as raw decimated
voltage (float64), not boolean - a per-session adaptive threshold (e.g.
(floor+ceiling)/2) turned out to be skewed by decimation ringing overshoot on
some sessions. load_reward_iti_bool() thresholds them at a fixed voltage
level instead, which sits safely in the gap between the low/high clusters
observed across sessions (~3k-8k low, ~48k-64k high).

The channel is inverted relative to what you'd naively guess: Bonsai's own
reward_state/iti columns are True only ~7% of a session (brief pulses), but
naively thresholding the raw voltage as "high = True" gave ~90% True - the
opposite duty cycle. Low raw voltage is what corresponds to Bonsai's True,
confirmed both by the duty-cycle match (inverted iti True-fraction 6.9% vs
Bonsai's 6.7%) and by how much tighter the reward_state/bonsai alignment
gets once transitions are paired on that basis (per-trial gap std in the
middle of a session: 65ms, vs. 1296ms uninverted).

All arrays are decimated to 1kHz, so sample index == milliseconds since Open
Ephys recording start.
"""
import numpy as np
from scipy.stats import theilslopes

FRAME_MS = 1000 / 30  # assumed video frame duration (~33.3ms), the target precision
VOLTAGE_THRESHOLD = 31000  # cutoff for raw reward_state/iti_state voltage -> bool
DEBOUNCE_MS = 50  # min run duration for reward_state/iti_state; shorter runs are noise


def debounce_bool(bool_array, min_duration):
    """Strip runs shorter than min_duration samples by absorbing them into the
    preceding run (of either polarity).

    Used on reward_state/iti_state after thresholding: the raw channel has a
    ~0.5s burst of rapid noise oscillation right after the recording-start
    transient (see load_reward_iti_bool), which a plain fixed threshold turns
    into dozens of spurious sub-10ms transitions. A run-length debounce
    collapses that whole burst back into whatever state preceded it, since
    every noise blip in it is far shorter than a real reward/iti period
    (seconds) - it leaves genuine transitions untouched.
    """
    x = np.asarray(bool_array).astype(bool)
    if len(x) == 0:
        return x.copy()
    change = np.flatnonzero(np.diff(x.astype(np.int8))) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [len(x)]))
    values = x[starts]

    out_starts, out_ends, out_values = [starts[0]], [ends[0]], [bool(values[0])]
    for s, e, v in zip(starts[1:], ends[1:], values[1:]):
        v = bool(v)
        if (e - s) < min_duration or v == out_values[-1]:
            out_ends[-1] = e  # absorb into / merge with the previous run
        else:
            out_starts.append(s)
            out_ends.append(e)
            out_values.append(v)

    out = np.empty(len(x), dtype=bool)
    for s, e, v in zip(out_starts, out_ends, out_values):
        out[s:e] = v
    return out


def load_reward_iti_bool(pre_dir):
    """Load reward_state/iti_state as bool from a preprocessed session dir.

    Thresholds the raw voltage at VOLTAGE_THRESHOLD - inverted, since low
    voltage is what corresponds to Bonsai's True (see module docstring) - then
    debounces to strip short noise runs (notably a rapid-oscillation burst
    right after the recording-start transient, before the raw signal
    settles).

    Does not use ttl_times.npy/ttl_signal.npy for anything: an earlier version
    used the first TTL edge to blank out the start-of-recording transient, but
    that region is unreliable on the Bonsai/video side too (see module
    docstring), so it's on the caller to trim unreliable edges (e.g. the
    first/last ~10% of the session) rather than trust a single anchor point.
    """
    reward_raw = np.load(pre_dir / 'reward_state.npy')
    iti_raw = np.load(pre_dir / 'iti_state.npy')

    reward_bool = reward_raw < VOLTAGE_THRESHOLD
    iti_bool = iti_raw < VOLTAGE_THRESHOLD

    reward_bool = debounce_bool(reward_bool, DEBOUNCE_MS)
    iti_bool = debounce_bool(iti_bool, DEBOUNCE_MS)

    return reward_bool, iti_bool


def find_transitions(bool_array, kind='onset'):
    """Sample indices (ms, for a 1kHz array) of transitions.

    kind='onset' -> False->True edges, kind='offset' -> True->False edges.
    Returned index is the first sample of the new state.
    """
    diffs = np.diff(np.asarray(bool_array).astype(np.int8))
    target = 1 if kind == 'onset' else -1
    return np.where(diffs == target)[0] + 1


def bonsai_transitions(df, column, trial_col='trial_number'):
    """Onset/offset transition times (in bonsai_ts ms) for one boolean column,
    excluding trial 0 (session always starts with reward already available, so
    trial 0's boundary is not a real click/poke-triggered transition)."""
    mask = df[trial_col] > df[trial_col].min()
    sub = df.loc[mask].reset_index(drop=True)
    onsets = find_transitions(sub[column].to_numpy(), 'onset')
    offsets = find_transitions(sub[column].to_numpy(), 'offset')
    ts = sub['bonsai_ts'].to_numpy()
    return ts[onsets], ts[offsets]


def _match_nearest(a_times, b_times, tolerance_ms):
    """For each time in a_times, find the nearest time in b_times within
    tolerance_ms. Returns matched (a, b) pairs (unmatched a's are dropped)."""
    a_times = np.asarray(a_times, dtype=float)
    b_times = np.sort(np.asarray(b_times, dtype=float))
    if len(a_times) == 0 or len(b_times) == 0:
        return np.empty((0, 2))

    if len(b_times) == 1:
        nearest = np.full_like(a_times, b_times[0])
    else:
        idx = np.searchsorted(b_times, a_times)
        idx = np.clip(idx, 1, len(b_times) - 1)
        left = b_times[idx - 1]
        right = b_times[idx]
        use_right = np.abs(right - a_times) < np.abs(left - a_times)
        nearest = np.where(use_right, right, left)

    within = np.abs(nearest - a_times) <= tolerance_ms
    return np.column_stack([a_times[within], nearest[within]])


def _robust_mode_offset(diffs, window_ms=2000):
    """Median of the densest window_ms-wide window of values in diffs.

    Plain np.median(diffs) breaks when a session has extra/missing
    transitions on one side (e.g. an ephys noise blip that survived
    debounce): every point past the extra transition gets nearest-matched to
    the wrong neighbor, and if that "wrong" population is close to half of
    all points, it can outnumber the true-offset cluster at the middle rank
    and drag the median away from it entirely (seen on 9009/t2: true offset
    ~-19000ms to -19300ms in 21/85 points, scattered wrong-matches elsewhere,
    plain median landed on -2736ms - nowhere near the real cluster). A
    sliding-window mode instead picks out the single densest cluster of
    diffs, which is robust as long as it's the largest cluster, even when
    it's a minority of all points.

    O(n) two-pointer scan over the sorted array, not the O(n^2) "filter from
    every point" this started as - that was fine for the ~150-point
    reward/iti case it was written for, but _index_shift_offset (below)
    calls this ~30 times per match_transitions() call, including on the
    ~80k-point camera-frame-vs-TTL case, where O(n^2) never finishes.
    """
    diffs = np.sort(np.asarray(diffs, dtype=float))
    n = len(diffs)
    left, best_count, best_l, best_r = 0, 1, 0, 1
    for right in range(n):
        while diffs[right] - diffs[left] >= window_ms:
            left += 1
        if right - left + 1 > best_count:
            best_count, best_l, best_r = right - left + 1, left, right + 1
    return np.median(diffs[best_l:best_r])


def _index_shift_offset(bonsai_times, ephys_times, max_shift=15):
    """Find a coarse offset via sequence position instead of absolute time.

    For each integer shift k, pairs bonsai_times[i] with ephys_times[i+k]
    (k>=0 skips k leading ephys events; k<0 skips leading bonsai events) and
    scores how tightly those diffs cluster. Picks the k with the most points
    near its own mode.

    This is what datetime-based nearest-neighbor matching can't do: it
    doesn't care how large the true offset is, only that the two sequences
    have the same relative order/spacing (which extra/missing events aside,
    they do - reward_state/iti transitions are logged in the same order
    physically happen on both sides). Needed when the true offset exceeds
    typical event spacing, so the nearest-in-time candidate for a given
    bonsai event is often a different, unrelated ephys event rather than its
    real match (seen on 9000/x3: true offset -32467ms is bigger than most of
    its ~5-90s inter-trial gaps, so absolute-time matching kept locking onto
    the wrong neighbor even at 60s of tolerance - the *sequence* of
    intervals between events matches essentially exactly once shifted by a
    single index, e.g. bonsai [66506, 12737, 8798, ...] vs. ephys [66500,
    12736, 8797, ...] one index over).
    """
    bonsai_times = np.asarray(bonsai_times, dtype=float)
    ephys_times = np.asarray(ephys_times, dtype=float)
    best = None  # (score, k, mode_offset)
    for k in range(-max_shift, max_shift + 1):
        if k >= 0:
            n = min(len(bonsai_times), len(ephys_times) - k)
            if n < 5:
                continue
            diffs = ephys_times[k:k + n] - bonsai_times[:n]
        else:
            n = min(len(bonsai_times) + k, len(ephys_times))
            if n < 5:
                continue
            diffs = ephys_times[:n] - bonsai_times[-k:-k + n]
        mode = _robust_mode_offset(diffs, window_ms=1000)
        score = int(np.sum(np.abs(diffs - mode) < 500))
        if best is None or score > best[0]:
            best = (score, k, mode)
    return None if best is None else (best[1], best[2])


def match_transitions(bonsai_times, ephys_times, coarse_tolerance_ms=30000, fine_tolerance_ms=2 * FRAME_MS,
                       max_index_shift=15):
    """Two-pass matching: find a coarse offset, then re-match tightly around it.

    Tries two coarse strategies and keeps whichever yields more fine-tolerance
    matches:
      - nearest-neighbor-in-time, mode of the diffs (_robust_mode_offset) -
        good for dense, near-periodic sequences (e.g. camera frames vs. TTL
        pulses) where the true offset is always small relative to event
        spacing.
      - sequence position (_index_shift_offset) - needed when the true
        offset can be *larger* than typical event spacing (seen on some
        reward_state/iti sessions, e.g. -32467ms on 9000/x3), where
        nearest-in-time matching keeps grabbing the wrong, closer-but-
        unrelated event instead of the real one.

    coarse_tolerance_ms defaults to 30s, not 5s: some sessions have a genuine
    Bonsai-ephys offset of several seconds (e.g. 9000/o3's is -8051.8ms), and
    with a 5s window the coarse pass couldn't find ANY correct candidates for
    those sessions - just the rare accidental match within 5s - producing a
    near-empty, garbage fit instead of a clean one (once matched right,
    9000/o3's residual std is 0.6ms). 30s is still well under typical
    reward/iti event spacing (tens of seconds to minutes).
    """
    bonsai_times = np.asarray(bonsai_times, dtype=float)
    candidate_offsets = []

    coarse = _match_nearest(bonsai_times, ephys_times, coarse_tolerance_ms)
    if len(coarse):
        candidate_offsets.append(_robust_mode_offset(coarse[:, 1] - coarse[:, 0]))

    shift_result = _index_shift_offset(bonsai_times, ephys_times, max_index_shift)
    if shift_result is not None:
        candidate_offsets.append(shift_result[1])

    best_fine = np.empty((0, 2))
    best_offset = None
    for coarse_offset in candidate_offsets:
        shifted = bonsai_times + coarse_offset
        fine = _match_nearest(shifted, ephys_times, fine_tolerance_ms)
        if len(fine) > len(best_fine):
            best_fine, best_offset = fine, coarse_offset

    if best_offset is None:
        return np.empty((0, 2))
    best_fine[:, 0] = best_fine[:, 0] - best_offset  # undo shift, keep pairs in raw bonsai time
    return best_fine


def fit_affine_robust(pairs, n_iter=3, outlier_mult=2.0):
    """Robust affine fit t_ephys ~= a * t_bonsai + b via Theil-Sen (median of
    pairwise slopes - robust to outliers without a hand-tuned RANSAC
    threshold), with iterative residual-based outlier rejection.

    Returns (a, b, inlier_pairs, n_outliers_dropped).
    """
    pairs = np.asarray(pairs, dtype=float)
    n_dropped_total = 0
    a, b = 1.0, 0.0
    for _ in range(n_iter):
        if len(pairs) < 2:
            break
        a, b, _, _ = theilslopes(pairs[:, 1], pairs[:, 0])
        residuals = pairs[:, 1] - (a * pairs[:, 0] + b)
        threshold = max(outlier_mult * FRAME_MS, outlier_mult * np.median(np.abs(residuals)))
        inliers = np.abs(residuals) <= threshold
        n_dropped_total += int((~inliers).sum())
        pairs = pairs[inliers]
    return a, b, pairs, n_dropped_total


def align_session(df, ephys_reward_bool, ephys_iti_bool, trial_col='trial_number'):
    """Fit the Bonsai-to-ephys clock mapping for one session and apply it.

    Pools matched reward_state and iti transitions (onsets + offsets) into a
    single robust affine fit, then assigns df['timestamp_ms'] for every row -
    including trial 0, which was only excluded from the *calibration* step.

    Returns (df_with_timestamp_ms, qc_dict).
    """
    all_pairs = []
    per_signal = {}

    for name, bonsai_col, ephys_bool in (
        ('reward_state', 'reward_state', ephys_reward_bool),
        ('iti', 'iti', ephys_iti_bool),
    ):
        b_on, b_off = bonsai_transitions(df, bonsai_col, trial_col)
        e_on = find_transitions(ephys_bool, 'onset')
        e_off = find_transitions(ephys_bool, 'offset')

        pairs_on = match_transitions(b_on, e_on)
        pairs_off = match_transitions(b_off, e_off)
        pairs = np.vstack([p for p in (pairs_on, pairs_off) if len(p)]) if (len(pairs_on) or len(pairs_off)) else np.empty((0, 2))

        per_signal[name] = {
            'n_bonsai_onsets': len(b_on), 'n_bonsai_offsets': len(b_off),
            'n_ephys_onsets': len(e_on), 'n_ephys_offsets': len(e_off),
            'n_matched': len(pairs),
        }
        if len(pairs):
            all_pairs.append(pairs)

    if not all_pairs:
        raise RuntimeError("No matched reward_state/iti transitions found for this session")

    pooled = np.vstack(all_pairs)
    a, b, inliers, n_outliers = fit_affine_robust(pooled)

    residuals = inliers[:, 1] - (a * inliers[:, 0] + b) if len(inliers) else np.array([])

    df = df.copy()
    df['timestamp_ms'] = a * df['bonsai_ts'].to_numpy() + b

    qc = {
        'slope': a,
        'intercept': b,
        'n_matched_total': len(pooled),
        'n_inliers': len(inliers),
        'n_outliers': n_outliers,
        'residual_max_ms': float(np.max(np.abs(residuals))) if len(residuals) else np.nan,
        'residual_std_ms': float(np.std(residuals)) if len(residuals) else np.nan,
        'per_signal': per_signal,
    }
    return df, qc
