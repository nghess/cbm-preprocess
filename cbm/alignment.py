"""Aligning Bonsai event time to Open Ephys time."""

from datetime import datetime
import re

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import theilslopes


# ============================================================================
# TIMESTAMP ALIGNMENT
# ============================================================================

def open_ephys_start_time(timestamps_df):
    """
    Get Open Ephys start time from sync_messages.txt file.

    Parameters:
    -----------
    timestamps_df : str or Path
        Path to sync_messages.txt file containing datetime string

    Returns:
    --------
    int
        Start timestamp in milliseconds
    """
    # Open text file and read first line
    with open(timestamps_df, 'r') as f:
        first_line = f.readline().strip()
    # Extract timestamp using regex (string of digits >= 12 characters)
    match = re.search(r'(\d{12,})', first_line)
    if match:
        timestamp_str = match.group(1)
        return int(timestamp_str)
    else:
        raise ValueError("No valid timestamp found in sync_messages.txt")

def timestamp_to_ms(timestamp_str):
    """
    Convert timestamp string to milliseconds since Unix epoch (Jan 1, 1970 UTC).

    Parameters:
    -----------
    timestamp_str : str
        Timestamp in format 'YYYY-MM-DD HH:MM:SS.fffffffff'

    Returns:
    --------
    int
        Milliseconds since midnight Jan 1, 1970 UTC
    """
    # Truncate to microseconds (6 decimal places) if longer
    if '.' in timestamp_str:
        date_part, frac_part = timestamp_str.split('.')
        frac_part = frac_part[:6]  # Keep only first 6 digits
        timestamp_str = f"{date_part}.{frac_part}"

    dt = datetime.fromisoformat(timestamp_str)
    return int(dt.timestamp() * 1000)

def align_timestamps(event_data, open_ephys_start_ms):
    """
    Align event timestamps to Open Ephys start time.

    Parameters:
    -----------
    event_data : DataFrame
        DataFrame containing 'timestamp' column with datetime strings
    open_ephys_start_ms : int
        Open Ephys start time in milliseconds since Unix epoch

    Returns:
    --------
    DataFrame
        Event data with aligned 'timestamp_ms' column in milliseconds since Open Ephys recording start
    """
    # Convert event timestamps to milliseconds since Unix epoch
    event_data['timestamp_ms'] = event_data['timestamp'].apply(timestamp_to_ms)

    # Align to Open Ephys start time
    event_data['timestamp_ms'] = event_data['timestamp_ms'] - open_ephys_start_ms

    return event_data

# ============================================================================
# ROBUST BONSAI <-> OPEN EPHYS ALIGNMENT
# ============================================================================
# TTL-free alignment of Bonsai event data to Open Ephys time. Fits an affine
# map (offset + drift) between Bonsai wall-clock time and Open Ephys time,
# calibrated from many matched reward_state/iti transitions spread across
# the session (excluding trial 0, since every session starts with reward
# already available), with iterative outlier rejection. Moved here from
# align_dev/alignment.py + align_dev/qc_plots.py (dev sandbox, still has the
# debug notebooks this was derived from) once the method was ready for the
# production pipeline (6_sync_timestamps_odor.ipynb).
#
# The camera TTL signal is not used anywhere here - debug_camera_sync.ipynb
# (in align_dev/) showed the video-frame timestamps are unreliable right at
# the start of a session (a multi-second frame-drop burst), which is exactly
# the region a TTL-anchored cleanup would lean on most.
#
# reward_state.npy/iti_state.npy (ephys side) must be raw decimated voltage
# (int16), not boolean - a per-session adaptive threshold (e.g.
# (floor+ceiling)/2) turned out to be skewed by decimation ringing overshoot
# on some sessions. load_reward_iti_bool() thresholds them at a fixed
# voltage level instead, which sits safely in the gap between the low/high
# clusters observed across sessions (~3k-8k low, ~48k-64k high).
#
# The channel is inverted relative to what you'd naively guess: Bonsai's own
# reward_state/iti columns are True only ~7% of a session (brief pulses),
# but naively thresholding the raw voltage as "high = True" gave ~90% True -
# the opposite duty cycle. Low raw voltage is what corresponds to Bonsai's
# True, confirmed both by the duty-cycle match (inverted iti True-fraction
# 6.9% vs Bonsai's 6.7%) and by how much tighter the reward_state/bonsai
# alignment gets once transitions are paired on that basis (per-trial gap
# std in the middle of a session: 65ms, vs. 1296ms uninverted).
#
# All arrays are decimated to 1kHz, so sample index == milliseconds since
# Open Ephys recording start.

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


def _threshold_reward_iti(raw):
    """Threshold one raw reward_state/iti_state channel to bool.

    Two hardware regimes have been observed in cbm-odor, apparently from an
    ADC gain/reference recalibration around 9004/x12 (first seen 2026-09-09):
      - "old" regime (9000 through 9004/x10): baseline shifted positive, never
        negative (~3k-8k low / ~48k-64k high) - True is the LOW, rare cluster,
        thresholded at the fixed VOLTAGE_THRESHOLD.
      - "new" regime (9004/x12 onward): baseline straddles zero (~-37k to
        -34k idle / ~+29k to +36k active), with a clean gap around 0 - True is
        now the HIGH, rare cluster instead (polarity flipped relative to the
        old regime).
    raw.min() < 0 only ever happens in the new regime (confirmed across every
    session checked in both eras), so it's used as the regime switch rather
    than a per-session adaptive threshold (e.g. Otsu/k-means): some sessions'
    raw traces have more than two voltage clusters (extra humps, likely from
    odor-cue pulses or decimation ringing), which fooled an Otsu-based split
    into picking a boundary between the wrong pair of clusters (seen on
    9002/o2: gave 27.6% iti "True" instead of the correct ~7%, and a garbage
    alignment fit with 48-second residuals) - a known-good fixed cutoff per
    regime avoids that failure mode.
    """
    if raw.min() < 0:
        return raw > 0
    return raw < VOLTAGE_THRESHOLD


def load_reward_iti_bool(pre_dir):
    """Load reward_state/iti_state as bool from a preprocessed session dir.

    Thresholds the raw voltage (see _threshold_reward_iti for the two
    regimes/polarities this handles) then debounces to strip short noise runs
    (notably a rapid-oscillation burst right after the recording-start
    transient, before the raw signal settles).

    Does not use ttl_times.npy/ttl_signal.npy for anything: an earlier version
    used the first TTL edge to blank out the start-of-recording transient, but
    that region is unreliable on the Bonsai/video side too (see module
    docstring), so it's on the caller to trim unreliable edges (e.g. the
    first/last ~10% of the session) rather than trust a single anchor point.
    """
    reward_raw = np.load(pre_dir / 'reward_state.npy')
    iti_raw = np.load(pre_dir / 'iti_state.npy')

    reward_bool = _threshold_reward_iti(reward_raw)
    iti_bool = _threshold_reward_iti(iti_raw)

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


def plot_alignment_overlay(session_name, df, ephys_reward_bool, ephys_iti_bool, qc, out_dir, zoom_ms=10000):
    """Diagnostic plot for the reward_state/iti-based alignment: full-session
    overlay plus zoomed first/last 10s - the regions the old ttl_times-based
    crop was unreliable in."""
    out_dir.mkdir(parents=True, exist_ok=True)
    session_end_ms = len(ephys_reward_bool)
    t = np.arange(len(ephys_reward_bool))

    fig, axes = plt.subplots(3, 1, figsize=(15, 10))

    ax = axes[0]
    ax.plot(t, ephys_reward_bool.astype(int), label='ephys reward_state', alpha=0.6)
    ax.plot(t, ephys_iti_bool.astype(int) * 0.9, label='ephys iti', alpha=0.6)
    ax.scatter(df['timestamp_ms'], df['reward_state'].astype(int), s=1, color='orange',
               label='bonsai reward_state (aligned)', zorder=5)
    ax.scatter(df['timestamp_ms'], df['iti'].astype(int) * 0.9, s=1, color='red',
               label='bonsai iti (aligned)', zorder=5)
    ax.set_title(
        f"{session_name} — full session "
        f"(slope={qc['slope']:.6f}, n_inliers={qc['n_inliers']}, n_outliers={qc['n_outliers']}, "
        f"max resid={qc['residual_max_ms']:.1f}ms)"
    )
    ax.legend(loc='upper right', fontsize=8)
    ax.set_xlabel('ms since Open Ephys start')

    ax = axes[1]
    ax.plot(t[:zoom_ms], ephys_reward_bool[:zoom_ms].astype(int), label='ephys reward_state')
    ax.plot(t[:zoom_ms], ephys_iti_bool[:zoom_ms].astype(int) * 0.9, label='ephys iti')
    mask = df['timestamp_ms'] < zoom_ms
    ax.scatter(df.loc[mask, 'timestamp_ms'], df.loc[mask, 'reward_state'].astype(int),
               s=10, color='orange', zorder=5, label='bonsai reward_state (aligned)')
    ax.scatter(df.loc[mask, 'timestamp_ms'], df.loc[mask, 'iti'].astype(int) * 0.9,
               s=10, color='red', zorder=5, label='bonsai iti (aligned)')
    ax.set_title(f'Start of session (first {zoom_ms/1000:.0f}s) — precision check')
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.plot(t[-zoom_ms:], ephys_reward_bool[-zoom_ms:].astype(int), label='ephys reward_state')
    ax.plot(t[-zoom_ms:], ephys_iti_bool[-zoom_ms:].astype(int) * 0.9, label='ephys iti')
    mask = df['timestamp_ms'] > session_end_ms - zoom_ms
    ax.scatter(df.loc[mask, 'timestamp_ms'], df.loc[mask, 'reward_state'].astype(int),
               s=10, color='orange', zorder=5, label='bonsai reward_state (aligned)')
    ax.scatter(df.loc[mask, 'timestamp_ms'], df.loc[mask, 'iti'].astype(int) * 0.9,
               s=10, color='red', zorder=5, label='bonsai iti (aligned)')
    ax.set_title(f'End of session (last {zoom_ms/1000:.0f}s) — precision check')
    ax.legend(fontsize=8)

    fig.tight_layout()
    out_path = out_dir / f"{session_name.replace('/', '-')}_alignment_qc.png"
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path
