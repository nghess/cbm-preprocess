"""Export a per-session events CSV with an ephys-clock-aligned timestamp column.

Runs the same robust affine fit as dev_alignment.ipynb (align_session: pooled
reward_state/iti transitions, Theil-Sen slope + iterative outlier rejection)
and writes the result next to the session's trialsFixed.csv - same rows and
columns as build_session_dataframe produces, plus 'timestamp_ms' (ms since
Open Ephys recording start - directly comparable to reward_state.npy/
iti_state.npy/lfp.npy/etc. sample indices, since those are 1kHz-decimated).
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # batch run, no display - avoid needing a GUI backend
import matplotlib.pyplot as plt
import pandas as pd

sys.path.append(str(Path(__file__).parent))
from build_events import build_session_dataframe, discover_usable_sessions, find_session_files
from alignment import align_session, load_reward_iti_bool

DATA_ROOT = Path('e:/cbm-odor')
BONSAI_DIR = DATA_ROOT / 'bonsai'
PREPROCESSED_DIR = DATA_ROOT / 'preprocessed'
LOG_PATH = Path(__file__).parent / 'export_log.csv'
PLOT_DIR = Path(__file__).parent / 'alignment_qc_plots'

# Flag thresholds, calibrated against the two hand-validated sessions
# (9000/x5: resid_std=16.5ms resid_max=65ms n_inliers=224 n_outliers=0;
# 9000/o2: resid_std=27.1ms resid_max=106.1ms n_inliers=107 n_outliers=4) -
# a flagged session isn't necessarily wrong, just worth a human look before
# trusting its timestamp_ms.
MIN_INLIERS = 20
MAX_RESIDUAL_STD_MS = 100
MAX_RESIDUAL_MAX_MS = 500
MAX_OUTLIER_FRAC = 0.2
SLOPE_TOLERANCE = 0.005  # |slope - 1| beyond this implies an implausible clock drift


def plot_gap_aligned(aligned_df, ephys_reward, name, out_dir):
    """Same plot as debug_camera_sync.ipynb's "gap-aligned events vs. voltage"
    (full session) cell - ephys reward_state trace with Bonsai's own
    reward_state scattered on top at its gap-aligned timestamp_ms."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(15, 6))
    ax.plot(ephys_reward[:int(aligned_df['timestamp_ms'].iloc[-1])].astype(int), label='ephys reward_state')
    ax.scatter(aligned_df['timestamp_ms'], aligned_df['reward_state'].astype(int), color='orange',
               label='bonsai reward_state (gap-aligned)', zorder=5, s=1)
    ax.axvline(aligned_df['timestamp_ms'].iloc[0], color='r', linestyle='--', label='bonsai start')
    ax.set_xlabel('Sample (ms since Open Ephys start)')
    ax.set_ylabel('Reward State')
    ax.set_title(f"{name} - gap-aligned reward_state (full session)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    out_path = out_dir / f"{name.replace('/', '-')}_reward_aligned.png"
    # Batch-writing 113 files back-to-back occasionally hits a transient
    # WinError 22 (antivirus/OneDrive briefly holding the file) - retry
    # rather than fail the whole session over a write race.
    for attempt in range(3):
        try:
            fig.savefig(out_path, dpi=110)
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(1)
    plt.close(fig)
    return out_path


def export_session(animal, session, plot_dir=None):
    bonsai_dir = BONSAI_DIR / animal / session
    pre_dir = PREPROCESSED_DIR / animal / session

    df = build_session_dataframe(bonsai_dir, pre_dir / 'sync_messages.txt')
    ephys_reward, ephys_iti = load_reward_iti_bool(pre_dir)
    aligned_df, qc = align_session(df, ephys_reward, ephys_iti)

    trialsfixed_path, _ = find_session_files(bonsai_dir)
    out_path = trialsfixed_path.with_name(trialsfixed_path.stem.replace('trialsFixed', 'alignedEvents') + '.csv')
    aligned_df.to_csv(out_path, index=False)

    if plot_dir is not None:
        plot_gap_aligned(aligned_df, ephys_reward, f'{animal}/{session}', plot_dir)

    return out_path, qc


def flag_reasons(qc):
    """Human-readable reasons a session's fit looks untrustworthy, or [] if clean."""
    reasons = []
    if qc['n_inliers'] < MIN_INLIERS:
        reasons.append(f"only {qc['n_inliers']} inlier transitions (< {MIN_INLIERS})")
    if qc['residual_std_ms'] > MAX_RESIDUAL_STD_MS:
        reasons.append(f"residual_std {qc['residual_std_ms']:.1f}ms (> {MAX_RESIDUAL_STD_MS}ms)")
    if qc['residual_max_ms'] > MAX_RESIDUAL_MAX_MS:
        reasons.append(f"residual_max {qc['residual_max_ms']:.1f}ms (> {MAX_RESIDUAL_MAX_MS}ms)")
    if qc['n_matched_total'] > 0 and qc['n_outliers'] / qc['n_matched_total'] > MAX_OUTLIER_FRAC:
        reasons.append(f"{qc['n_outliers']}/{qc['n_matched_total']} matched pairs rejected as outliers")
    if abs(qc['slope'] - 1) > SLOPE_TOLERANCE:
        reasons.append(f"slope {qc['slope']:.6f} outside [1-{SLOPE_TOLERANCE}, 1+{SLOPE_TOLERANCE}]")
    return reasons


def main(sessions=None):
    sessions = sessions if sessions is not None else discover_usable_sessions(BONSAI_DIR, PREPROCESSED_DIR)
    rows = []

    for animal, session in sessions:
        name = f"{animal}/{session}"
        row = {'session': name, 'status': None, 'out_path': None, 'reasons': ''}
        try:
            out_path, qc = export_session(animal, session, plot_dir=PLOT_DIR)
            reasons = flag_reasons(qc)
            row.update(
                status='FLAGGED' if reasons else 'OK',
                out_path=str(out_path),
                reasons='; '.join(reasons),
                slope=qc['slope'], intercept=qc['intercept'],
                n_matched_total=qc['n_matched_total'], n_inliers=qc['n_inliers'], n_outliers=qc['n_outliers'],
                residual_std_ms=qc['residual_std_ms'], residual_max_ms=qc['residual_max_ms'],
            )
            tag = 'OK  ' if row['status'] == 'OK' else 'FLAG'
            print(f"{tag} {name}: n_inliers={qc['n_inliers']} resid_std={qc['residual_std_ms']:.1f}ms "
                  f"resid_max={qc['residual_max_ms']:.1f}ms" + (f" -- {row['reasons']}" if reasons else ""))
        except Exception as e:
            row.update(status='FAILED', reasons=str(e))
            print(f"FAIL {name}: {e}")
        rows.append(row)

    log_df = pd.DataFrame(rows)
    log_df.to_csv(LOG_PATH, index=False)

    n_ok = (log_df['status'] == 'OK').sum()
    n_flagged = (log_df['status'] == 'FLAGGED').sum()
    n_failed = (log_df['status'] == 'FAILED').sum()
    print(f"\n{n_ok} OK, {n_flagged} flagged, {n_failed} failed (of {len(log_df)}). Log written to {LOG_PATH}")
    return log_df


if __name__ == '__main__':
    main()
