"""
Open Ephys continuous.dat preprocessing, one recording per invocation.

Non-interactive counterpart to 1_process_ephys_mr.ipynb (cell 8, the full
pass -- bandpass filter, common-average reference, hc/ob MUA split, LFP,
sniff, TTL, ITI state, reward state, sync_messages.txt copy), for running on
a Talapas node via bash-scripts/process_ephys_multiregion.sh, which calls
this once per continuous.dat as a SLURM array task.

Usage:
    python preprocess_multi_region.py /path/to/continuous.dat --data-dir /scratch/smearlab/cbm-vision

Results are written to <data-dir>/preprocessed/<mouse>/<session>/.
"""
import argparse
import sys
from pathlib import Path
import numpy as np
from scipy import signal
import shutil
from batch_utils import get_ids_from_path, open_ephys_start_time
import os

# =============================================================================
# CONFIGURATION -- edit this block only
# =============================================================================

GAIN = 0.1949999928474426
TRODE_CH = 32       # number of tetrode channels
SNIFF_CH = -1        # sniff ADC channel
TTL_CH = -2           # TTL ADC channel
REWARD_STATE_CH = -3  # reward state ADC channel
ITI_STATE_CH = -4     # ITI state ADC channel

# 1 = re-process recordings that already have a sync_messages.txt in their
# preprocessed dir (sync_messages.txt is the last thing cell 8 writes, so its
# presence means a prior run finished cleanly).
OVERWRITE = os.environ.get('PP_OVERWRITE', '0') == '1'

# =============================================================================

def find_sync_messages(continuous_dat_path: Path, max_levels: int = 6) -> Path:
    """
    Walk up from continuous.dat looking for a sibling sync_messages.txt.
    Open Ephys typically nests continuous.dat several levels below the
    recording directory that holds sync_messages.txt (.../recordingN/
    continuous/<processor>/continuous.dat vs .../recordingN/
    sync_messages.txt); this avoids hardcoding that exact depth.
    """
    d = continuous_dat_path.parent
    for _ in range(max_levels):
        candidate = d / 'sync_messages.txt'
        if candidate.exists():
            return candidate
        d = d.parent
    raise FileNotFoundError(f"no sync_messages.txt found above {continuous_dat_path}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data_path', type=Path, help='continuous.dat file to preprocess')
    parser.add_argument('--data-dir', required=True, type=Path,
                        help='experiment directory (e.g. /scratch/smearlab/cbm-vision); '
                             'results go to <data-dir>/preprocessed/. No default -- must be given.')
    return parser.parse_args()


def main():
    args = parse_args()
    data_path = args.data_path

    session_ids, mouse_ids = get_ids_from_path([data_path], part=-7)
    mouse_id, session_id = mouse_ids[0], session_ids[0]

    preprocessed_dir = args.data_dir / 'preprocessed' / mouse_id / session_id
    preprocessed_dir.mkdir(parents=True, exist_ok=True)

    if (preprocessed_dir / 'sync_messages.txt').exists() and not OVERWRITE:
        print(f"Already processed, skipping: {preprocessed_dir}")
        print("Set PP_OVERWRITE=1 to force a re-run.")
        return

    sync_path = find_sync_messages(data_path)

    print(f"Preprocessing {mouse_id}-{session_id}: {data_path}")

    # Loading the data using memory mapping
    data = np.memmap(data_path, dtype=np.int16, mode='r')
    data = data.reshape((-1, 40), order='C').T  # (40, n_samples)

    # ===== PROCESS EPHYS =====
    ephys = np.empty((TRODE_CH, data.shape[1]), dtype=np.int16)
    ephys[:] = data[:TRODE_CH, :] * GAIN

    sos = signal.butter(4, [300, 6000], 'bandpass', fs=30000, output='sos')
    ephys = signal.sosfiltfilt(sos, ephys)

    # Median common average referencing within each region. Ch 1-16 in CA1, Ch 17-32 in OB.
    ephys[:TRODE_CH // 2, :] -= np.median(ephys[:TRODE_CH // 2, :], axis=0, keepdims=True)
    ephys[TRODE_CH // 2:, :] -= np.median(ephys[TRODE_CH // 2:, :], axis=0, keepdims=True)

    hc_mua = ephys[:TRODE_CH // 2, :].astype(np.int16)
    hc_mua.tofile(preprocessed_dir / 'hc_mua.bin')
    del hc_mua

    ob_mua = ephys[TRODE_CH // 2:, :].astype(np.int16)
    ob_mua.tofile(preprocessed_dir / 'ob_mua.bin')
    del ob_mua

    # Process LFP
    lfps = signal.decimate(ephys, 30, axis=1)
    sos = signal.butter(4, 300, 'lowpass', fs=1000, output='sos')
    lfps = signal.sosfiltfilt(sos, lfps, axis=1)
    lfps = lfps.astype(np.int16)
    np.save(preprocessed_dir / 'lfp.npy', lfps)
    del lfps, ephys

    # ===== PROCESS SNIFF =====
    sniff = data[SNIFF_CH, :].astype(np.int16)
    np.save(preprocessed_dir / 'sniff.npy', sniff)
    del sniff

    # ===== PROCESS TTL =====
    ttl = data[TTL_CH, :].astype(np.int16)
    ttl = signal.decimate(ttl, 30)
    ttl_bool = ttl > 10_000  # Threshold for TTL high state
    del ttl

    # Get TTL times from falling edges (high to low transitions)
    ttl_diffs = np.diff(ttl_bool.astype(np.int8))
    ttl_times = np.where(ttl_diffs == -1)[0].astype(np.int64)

    np.save(preprocessed_dir / 'ttl_signal.npy', ttl_bool)
    np.save(preprocessed_dir / 'ttl_times.npy', ttl_times)
    del ttl_bool, ttl_diffs, ttl_times

    # ===== PROCESS ITI STATE =====
    iti = data[ITI_STATE_CH, :].astype(np.uint8)
    iti = signal.decimate(iti, 30)
    iti_bool = iti > 25_000  # Threshold for ITI high state
    np.save(preprocessed_dir / 'iti_state.npy', iti_bool)
    del iti, iti_bool

    # ===== PROCESS REWARD STATE =====
    reward_state = data[REWARD_STATE_CH, :].astype(np.uint8)
    reward_state = signal.decimate(reward_state, 30)
    reward_state_bool = reward_state > 25_000  # Threshold for reward state high
    np.save(preprocessed_dir / 'reward_state.npy', reward_state_bool)
    del reward_state, reward_state_bool

    oe_start_time = open_ephys_start_time(sync_path)
    print(f"Sync: {sync_path}")
    print(f"Open Ephys start time (ms): {oe_start_time}")
    shutil.copy(sync_path, preprocessed_dir / 'sync_messages.txt')

    del data  # clean up memmap

    print(f"Done: {preprocessed_dir}")


if __name__ == '__main__':
    main()
