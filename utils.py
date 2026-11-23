import os
import re
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from scipy.stats import theilslopes
from kilosort import run_kilosort
from kilosort.io import save_preprocessing, load_ops

# ============================================================================
# FILE I/O AND PATH UTILITIES
# ============================================================================

def natural_sort_key(path):
    """
    Create a key for sorting strings with numbers naturally.
    Converts "1", "2", "10" into proper numeric order instead of lexicographic order.
    """
    # Convert path to string if it's a Path object
    path_str = str(path)
    # Split string into chunks of numeric and non-numeric parts
    return [int(text) if text.isdigit() else text.lower()
            for text in re.split('([0-9]+)', path_str)]

def get_file_paths(directory: str = '', extension: str = '', keyword: str = '', session_type: str = '', keyword_exact=False, keyword_bool=False, not_keyword='', print_paths=False, print_n=np.inf) -> list:
    """
    Get all files matching extension and keyword in a directory and its subdirectories.

    Parameters:
    -----------
    directory : str
        Directory to search in
    extension : str
        File extension to match (e.g., 'npy', 'csv')
    keyword : str
        Keyword to match in filename
    session_type : str
        Session type prefix to filter by (e.g., 'm' for mouse sessions)
    keyword_exact : bool
        If True, keyword must match filename exactly
    keyword_bool : bool
        If True, apply not_keyword filter
    not_keyword : str
        Keyword to exclude from results
    print_paths : bool
        If True, print found paths
    print_n : int
        Number of paths to print (if print_paths=True)

    Returns:
    --------
    list
        List of Path objects matching the criteria, sorted naturally
    """
    if keyword_bool:
        if keyword_exact:
            paths = [f for f in Path(directory).glob(f'**/{session_type}*/{keyword}.{extension}') if not_keyword not in str(f)]
        else:
            paths = [f for f in Path(directory).glob(f'**/{session_type}*/*.{extension}') if keyword in f.name and not_keyword not in str(f)]
    else:
        if keyword_exact:
            paths = [f for f in Path(directory).glob(f'**/{session_type}*/{keyword}.{extension}')]
        else:
            paths = [f for f in Path(directory).glob(f'**/{session_type}*/*.{extension}') if keyword in f.name]
    # Sort paths using natural sorting
    paths = sorted(paths, key=natural_sort_key)
    print(f'Found {len(paths)} {keyword}.{extension} files')
    if print_paths:
            show_paths(paths, print_n)
    return paths

def get_dir_paths(directory: str = '', keyword: str = '', session_type: str = '', keyword_exact=False, keyword_bool=False, not_keyword='', print_paths=False, print_n=np.inf) -> list:
    """
    Get all directories matching keyword in a directory and its subdirectories.
    Same matching behavior as get_file_paths, but for directories rather than files.

    Parameters:
    -----------
    directory : str
        Directory to search in
    keyword : str
        Keyword to match in directory name
    session_type : str
        Session type prefix to filter by (e.g., 'm' for mouse sessions)
    keyword_exact : bool
        If True, keyword must match directory name exactly
    keyword_bool : bool
        If True, apply not_keyword filter
    not_keyword : str
        Keyword to exclude from results
    print_paths : bool
        If True, print found paths
    print_n : int
        Number of paths to print (if print_paths=True)

    Returns:
    --------
    list
        List of Path objects matching the criteria, sorted naturally
    """
    if keyword_bool:
        if keyword_exact:
            paths = [f for f in Path(directory).glob(f'**/{session_type}*/{keyword}') if f.is_dir() and not_keyword not in str(f)]
        else:
            paths = [f for f in Path(directory).glob(f'**/{session_type}*/*') if f.is_dir() and keyword in f.name and not_keyword not in str(f)]
    else:
        if keyword_exact:
            paths = [f for f in Path(directory).glob(f'**/{session_type}*/{keyword}') if f.is_dir()]
        else:
            paths = [f for f in Path(directory).glob(f'**/{session_type}*/*') if f.is_dir() and keyword in f.name]
    # Sort paths using natural sorting
    paths = sorted(paths, key=natural_sort_key)
    print(f'Found {len(paths)} {keyword} directories')
    if print_paths:
            show_paths(paths, print_n)
    return paths

def show_paths(data_paths, print_n=np.inf):
    """
    Print collected paths and their indices.

    Parameters:
    -----------
    data_paths : list
        List of paths to print
    print_n : int
        Maximum number of paths to print
    """
    for ii, path in enumerate(data_paths[:min(print_n, len(data_paths))]):
        print(f"{ii} {path}")

def filter_paths(paths_to_filter, paths_to_reference, report_rejected=False):
    """
    Paths are valid only if their final two parent directories (mouse and session ids)
    match the reference paths.

    Parameters:
    -----------
    paths_to_filter : list
        Paths to filter
    paths_to_reference : list
        Reference paths to match against
    report_rejected : bool
        If True, print the paths that were dropped (no matching mouse/session
        id found in paths_to_reference) (default: False)

    Returns:
    --------
    list
        Filtered paths
    """
    filtered_paths = []
    rejected_paths = []
    for path in paths_to_filter:
        matched = False
        for ref_path in paths_to_reference:
            if (path.parents[1].name == ref_path.parents[1].name and
                path.parents[0].name == ref_path.parents[0].name):
                filtered_paths.append(path)
                matched = True
                break
        if not matched:
            rejected_paths.append(path)

    if report_rejected:
        print(f'Rejected {len(rejected_paths)} of {len(paths_to_filter)} paths:')
        show_paths(rejected_paths)

    return filtered_paths

def filter_paths_numeric(paths, session_type: str, min_value):
    """
    Filter paths by checking if session number meets minimum threshold.

    Parameters:
    -----------
    paths : list
        Paths to filter
    session_type : str
        Session type prefix (e.g., 'm' for mouse)
    min_value : int
        Minimum session number to include

    Returns:
    --------
    list
        Filtered paths
    """
    return [
        p for p in paths
        if not any(
            part.startswith(session_type) and part[1:].isdigit() and int(part[1:]) < min_value
            for part in p.parts
        )
    ]

def filter_paths_by_session_id(data_paths, session_id_threshold: int, part=-2, greater=True):
    """
    Filter paths by checking if session id is greater/less than a given threshold.

    Parameters:
    -----------
    data_paths : list
        Paths to filter
    session_id_threshold : int
        Threshold value for comparison
    part : int
        Index of path part containing session_id (default: -2)
    greater : bool
        If True, keep sessions > threshold; if False, keep sessions < threshold

    Returns:
    --------
    list
        Filtered paths
    """
    filtered_paths = []
    for path in data_paths:
        session_id = path.parts[part] # Extract session_id
        numeric_value = int(re.search(r'\d+', session_id).group()) # Extract numeric part of session_id
        if greater:
            if int(numeric_value) > session_id_threshold:
                filtered_paths.append(path)
        else:
            if int(numeric_value) < session_id_threshold:
                filtered_paths.append(path)
    return filtered_paths

def get_savedirs(path):
    """
    Get the name of the last two directories in data path.

    Parameters:
    -----------
    path : str or Path
        Path to extract directories from

    Returns:
    --------
    str
        Last two directories joined by os separator
    """
    path = str(path)
    parts = path.split(os.path.sep)
    return os.path.sep.join(parts[-3:-1])

def get_ids_from_path(data_paths, part=3):
    """
    Function to extract session id and mouse id from Open Ephys save directory name.

    Parameters:
    -----------
    data_paths : list
        List of Path objects
    part : int
        Index of path part containing the Open Ephys save directory

    Returns:
    --------
    tuple
        (session_ids, mouse_ids) - lists of extracted IDs
    """
    session_ids = []
    mouse_ids = []

    for data_path in data_paths:
        open_ephys_savedir = data_path.parts[part] # Open Ephys save path is in index 3 of full path
        mouse_id = open_ephys_savedir.split('_')[1]  # Mouse ID is before the first underscore
        session_id = open_ephys_savedir.split('_')[-1]  # Session ID is after the last underscore
        session_ids.append(session_id)
        mouse_ids.append(mouse_id)

    return session_ids, mouse_ids


# ============================================================================
# SIGNAL PROCESSING
# ============================================================================

def load_ephys(ephys_file: str, num_samples: int = -1, start = 0, stop = 0, nchannels: int = 32, dtype = np.uint32, order = 'C') -> np.array:
    """
    Load and reshape binary electrophysiology data into a NumPy array.

    Parameters:
    -----------
    ephys_file : str
        Path to the binary file containing electrophysiology data
    num_samples : int
        Number of samples to read from the file
    start : int
        Number of seconds to trim from beginning (default: 0)
    stop : int
        Number of seconds to trim from end (default: 0)
    nchannels : int
        Number of channels in the ephys data (default: 32)
    dtype : numpy dtype
        Data type of binary file (default: np.uint32)
    order : str
        Reshaping order - 'C' or 'F' (default: 'C')

    Returns:
    --------
    np.array
        A 2D NumPy array of the electrophysiology data, reshaped into
        (nchannels, number_of_samples_per_channel)
    """

    # reading in binary data
    num_samples = num_samples * nchannels
    ephys_bin = np.fromfile(ephys_file, dtype=dtype, count = num_samples)

    # ensuring equal samples from each channel
    num_complete_sets = len(ephys_bin) // nchannels
    ephys_bin = ephys_bin[:num_complete_sets * nchannels]

    # reshape 1d array into nchannels x num_samples NumPy array
    ephys_data = np.reshape(ephys_bin, (nchannels, -1), order=order)

    # removing start seconds from beggining, and stop from end of signal; default is 0
    start = start * 30000
    stop = stop * 30000

    if stop == 0:
        ephys = ephys_data[:, start:]
    else:
        ephys = ephys_data[:, start: -stop]

    return ephys

def clip_outliers_with_window(data: np.ndarray, clip_mult: float = 2, window_size: int = 30000, overlap: int = 10000) -> np.ndarray:
    """
    Clips outlier values in neural data with a ±1 sample window around detected outliers.

    Parameters:
    -----------
    data : np.ndarray
        Data array of shape (n_channels, n_samples)
    clip_mult : float
        Multiplier for min/max thresholds (default: 2)
    window_size : int
        Size of sliding window for min/max calculation (default: 30000)
    overlap : int
        Overlap between windows (default: 10000)

    Returns:
    --------
    np.ndarray
        Processed data array with outliers set to zero
    """
    # Calculate number of windows
    num_windows = (data.shape[1] - window_size) // (window_size - overlap) + 1
    min_vals = np.zeros((data.shape[0], num_windows))
    max_vals = np.zeros((data.shape[0], num_windows))

    # Process each channel separately to get min/max values
    for ch in range(data.shape[0]):
        for i in range(num_windows):
            start = i * (window_size - overlap)
            end = start + window_size
            min_vals[ch,i] = np.min(data[ch,start:end])
            max_vals[ch,i] = np.max(data[ch,start:end])

    # Get mean of min and max values per channel
    avg_min_vals = np.mean(min_vals, axis=1)
    avg_max_vals = np.mean(max_vals, axis=1)

    # Apply clipping thresholds per channel
    for ch in range(data.shape[0]):
        # Create boolean masks for outlier points
        upper_outliers = data[ch,:] > clip_mult*avg_max_vals[ch]
        lower_outliers = data[ch,:] < clip_mult*avg_min_vals[ch]

        # Combine outlier masks
        outliers = upper_outliers | lower_outliers

        # Create shifted masks for ±1 window
        outliers_shifted_left = np.roll(outliers, 1)
        outliers_shifted_right = np.roll(outliers, -1)

        # Combine all masks to include the window
        final_mask = outliers | outliers_shifted_left | outliers_shifted_right

        # Set values to zero where mask is True
        data[ch, final_mask] = 0

    return data


# ============================================================================
# TTL PROCESSING
# ============================================================================

def ttl_bool(data_path: str, results_path: str, sample_hz=30000, resample_hz=1000, save=True):
    """
    Process TTL signal to boolean array.

    Parameters:
    -----------
    data_path : str
        Path to TTL .npy file
    results_path : str
        Path to save processed TTL
    sample_hz : int
        Original sampling rate (default: 30000)
    resample_hz : int
        Target sampling rate (default: 1000)
    save : bool
        If True, save to results_path

    Returns:
    --------
    np.ndarray
        Boolean TTL signal
    """
    data = np.load(data_path)

    #Resample data to 1000 Hz
    ttl_resample = data[::sample_hz//resample_hz]

    # Normalize to 0-1 range
    normalized = (ttl_resample - np.min(ttl_resample)) / (np.max(ttl_resample) - np.min(ttl_resample))

    # Rebuild ttl signal as boolean
    ttl_bool = ttl_resample > -30000

    if save:
        np.save(results_path, ttl_bool)
    return ttl_bool

def clean_camera_ttl(signal, threshold=-30000, min_frame_duration=10, min_frame_spacing=10, echo=False):
    """
    Clean camera TTL signals to extract valid frame pulses.

    Parameters:
    -----------
    signal : np.ndarray
        Raw TTL signal
    threshold : int
        Voltage threshold for detecting pulses (default: -30000)
    min_frame_duration : int
        Minimum pulse duration in samples (default: 10)
    min_frame_spacing : int
        Minimum spacing between pulses in samples (default: 10)
    echo : bool
        If True, print diagnostic information (default: False)

    Returns:
    --------
    np.ndarray
        Cleaned binary TTL signal
    """
    # Initial threshold
    binary = (signal < threshold).astype(int)
    if echo:
        print("Number of samples below threshold:", np.sum(binary))

    # Find potential frame boundaries
    transitions = np.diff(binary)
    starts = np.where(transitions == 1)[0]
    ends = np.where(transitions == -1)[0]
    if echo:
        print("Number of starts found:", len(starts))
        print("Number of ends found:", len(ends))
        if len(starts) > 0:
            print("First few start indices:", starts[:5])
        if len(ends) > 0:
            print("First few end indices:", ends[:5])

    # Ensure we have matching starts and ends
    if len(starts) == 0 or len(ends) == 0:
        if echo:
            print("No valid transitions found")
        return np.zeros_like(signal, dtype=int)

    if ends[0] < starts[0]:
        ends = ends[1:]
    if len(starts) > len(ends):
        starts = starts[:-1]

    # Filter based on duration and spacing
    valid_frames = []
    last_valid_end = -min_frame_spacing

    for start, end in zip(starts, ends):
        duration = end - start
        spacing = start - last_valid_end

        if duration >= min_frame_duration and spacing >= min_frame_spacing:
            valid_frames.append((start, end))
            last_valid_end = end

    # Create cleaned signal
    cleaned = np.zeros_like(signal, dtype=int)
    for start, end in valid_frames:
        cleaned[start:end] = 1

    return cleaned

def analyze_ttl_timing(signal, threshold=-25000):
    """
    Analyze TTL pulse timing and frame rates.

    Parameters:
    -----------
    signal : np.ndarray
        TTL signal to analyze
    threshold : int
        Voltage threshold for detecting pulses (default: -25000)
    """
    binary = (signal < threshold).astype(int)
    transitions = np.diff(binary)
    starts = np.where(transitions == 1)[0]
    ends = np.where(transitions == -1)[0]

    if len(starts) > 0 and len(ends) > 0:
        # Make sure we have matching pairs
        if ends[0] < starts[0]:
            ends = ends[1:]
        if len(starts) > len(ends):
            starts = starts[:-1]

        # Now calculate durations and spacings
        durations = ends - starts  # How long the signal is "on"
        spacings = starts[1:] - ends[:-1]  # Time between pulses

        print(f"Average pulse duration: {np.mean(durations):.2f} samples ({np.mean(durations)/1000*1000:.2f} ms)")
        print(f"Average spacing between pulses: {np.mean(spacings):.2f} samples ({np.mean(spacings)/1000*1000:.2f} ms)")
        print(f"Frame rate: {1000/np.mean(starts[1:] - starts[:-1]):.2f} fps")

        # Additional diagnostic info
        print(f"\nNumber of pulses analyzed: {len(durations)}")
        print(f"Duration range: {np.min(durations):.2f} to {np.max(durations):.2f} samples")
        print(f"Spacing range: {np.min(spacings):.2f} to {np.max(spacings):.2f} samples")

def process_ttl(ttl_path, ttl_floor=-32000, min_frame_duration=6, min_frame_spacing=6):
    """
    Process TTL signal from file - wrapper function for clean_camera_ttl.

    Parameters:
    -----------
    ttl_path : str or Path
        Path to TTL .npy file
    ttl_floor : int
        Voltage threshold for detecting pulses (default: -32000)
    min_frame_duration : int
        Minimum pulse duration in samples (default: 6)
    min_frame_spacing : int
        Minimum spacing between pulses in samples (default: 6)

    Returns:
    --------
    np.ndarray
        Cleaned boolean TTL signal
    """
    sample_hz=30000
    resample_hz=1000

    data = np.load(ttl_path)
    ttl_resample = data[::sample_hz//resample_hz]

    ttl_bool = clean_camera_ttl(ttl_resample,
                           threshold=ttl_floor,
                           min_frame_duration=min_frame_duration,
                           min_frame_spacing=min_frame_spacing)

    return ttl_bool

def crop_ttl(ttl_bool):
    """
    Crop TTL signal to valid transitions (remove start/end padding).

    Parameters:
    -----------
    ttl_bool : np.ndarray
        Boolean TTL signal

    Returns:
    --------
    tuple
        (ttl_crop, valid_transitions) - cropped TTL and transition indices
    """
    # Find all low-to-high transitions
    valid_transitions = np.where(np.diff(ttl_bool) == 1)[0]
    # Calculate duration between transitions by taking difference
    transition_durations = np.diff(valid_transitions)
    # Add the last duration by duplicating the final duration
    transition_durations = np.append(transition_durations, transition_durations[-1])
    # Keep only transitions that are at least 10 samples apart
    valid_transitions = valid_transitions[transition_durations >= 10]
    # Apply crop to ttl_bool
    ttl_crop = ttl_bool[valid_transitions[0]:valid_transitions[-1]]

    return ttl_crop, valid_transitions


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


# ============================================================================
# BEHAVIORAL DATA PROCESSING
# ============================================================================

def process_events(idx, event_paths_a, event_paths_b, columns: dict):
    """
    Process event data from paired CSV files.

    Parameters:
    -----------
    idx : int
        Index of the session to process
    event_paths_a : list
        List of paths to eventsA CSV files
    event_paths_b : list
        List of paths to eventsB CSV files
    columns : dict
        Dictionary of variable names and datatypes

    Returns:
    --------
    DataFrame
        DataFrame containing processed event data
    """
    # Load events .csv part A (This .csv is always 7 cols wide, but we don't hardcode in case Bonsai WriteCsv improves.)
    event_data_a = pd.read_csv(event_paths_a[idx])
    col_names_a = list(columns.keys())[:len(event_data_a.columns)]
    event_data_a.columns = col_names_a
    pd.to_datetime(event_data_a['timestamp'])

    # Load events .csv part B (col number varies by experimental condition, so we need to load in col names flexibly.)
    event_data_b = pd.read_csv(event_paths_b[idx])
    col_names_b = list(columns.keys())[len(event_data_a.columns):]
    event_data_b.columns = col_names_b

    # Concatenate eventsA and eventsB dataframes
    if len(event_data_a) == len(event_data_b):
        event_data = pd.concat([event_data_a, event_data_b], axis=1)
    else:
        print("Event dataframes must contain same number of rows")
        min_length = min(len(event_data_a), len(event_data_b))
        max_length = max(len(event_data_a), len(event_data_b))
        print(f"Trimmed long dataframe by {max_length-min_length} rows.")
        event_data_a = event_data_a.iloc[:min_length]
        event_data_b = event_data_b.iloc[:min_length]
        event_data = pd.concat([event_data_a, event_data_b], axis=1)

    # Set columns to appropriate types as specified in columns dictionary
    event_data = event_data.astype(columns)

    # Calculate speed and direction columns
    event_data['speed'] = calculate_speed(event_data)
    event_data['direction'] = calculate_direction(event_data)  # Check that this is working

    # Rebuild 'reward_state' as periods between click onset and poke events
    # reward_state = True from when 'click' goes False->True until either 'poke_left' or 'poke_right' goes False->True
    reward_state = np.zeros(len(event_data), dtype=bool)

    # Find click transitions from False to True
    click_onsets = np.where((event_data['click'].shift(1) == False) &
                           (event_data['click'] == True))[0]

    # Find poke transitions from False to True (either left or right)
    poke_left_onsets = np.where((event_data['poke_left'].shift(1) == False) &
                               (event_data['poke_left'] == True))[0]
    poke_right_onsets = np.where((event_data['poke_right'].shift(1) == False) &
                                (event_data['poke_right'] == True))[0]

    # Combine and sort all poke onsets
    all_poke_onsets = np.sort(np.concatenate([poke_left_onsets, poke_right_onsets]))

    # For each click onset, find the next poke onset and mark the period as reward_state
    for click_idx in click_onsets:
        # Find the next poke onset after this click onset
        next_pokes = all_poke_onsets[all_poke_onsets > click_idx]
        if len(next_pokes) > 0:
            poke_idx = next_pokes[0]
            # Mark reward_state period from click onset to poke onset
            reward_state[click_idx:poke_idx] = True

    event_data['reward_state'] = reward_state

    # Rename centroids so that they don't get confused with SLEAP centroid
    event_data = event_data.rename(columns={'centroid_x' : 'bonsai_centroid_x'})
    event_data = event_data.rename(columns={'centroid_y' : 'bonsai_centroid_y'})

    # Add 'drinking' column (period between reward initiation poke and start of ITI)
    event_data['drinking'] = calculate_drinking(event_data)

    return event_data

def calculate_speed(data):
    """
    Calculate speed from x,y coordinates.

    Parameters:
    -----------
    data : DataFrame
        DataFrame containing 'centroid_x' and 'centroid_y' columns

    Returns:
    --------
    np.ndarray
        Speed values (0 prepended to match data length)
    """
    dx = np.diff(data['centroid_x'])
    dy = np.diff(data['centroid_y'])
    speed = np.sqrt(dx**2 + dy**2)
    # Add 0 at start to match length
    return np.concatenate(([0], speed))

def calculate_direction(data):
    """
    Calculate movement direction in radians from x,y coordinates.

    Parameters:
    -----------
    data : DataFrame
        DataFrame containing 'centroid_x' and 'centroid_y' columns

    Returns:
    --------
    np.ndarray
        Direction values in radians (0 prepended to match data length)
    """
    dx = np.diff(data['centroid_x'])
    dy = np.diff(data['centroid_y'])
    direction = np.arctan2(dy, dx)
    # Add 0 at start to match length
    return np.concatenate(([0], direction))

def calculate_drinking(data):
    """
    Calculate drinking periods between reward_state True->False and ITI False->True.

    Parameters:
    -----------
    data : DataFrame
        DataFrame containing 'reward_state' and 'iti' columns

    Returns:
    --------
    np.ndarray
        Boolean array indicating drinking periods
    """
    drinking = np.zeros(len(data), dtype=bool)

    # Find reward_state transitions from True to False
    reward_transitions = np.where((data['reward_state'].shift(1) == True) &
                                 (data['reward_state'] == False))[0]

    # Find iti transitions from False to True
    iti_transitions = np.where((data['iti'].shift(1) == False) &
                              (data['iti'] == True))[0]

    # For each reward_state True->False transition, find the next iti False->True transition
    for reward_idx in reward_transitions:
        # Find the next iti transition after this reward transition
        next_iti = iti_transitions[iti_transitions > reward_idx]
        if len(next_iti) > 0:
            iti_idx = next_iti[0]
            # Mark drinking period from reward transition to iti transition
            drinking[reward_idx:iti_idx] = True

    return drinking


# ============================================================================
# KILOSORT SPIKE SORTING
# ============================================================================

def kilosort(data_path: str, results_path: str, probe_path: str = 'probe_maps/8_tetrode_2_region_20um.mat', num_channels: int = 32, settings: dict = {}, save_preprocessed: bool = True, clean_outliers: bool = True):
    """
    Run kilosort4. Use settings dictionary to change kilosort settings for the run.

    Parameters:
    -----------
    data_path : str
        Path to neural data file (.npy or .bin)
    results_path : str
        Path to save Kilosort results
    probe_path : str
        Path to probe configuration file (default: 'probe_maps/8_tetrode_2_region_20um.mat')
    num_channels : int
        Number of channels in data (default: 32)
    settings : dict
        Kilosort settings dictionary (default: {})
    save_preprocessed : bool
        If True, save preprocessed data (default: True)
    clean_outliers : bool
        If True, clip outliers before sorting (default: True)

    Returns:
    --------
    tuple or None
        Kilosort results (ops, st, clu, tF, Wall, similar_templates, is_ref, est_contam_rate, kept_spikes)
        or None if sorting failed
    """
    # Initialize paths
    data_path = Path(data_path)
    results_path = Path(results_path)

    # Multiplier for min/max thresholds. Values outside these ranges will be set to zero. Only applies if clean_outliers = True.
    clip_mult = 3

    # Handle numpy files by temporarily converting to .bin format
    if data_path.suffix == '.npy':
        # Load .npy file and save as binary
        data = np.load(data_path)
        print(f"{data_path.parent}")
        print(f"Data import shape:{data.shape}")
        data_min = data.min()
        data_max = data.max()
        data_std = data.std()

        # Apply outlier clipping
        if clean_outliers:
            data = clip_outliers_with_window(data, clip_mult)

        data = data.reshape(-1, order = 'F')
        temp_bin_path = data_path.parent / 'temp.bin'
        data.tofile(temp_bin_path)
        print(f"Created temporary binary file: {temp_bin_path}")

        # Create temporary binary file in data parent directory
        data_path = data_path.parent / 'temp.bin'

    else:
        data = np.load(data_path)
        if clean_outliers:
            data = clip_outliers_with_window(data, clip_mult)

    # Create results directory if it doesn't exist
    results_path.mkdir(parents=True, exist_ok=True)

    # Define Kilosort4 settings for the current run

    settings = settings  #{'data_dir': data_path.parent, 'n_chan_bin': num_channels, 'Th_universal': 10, 'Th_learned': 9, 'nblocks': 0, 'drift_smoothing': [0, 0, 0], 'dminx': 20, 'artifact_threshold': np.inf, 'batch_size': 60000}
    settings['data_dir'] = Path(data_path).parent

    # Run Kilosort 4
    try:
        ops, st, clu, tF, Wall, similar_templates, is_ref, est_contam_rate, kept_spikes = \
            run_kilosort(
                settings=settings,
                probe_name=Path.cwd() / probe_path,
                save_preprocessed_copy=save_preprocessed,
                do_CAR= False,
                results_dir=results_path,
                data_dtype = 'int16',
                device=torch.device('cuda'),
                #verbose_console=True,
                #verbose_log=True
                )

        # Delete temporary binary file from drive if it exists
        temp_bin_path = data_path.parent / 'temp.bin'
        if temp_bin_path.exists():
            temp_bin_path.unlink()

        # Write to 'good' units summary
        unit_summary(data_path, results_path, data_min, data_max, data_std, clip_mult, error=False)

        # Return results
        return ops, st, clu, tF, Wall, similar_templates, is_ref, est_contam_rate, kept_spikes

    except:
        # Write error to log
        unit_summary(data_path, results_path, data_min, data_max, data_std, clip_mult, error=True)
        return None

def reset_dat_path_in_params(file_path, new_dat_path='temp_wh.dat'):
    """
    Clears and resets dat_path in params.py file to local temp_wh.dat.

    Parameters:
    -----------
    file_path : str or Path
        Path to params.py file
    new_dat_path : str
        New dat_path value (default: 'temp_wh.dat')

    Returns:
    --------
    bool
        True if successful
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # Pattern to match dat_path assignment
    pattern = r'(dat_path\s*=\s*)["\'].*?["\']'
    updated_content = re.sub(pattern, f'\\1"{new_dat_path}"', content)

    # Write back to file
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(updated_content)

    return True

def unit_summary(data_path, results_path, data_min, data_max, data_std, clip_mult, error=False):
    """
    Grab the number of single units found from kilosort.log and append them to a summary txt file.

    Parameters:
    -----------
    data_path : str or Path
        Path to input data
    results_path : Path
        Path to Kilosort results directory
    data_min : float
        Minimum value in data
    data_max : float
        Maximum value in data
    data_std : float
        Standard deviation of data
    clip_mult : float
        Clipping multiplier used
    error : bool
        If True, log as error (default: False)
    """

    mouse_session = get_savedirs(data_path)
    savedir = results_path.parents[1]

    log_file = savedir / mouse_session / "kilosort4.log"
    output_file = savedir / "good_units.txt"

    with open(log_file, 'r') as file:
        content = file.read()

    # Use regex to find the number before "units"
    pattern = r'(\d{1,3}) units found with good refractory periods'
    match = re.search(pattern, content)

    if match and not error:
        # Extract the number from the first capture group
        num_units = match.group(1)

        # Append the number to the output file
        with open(output_file, 'a') as outfile:
            outfile.write(f"{mouse_session} - {num_units} units - min: {data_min} max: {data_max} std: {round(data_std, 3)}, clip_mult: {clip_mult}\n")
    elif error:
        with open(output_file, 'a') as outfile:
            outfile.write(f"{mouse_session} - Kilosort failed - min: {data_min} max: {data_max} std: {round(data_std, 3)}, clip_mult: {clip_mult}\n")
    else:
        with open(output_file, 'a') as outfile:
            outfile.write(f"{mouse_session} - No matching pattern found in the log file\n")

    print(f"Summary written to {output_file}")
