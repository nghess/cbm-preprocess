"""Loading and cleaning ephys signals, and TTL handling."""

import numpy as np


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
