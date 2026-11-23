"""Kilosort4 wrapper. The only cbm module that imports torch and kilosort."""

from pathlib import Path
import re

import numpy as np
import torch
from kilosort import run_kilosort

from .paths import get_savedirs
from .ephys import clip_outliers_with_window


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

    # Original stem (e.g. 'ob_mua'), used to name the temp binary below --
    # not a hardcoded 'temp.bin' -- so two regions from the same session
    # (ob_mua.bin/hc_mua.bin sitting in the same source directory) can't
    # collide when their array tasks run concurrently on separate GPU nodes.
    orig_stem = data_path.stem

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
        temp_bin_path = data_path.parent / f'{orig_stem}_temp.bin'
        data.tofile(temp_bin_path)
        print(f"Created temporary binary file: {temp_bin_path}")

        # Point data_path at the temporary binary file
        data_path = temp_bin_path

    elif data_path.suffix == '.bin':
        # Raw .bin inputs (e.g. hc_mua.bin/ob_mua.bin) are written channel-major
        # -- each channel's full timeseries contiguous -- since that's the
        # natural on-disk order of a plain .tofile() on a C-contiguous
        # (channels, samples) array. Kilosort expects the opposite: sample-
        # major, channel-interleaved (the SpikeGLX/OpenEphys .dat convention).
        # Reshaping recovers the (channels, samples) array as originally
        # written; transposing before the write flips it to the interleaved
        # layout Kilosort actually reads. Still a temp-file write (the reorder
        # requires touching every byte either way), just without the .npy
        # round trip. n_chan_bin (from the caller's settings dict) takes
        # precedence over num_channels since it's the value actually driving
        # Kilosort's own read of the reordered file.
        n_chan = settings.get('n_chan_bin', num_channels)
        data = np.fromfile(data_path, dtype=np.int16).reshape((n_chan, -1))
        print(f"{data_path.parent}")
        print(f"Data import shape:{data.shape}")
        data_min = data.min()
        data_max = data.max()
        data_std = data.std()

        if clean_outliers:
            data = clip_outliers_with_window(data, clip_mult)

        temp_bin_path = data_path.parent / f'{orig_stem}_temp.bin'
        np.ascontiguousarray(data.T).tofile(temp_bin_path)
        print(f"Created temporary binary file: {temp_bin_path}")

        data_path = temp_bin_path

    else:
        raise ValueError(f"kilosort() expects a .npy or .bin data_path, got: {data_path.suffix!r}")

    # Create results directory if it doesn't exist
    results_path.mkdir(parents=True, exist_ok=True)

    # Define Kilosort4 settings for the current run

    settings = settings  #{'data_dir': data_path.parent, 'n_chan_bin': num_channels, 'Th_universal': 10, 'Th_learned': 9, 'nblocks': 0, 'drift_smoothing': [0, 0, 0], 'dminx': 20, 'artifact_threshold': np.inf, 'batch_size': 60000}
    settings['data_dir'] = data_path.parent

    # Run Kilosort 4
    try:
        # filename is passed explicitly rather than relying on Kilosort's own
        # find_binary(data_dir=...) autodiscovery: that directory can contain
        # other .bin files (the raw ob_mua.bin/hc_mua.bin, or a sibling
        # region's temp file running concurrently), and find_binary has no way
        # to know which one this task actually wants.
        ops, st, clu, tF, Wall, similar_templates, is_ref, est_contam_rate, kept_spikes = \
            run_kilosort(
                settings=settings,
                probe_name=Path.cwd() / probe_path,
                filename=data_path,
                save_preprocessed_copy=save_preprocessed,
                do_CAR= False,
                results_dir=results_path,
                data_dtype = 'int16',
                device=torch.device('cuda'),
                #verbose_console=True,
                #verbose_log=True
                )

        # Delete temporary binary file from drive if it exists
        if data_path.exists():
            data_path.unlink()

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
