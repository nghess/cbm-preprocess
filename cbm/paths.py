"""Finding, filtering and parsing data paths."""

import os
from pathlib import Path
import re

import numpy as np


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
