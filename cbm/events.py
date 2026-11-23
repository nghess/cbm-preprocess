"""Merging Bonsai event streams and deriving behavioral columns."""

import numpy as np
import pandas as pd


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
