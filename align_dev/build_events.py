"""Build the working per-session event dataframe directly from raw Bonsai CSVs.

Uses *_trialsFixed.csv instead of *_eventsA.csv for the "A" side of the event
data, because eventsA.csv's trial_number column is unreliable (checked on
9000/o2: eventsA counts 24 unique trials vs. 75 in trialsFixed for the same
session/row-count). trialsFixed.csv has the same shape and remaining columns
as eventsA.csv, so it drops straight into utils.process_events().

Deliberately stops short of assigning an ephys-clock timestamp - that's
alignment.py's job. The only per-session "ephys time" concept produced here is
'bonsai_ts': milliseconds since Open Ephys recording start, derived purely from
Bonsai's own wall-clock timestamp column. No camera TTL is involved anywhere
in this module.
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from utils import process_events, open_ephys_start_time, timestamp_to_ms  # noqa: E402

COLUMNS = {
    'trial_number': 'uint8',
    'timestamp': 'str',
    'poke_left': 'bool',
    'poke_right': 'bool',
    'centroid_x': 'uint16',
    'centroid_y': 'uint16',
    'target_cell': 'str',
    'iti': 'bool',
    'water_left': 'bool',
    'water_right': 'bool',
    'reward_state': 'bool',
    'click': 'bool',
    'flip_state': 'bool',
}


def find_session_files(bonsai_dir: Path):
    """Locate the trialsFixed/eventsB CSVs for one session's bonsai directory."""
    trialsfixed = list(bonsai_dir.glob('*_trialsFixed.csv'))
    eventsb = list(bonsai_dir.glob('*_eventsB.csv'))
    if len(trialsfixed) != 1 or len(eventsb) != 1:
        raise FileNotFoundError(
            f"Expected exactly one trialsFixed.csv and one eventsB.csv in {bonsai_dir}, "
            f"found {len(trialsfixed)} and {len(eventsb)}"
        )
    return trialsfixed[0], eventsb[0]


def discover_usable_sessions(bonsai_dir: Path, preprocessed_dir: Path):
    """List (animal, session) pairs that have trialsFixed.csv + eventsB.csv
    (bonsai side) and reward_state.npy + iti_state.npy + sync_messages.txt
    (ephys side)."""
    sessions = []
    for animal_dir in sorted(bonsai_dir.iterdir()):
        if not animal_dir.is_dir():
            continue
        for sess_dir in sorted(animal_dir.iterdir()):
            if not sess_dir.is_dir():
                continue
            pre_dir = preprocessed_dir / animal_dir.name / sess_dir.name
            try:
                find_session_files(sess_dir)
            except FileNotFoundError:
                continue
            required = ['reward_state.npy', 'iti_state.npy', 'sync_messages.txt']
            if all((pre_dir / f).exists() for f in required):
                sessions.append((animal_dir.name, sess_dir.name))
    return sessions


def build_session_dataframe(bonsai_dir: Path, sync_messages_path: Path):
    """Build the working event dataframe for one session.

    Returns a DataFrame with a 'bonsai_ts' column (ms since Open Ephys start,
    wall-clock based) plus the rebuilt 'trial_number'/'reward_state'/'iti'
    columns from utils.process_events.
    """
    trialsfixed_path, eventsb_path = find_session_files(bonsai_dir)

    event_data = process_events(0, [trialsfixed_path], [eventsb_path], COLUMNS)

    oe_start_ms = open_ephys_start_time(sync_messages_path)
    event_data['bonsai_ts'] = event_data['timestamp'].apply(timestamp_to_ms) - int(oe_start_ms)

    return event_data
