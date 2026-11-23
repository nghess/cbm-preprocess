"""Regenerate trialsFixed.csv next to eventsA.csv under e:/cbm-odor/bonsai.

Port of D:\\code\\cbm-odor\\fix_trial_count_batch.ipynb's fix, re-run against the
canonical e:/cbm-odor tree instead of the (now-retired) d:/data/cbm-odor
working copy, so build_events.py's discover_usable_sessions()/
find_session_files() have a trialsFixed.csv to find there too.

trial_number in the raw eventsA.csv (Item1) undercounts actual trials, so this
recomputes it from eventsB's iti column (Item1): a new trial starts every time
iti transitions from True to False (ITI ends, trial begins). Writes a
corrected copy (..._trialsFixed.csv); the original eventsA.csv is untouched.
Skips sessions that already have a trialsFixed.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

BONSAI_DIR = Path('e:/cbm-vision/bonsai')


def fix_trial_numbers(iti):
    trial_starts = np.zeros(len(iti), dtype=bool)
    trial_starts[0] = True
    trial_starts[1:] = iti[:-1] & ~iti[1:]
    return np.cumsum(trial_starts) - 1


def fix_session_trial_count(events_a_path: Path, events_b_path: Path):
    events_a = pd.read_csv(events_a_path)
    events_b = pd.read_csv(events_b_path)
    if len(events_a) != len(events_b):
        raise ValueError(f"row count mismatch: eventsA has {len(events_a)}, eventsB has {len(events_b)}")

    old_trial_number = events_a['Item1'].to_numpy()
    iti = events_b['Item1'].to_numpy(dtype=bool)
    new_trial_number = fix_trial_numbers(iti)

    n_transitions = int(np.sum(iti[:-1] & ~iti[1:]))
    if n_transitions != len(np.unique(new_trial_number)) - 1:
        raise AssertionError("iti transition count doesn't match recomputed trial count")

    with open(events_a_path, newline='') as f:
        content = f.read()
    trailing_newline = content.endswith('\r\n')
    lines = content.split('\r\n')
    if trailing_newline:
        lines = lines[:-1]
    header, data_lines = lines[0], lines[1:]
    if len(data_lines) != len(new_trial_number):
        raise ValueError(f"row count mismatch after re-parsing eventsA text ({len(data_lines)} vs {len(new_trial_number)})")

    fixed_lines = [header]
    for trial_num, line in zip(new_trial_number, data_lines):
        _, rest = line.split(',', 1)
        fixed_lines.append(f"{trial_num},{rest}")

    fixed_name = events_a_path.stem.replace('eventsA', 'trialsFixed') + events_a_path.suffix
    fixed_path = events_a_path.with_name(fixed_name)
    assert 'eventsA' not in fixed_path.name and 'eventsB' not in fixed_path.name

    fixed_content = '\r\n'.join(fixed_lines) + ('\r\n' if trailing_newline else '')
    with open(fixed_path, 'w', newline='') as f:
        f.write(fixed_content)

    return {
        'mouse_id': events_a_path.parent.parent.name,
        'session_id': events_a_path.parent.name,
        'n_rows': len(events_a),
        'n_trials_old': len(np.unique(old_trial_number)),
        'n_trials_new': len(np.unique(new_trial_number)),
        'fixed_path': fixed_path,
    }


def main():
    results, skipped, errors = [], [], []

    for animal_dir in sorted(BONSAI_DIR.iterdir()):
        if not animal_dir.is_dir():
            continue
        for sess_dir in sorted(animal_dir.iterdir()):
            if not sess_dir.is_dir():
                continue
            events_a = list(sess_dir.glob('*_eventsA.csv'))
            events_b = list(sess_dir.glob('*_eventsB.csv'))
            if len(events_a) != 1 or len(events_b) != 1:
                continue
            if list(sess_dir.glob('*_trialsFixed.csv')):
                skipped.append(f"{animal_dir.name}/{sess_dir.name}")
                continue
            name = f"{animal_dir.name}/{sess_dir.name}"
            try:
                res = fix_session_trial_count(events_a[0], events_b[0])
                results.append(res)
                print(f"OK   {name}: {res['n_trials_old']} -> {res['n_trials_new']} trials")
            except Exception as e:
                errors.append((name, str(e)))
                print(f"FAIL {name}: {e}")

    print(f"\n{len(results)} fixed, {len(skipped)} already had trialsFixed.csv, {len(errors)} failed")
    return results, skipped, errors


if __name__ == '__main__':
    main()
