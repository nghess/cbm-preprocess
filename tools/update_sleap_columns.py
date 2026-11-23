"""Replace the SLEAP keypoint columns in existing events.csv files with a newer SLEAP export.

Use this after re-running SLEAP (new model / new skeleton nodes) when you don't
want to re-run 5_process_events.ipynb and 6_sync_events_and_ephys.ipynb from
scratch. Every non-SLEAP column (Bonsai events, speed/direction/drinking,
timestamp_ms from the ephys alignment, ...) is left untouched; the old SLEAP
block (frame_idx + <node>_x/<node>_y) is dropped and the new one appended.

Inputs per session, under {root}/bonsai/{mouse_id}/{session_id}/:
    <stem>.slp.csv   (written by sleap_batch.sh on Talapas)

Targets per session (each that exists is updated):
    {root}/bonsai/{mouse_id}/{session_id}/events.csv        (older 5_process_events output)
    {root}/events_temp/{mouse_id}/{session_id}/events.csv   (from 5_process_events)
    {root}/events/{mouse_id}/{session_id}/events.csv        (from 6_sync_events_and_ephys)

Row alignment: if the existing events.csv has a frame_idx column, new SLEAP rows
are matched on frame_idx (exact). Otherwise falls back to the same rule as
5_process_events.ipynb - the video starts slightly ahead of the events, so the
first len(sleap) - len(events) SLEAP rows are dropped.

Examples:
    python tools/update_sleap_columns.py e:/cbm-odor --dry-run
    python tools/update_sleap_columns.py e:/cbm-odor
    python tools/update_sleap_columns.py e:/cbm-odor --mice 9000 9002 --sessions o2 x1
"""

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_TREES = ('bonsai', 'events_temp', 'events')
SLEAP_GLOB = '*.slp.csv'
COORD_RE = re.compile(r'^(.+)_(x|y)$')


def old_sleap_columns(columns):
    """frame_idx plus every <node>_x/<node>_y column that isn't a Bonsai column."""
    return [c for c in columns
            if c == 'frame_idx' or (COORD_RE.match(c) and not c.startswith('bonsai_'))]


def find_sleap_csv(root, mouse_id, session_id):
    matches = sorted((root / 'bonsai' / mouse_id / session_id).glob(SLEAP_GLOB))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected 1 {SLEAP_GLOB}, found {len(matches)}: {[m.name for m in matches]}")
    return matches[0]


def align_sleap(events, sleap):
    """Return SLEAP rows aligned 1:1 with events rows, plus a short note on how."""
    end_offset = len(sleap) - len(events)
    sleap = sleap.set_index('frame_idx', drop=False)

    if 'frame_idx' in events.columns and events['frame_idx'].notna().all():
        old_idx = events['frame_idx'].astype(np.int64).to_numpy()
        missing = np.setdiff1d(old_idx, sleap.index.to_numpy())
        if len(missing):
            raise ValueError(f"{len(missing)} frame_idx values in events.csv not in SLEAP csv "
                             f"(e.g. {missing[:5].tolist()})")
        aligned = sleap.loc[old_idx].reset_index(drop=True)
        how = f"matched on frame_idx {old_idx[0]}..{old_idx[-1]}"
        if old_idx[0] != end_offset:
            how += f" (NOTE: end-alignment would have given offset {end_offset})"
        return aligned, how

    if end_offset < 0:
        raise ValueError(f"SLEAP csv has {len(sleap)} rows, fewer than events.csv ({len(events)})")
    aligned = sleap.iloc[end_offset:].reset_index(drop=True)
    return aligned, f"no usable frame_idx in events.csv; end-aligned with offset {end_offset}"


def update_events_file(events_path, sleap, dry_run):
    events = pd.read_csv(events_path, float_precision='round_trip', low_memory=False)
    drop_cols = old_sleap_columns(events.columns)
    aligned, how = align_sleap(events, sleap)

    new_events = pd.concat([events.drop(columns=drop_cols), aligned], axis=1)

    removed = [c for c in drop_cols if c not in aligned.columns]
    added = [c for c in aligned.columns if c not in drop_cols]
    if not dry_run:
        tmp_path = events_path.with_name(events_path.name + '.tmp')
        new_events.to_csv(tmp_path, index=False)
        os.replace(tmp_path, events_path)  # atomic: never leaves a half-written events.csv
    return how, added, removed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('root', type=Path, help="experiment root, e.g. e:/cbm-odor")
    parser.add_argument('--trees', nargs='+', default=list(DEFAULT_TREES),
                        help=f"subfolders of root holding {{mouse}}/{{session}}/events.csv (default: {' '.join(DEFAULT_TREES)})")
    parser.add_argument('--mice', nargs='+', help="only these mouse IDs")
    parser.add_argument('--sessions', nargs='+', help="only these session IDs")
    parser.add_argument('--dry-run', action='store_true', help="report what would change without writing")
    args = parser.parse_args()

    root = args.root
    targets = []
    for tree in args.trees:
        targets += sorted((root / tree).glob('*/*/events.csv'))
    targets = [p for p in targets
               if (not args.mice or p.parts[-3] in args.mice)
               and (not args.sessions or p.parts[-2] in args.sessions)]
    if not targets:
        sys.exit(f"No events.csv found under {root} / {args.trees}")

    print(f"{'[DRY RUN] ' if args.dry_run else ''}{len(targets)} events.csv files under {root}\n")

    sleap_cache = {}
    n_ok, failures, column_changes = 0, [], set()
    for events_path in targets:
        mouse_id, session_id = events_path.parts[-3], events_path.parts[-2]
        label = f"{events_path.parts[-4]}/{mouse_id}/{session_id}"
        try:
            key = (mouse_id, session_id)
            if key not in sleap_cache:
                sleap_cache.clear()  # only the current session's csv is needed at a time
                sleap_cache[key] = pd.read_csv(find_sleap_csv(root, mouse_id, session_id))
            how, added, removed = update_events_file(events_path, sleap_cache[key], args.dry_run)
            column_changes.add((tuple(added), tuple(removed)))
            print(f"OK   {label}: {how}")
            n_ok += 1
        except Exception as e:
            print(f"FAIL {label}: {e}")
            failures.append(label)

    print(f"\n{n_ok} {'would be ' if args.dry_run else ''}updated, {len(failures)} failed")
    for added, removed in sorted(column_changes):
        print(f"  columns added:   {list(added) or 'none'}")
        print(f"  columns removed: {list(removed) or 'none'}")
    if failures:
        print("Failed:", ', '.join(failures))


if __name__ == '__main__':
    main()
