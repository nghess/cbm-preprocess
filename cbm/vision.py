"""Head direction, field of view, and visual-stimulus visibility for
cbm-vision sessions - used by 6a_sync_vision_stimuli.ipynb to write each
session's vision_events.csv (loaded by cbm-viewer).

numpy/pandas over events.csv-style columns (nose_x/y, centroid_x/y,
trial_number, flip_state, iti), plus cv2/PyAV for reading the video in
detect_stimulus_on. Originally developed and validated in cbm-viewer.

All coordinates are raw camera pixels (portrait, before the viewer's display
rotation); angles are radians in image coordinates (0 = +x, increasing
toward +y, i.e. clockwise on screen).
"""
from dataclasses import dataclass
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class StimulusEllipse:
    """A stimulus circle as it appears in the camera image - an ellipse,
    since the camera views the monitor obliquely. Same parameterization as
    cv2.fitEllipse/cv2.ellipse: center, *full* axis lengths, rotation (deg)."""
    cx: float
    cy: float
    width: float
    height: float
    angle_deg: float

    def perimeter(self, n: int = 72) -> np.ndarray:
        """(n, 2) points evenly spaced (in parameter) around the ellipse."""
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        a, b = self.width / 2, self.height / 2
        th = np.deg2rad(self.angle_deg)
        x, y = a * np.cos(t), b * np.sin(t)
        return np.column_stack([self.cx + x * np.cos(th) - y * np.sin(th),
                                self.cy + x * np.sin(th) + y * np.cos(th)])

    def contains(self, x, y) -> np.ndarray:
        th = np.deg2rad(self.angle_deg)
        dx, dy = np.asarray(x) - self.cx, np.asarray(y) - self.cy
        u = dx * np.cos(th) + dy * np.sin(th)
        v = -dx * np.sin(th) + dy * np.cos(th)
        return (u / (self.width / 2)) ** 2 + (v / (self.height / 2)) ** 2 <= 1


def head_direction(df: pd.DataFrame) -> pd.Series:
    """Heading along the centroid -> nose vector. NaN where either point is
    untracked, or where they coincide (no meaningful direction)."""
    dx = df['nose_x'] - df['centroid_x']
    dy = df['nose_y'] - df['centroid_y']
    return np.arctan2(dy, dx).where((dx != 0) | (dy != 0))


def fov_origin(df: pd.DataFrame, origin_fraction: float = 2 / 3) -> tuple[pd.Series, pd.Series]:
    """FOV apex: origin_fraction of the way from the centroid to the nose."""
    x = df['centroid_x'] + origin_fraction * (df['nose_x'] - df['centroid_x'])
    y = df['centroid_y'] + origin_fraction * (df['nose_y'] - df['centroid_y'])
    return x, y


def stimulus_in_fov(df: pd.DataFrame, ellipse: StimulusEllipse, span_deg: float = 240,
                    origin_fraction: float = 2 / 3, n_perimeter: int = 72,
                    chunk: int = 20000) -> pd.Series:
    """Per-frame: does any part of the stimulus ellipse fall inside the FOV
    sector (rays extended infinitely)? Nullable boolean, <NA> where the
    head direction is undefined.

    With span_deg >= 180 the blind spot behind the head is a convex wedge,
    and so is the ellipse - so the stimulus is entirely hidden iff every
    perimeter point lies in the blind spot. Visible therefore means: some
    perimeter point is within span/2 of the heading, or the FOV apex is
    inside the ellipse itself. (For span_deg < 180 the same perimeter test
    can miss an ellipse that straddles a narrow sector without any
    perimeter point inside it.)
    """
    heading = head_direction(df).to_numpy(dtype=float)
    ox, oy = (s.to_numpy(dtype=float) for s in fov_origin(df, origin_fraction))
    pts = ellipse.perimeter(n_perimeter)
    half_span = np.deg2rad(span_deg) / 2

    visible = np.zeros(len(df), dtype=bool)
    for start in range(0, len(df), chunk):  # bound the (frames x points) arrays
        sl = slice(start, start + chunk)
        vx = pts[None, :, 0] - ox[sl, None]
        vy = pts[None, :, 1] - oy[sl, None]
        hx, hy = np.cos(heading[sl])[:, None], np.sin(heading[sl])[:, None]
        off_axis = np.abs(np.arctan2(hx * vy - hy * vx, hx * vx + hy * vy))
        visible[sl] = (off_axis <= half_span).any(axis=1) | ellipse.contains(ox[sl], oy[sl])

    out = pd.Series(visible, index=df.index, dtype='boolean')
    out[np.isnan(heading)] = pd.NA
    return out


def add_visual_columns(df: pd.DataFrame, stimuli: dict[int, StimulusEllipse], span_deg: float = 240,
                       origin_fraction: float = 2 / 3, stim_on: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add head_direction plus, per stimulus (keyed by the flip_state that
    displays it), fs<k>_on and fs<k>_in_fov. Returns a copy.

    stim_on is detect_stimulus_on's output, indexed by video frame to match
    df's index. fs<k>_in_fov is True only while the stimulus is actually
    on screen *and* geometrically inside the FOV. Without stim_on, fs<k>_on
    is <NA> throughout, and so is fs<k>_in_fov wherever it's geometrically
    in view (visibility can't be confirmed yet).
    """
    df = df.copy()
    df['head_direction'] = head_direction(df)
    for flip_state, ellipse in stimuli.items():
        col = f'fs{flip_state}_on'
        if stim_on is None:
            on = pd.Series(pd.NA, index=df.index, dtype='boolean')
        else:
            on = stim_on[col].reindex(df.index).astype('boolean')
        df[col] = on
        # Kleene logic: False & <NA> is False, True & <NA> is <NA>
        df[f'fs{flip_state}_in_fov'] = stimulus_in_fov(df, ellipse, span_deg, origin_fraction) & on
    return df


def first_encounters(df: pd.DataFrame, stimuli: dict[int, StimulusEllipse],
                     trial_col: str = 'trial_number', flip_col: str = 'flip_state',
                     iti_col: str = 'iti') -> pd.DataFrame:
    """One row per trial whose flip_state displays a stimulus, over the
    trial's non-ITI frames (df index labels). Expects add_visual_columns to
    have run with detection results.

    onset_frame: first frame the trial's stimulus is detected on screen.
    encounter_frame: first frame it's on screen *and* in the FOV.
    continued: the stimulus was already on at the trial's first frame, i.e.
        carried over from a previous same-flip_state trial without
        switching off - no visual onset on this trial.
    already_visible: in the FOV at onset_frame, so the 'encounter' is the
        stimulus appearing in view, not the animal turning toward it.
    """
    columns = [trial_col, flip_col, 'onset_frame', 'encounter_frame', 'continued', 'already_visible']
    rows = []
    stim_frames = df[~df[iti_col].astype(bool) & df[flip_col].isin(list(stimuli))]
    for trial_number, trial in stim_frames.groupby(trial_col, sort=True):
        flip_state = int(trial[flip_col].iloc[0])
        on = trial[f'fs{flip_state}_on'].fillna(False).to_numpy(dtype=bool)
        in_fov = trial[f'fs{flip_state}_in_fov'].fillna(False).to_numpy(dtype=bool)
        on_hits, fov_hits = np.flatnonzero(on), np.flatnonzero(in_fov)
        rows.append({
            trial_col: int(trial_number),
            flip_col: flip_state,
            'onset_frame': trial.index[on_hits[0]] if len(on_hits) else None,
            'encounter_frame': trial.index[fov_hits[0]] if len(fov_hits) else None,
            'continued': bool(on[0]),
            'already_visible': bool(len(on_hits) and in_fov[on_hits[0]]),
        })
    return pd.DataFrame(rows, columns=columns)


# ----- on-screen stimulus detection ---------------------------------------
# The display lags the Bonsai events by a few frames (~3 at 30 fps) at both
# onset and offset, so whether a stimulus is actually on screen is read off
# the video itself rather than inferred from flip_state/iti.
#
# Plain mean brightness inside the ellipse can't tell "stimulus on" from "dark
# mouse in front of the monitor" (both darken it by the same amount). So
# instead, per stimulus:
#   pass 1: per-frame mean luma, plus the ellipse's pixels from every
#           `stride`th frame. A two-class (isodata) threshold on the means
#           splits on/off; frames tightly clustered around each class's
#           median (i.e. unoccluded) give median on/off template images.
#   pass 2: each pixel whose on/off templates differ by > sens_diff votes for
#           whichever template it matches to within `tol`. Pixels matching
#           neither - typically the animal's fur - abstain. A frame is on if
#           most votes say so; if fewer than min_valid of the pixels vote,
#           the frame is unknown and takes the previous frame's state.

def _ellipse_rois(stimuli: dict[int, StimulusEllipse], height: int, width: int, erode_px: int = 3):
    """{flip_state: (row slice, col slice, bool mask within that box)}."""
    rois = {}
    for flip_state, ellipse in stimuli.items():
        pts = ellipse.perimeter(120).round().astype(np.int32)
        x, y, w, h = cv2.boundingRect(pts)
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, width), min(y + h, height)
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(mask, [pts - (x0, y0)], 1)
        if erode_px:  # stay clear of the blurry rim
            mask = cv2.erode(mask, np.ones((2 * erode_px + 1,) * 2, np.uint8))
        rois[flip_state] = (slice(y0, y1), slice(x0, x1), mask.astype(bool))
    return rois


def _iter_luma(video_path):
    """Yield each frame's luma (Y) plane as a 2-D uint8 array. Reading Y
    straight from the decoder (PyAV) skips the YUV->BGR conversion that
    makes cv2.VideoCapture.read ~15x slower here."""
    container = av.open(str(video_path))
    try:
        stream = container.streams.video[0]
        stream.thread_type = 'AUTO'
        for frame in container.decode(stream):
            plane = frame.planes[0]
            yield np.frombuffer(plane, np.uint8).reshape(frame.height, plane.line_size)[:, :frame.width]
    finally:
        container.close()


def _isodata_threshold(values: np.ndarray) -> float:
    t = float(values.mean())
    for _ in range(100):
        lo, hi = values[values < t], values[values >= t]
        if not len(lo) or not len(hi):
            break
        new_t = (lo.mean() + hi.mean()) / 2
        if abs(new_t - t) < 1e-3:
            break
        t = new_t
    return t


def detect_stimulus_on(video_path, stimuli: dict[int, StimulusEllipse], stride: int = 20,
                       sens_diff: float = 15, tol: float = 12, min_valid: float = 0.3,
                       min_exemplars: int = 20, progress=None) -> pd.DataFrame:
    """Per video frame, whether each stimulus is actually on screen.

    Returns a DataFrame indexed by video frame (0-based) with, per stimulus,
    fs<k>_on (bool; unknown frames filled from the previous known frame),
    fs<k>_on_votes (fraction of voting pixels that say 'on', NaN if
    unknown) and fs<k>_valid (fraction of sensitive pixels that voted).
    progress, if given, is called as progress(done, total) during decoding.
    Raises ValueError if a stimulus never clearly appears (or never clearly
    disappears) - no usable on/off templates.
    """
    container = av.open(str(video_path))
    stream = container.streams.video[0]
    height, width, n_total = stream.height, stream.width, stream.frames
    container.close()
    rois = _ellipse_rois(stimuli, height, width)
    total = 2 * n_total if n_total else 0

    # pass 1: means + strided exemplar pixels
    means = {k: [] for k in rois}
    samples = {k: [] for k in rois}
    n_frames = 0
    for i, luma in enumerate(_iter_luma(video_path)):
        for k, (rows, cols, mask) in rois.items():
            roi = luma[rows, cols]
            means[k].append(cv2.mean(roi, mask=mask.view(np.uint8))[0])
            if i % stride == 0:
                samples[k].append(roi[mask].copy())
        n_frames = i + 1
        if progress and i % 500 == 0:
            progress(i, total)

    templates = {}
    for k, (_rows, _cols, mask) in rois.items():
        frame_means = np.asarray(means[k])
        sample_px = np.asarray(samples[k], np.float32)
        sample_means = frame_means[::stride][:len(sample_px)]
        threshold = _isodata_threshold(frame_means)
        dark, bright = sample_means[sample_means < threshold], sample_means[sample_means >= threshold]
        if len(dark) < min_exemplars or len(bright) < min_exemplars:
            raise ValueError(f"stimulus fs{k}: no clear on/off split in {video_path}")
        on_ex = sample_px[np.abs(sample_means - np.median(dark)) < 3]
        off_ex = sample_px[np.abs(sample_means - np.median(bright)) < 3]
        if len(on_ex) < min_exemplars or len(off_ex) < min_exemplars:
            raise ValueError(f"stimulus fs{k}: too few clean on/off exemplars in {video_path}")
        on_t, off_t = np.median(on_ex, axis=0), np.median(off_ex, axis=0)
        sensitive = np.abs(off_t - on_t) > sens_diff
        if not sensitive.any():
            raise ValueError(f"stimulus fs{k}: on/off templates don't differ in {video_path}")
        sens_mask = np.zeros(mask.shape, bool)
        sens_mask[mask] = sensitive
        templates[k] = (sens_mask, on_t[sensitive], off_t[sensitive])

    # pass 2: per-pixel template votes
    votes = {k: np.empty((n_frames, 3), np.int64) for k in rois}
    for i, luma in enumerate(_iter_luma(video_path)):
        if i >= n_frames:
            break
        for k, (rows, cols, _mask) in rois.items():
            sens_mask, on_t, off_t = templates[k]
            px = luma[rows, cols][sens_mask].astype(np.float32)
            d_on, d_off = np.abs(px - on_t), np.abs(px - off_t)
            votes[k][i] = (np.count_nonzero((d_on < tol) & (d_on < d_off)),
                           np.count_nonzero((d_off < tol) & (d_off <= d_on)),
                           len(px))
        if progress and i % 500 == 0:
            progress(n_frames + i, total)

    out = pd.DataFrame(index=pd.RangeIndex(n_frames, name='frame'))
    for k, v in votes.items():
        n_on, n_off, n_px = v.T
        valid = (n_on + n_off) / n_px
        known = valid >= min_valid
        on_votes = np.where(known, n_on / np.maximum(n_on + n_off, 1), np.nan)
        on = pd.Series(np.where(known, on_votes > 0.5, np.nan), index=out.index)
        out[f'fs{k}_on'] = on.ffill().bfill().fillna(0).astype(bool)
        out[f'fs{k}_on_votes'] = on_votes
        out[f'fs{k}_valid'] = valid
    return out


# ----- per-session processing (6a_sync_vision_stimuli.ipynb) ---------------

# Columns written to vision_events.csv, in order. Per frame (one row per
# video frame, frame_idx = 0-based video frame, the same index events.csv's
# frame_idx uses):
#   head_direction       centroid -> nose heading (radians, image coords)
#   fs<k>_on             stimulus k detected on screen (from the video)
#   fs<k>_in_fov         on screen AND inside the FOV (<NA> if untracked)
#   fs<k>_on_votes/valid detector QC: 'on' vote fraction / voting-pixel fraction
# Event markers - True on a single frame per stimulus trial:
#   stim_onset           the trial's stimulus appears on screen
#   stim_continued       instead of stim_onset, when the stimulus was carried
#                        over from the previous trial (already on at the
#                        trial's first frame - no visual onset)
#   stim_encounter       first frame the trial's stimulus is on screen and
#                        in the FOV (== the onset/continued frame when it
#                        was already in view then)
EVENT_COLUMNS = ['stim_onset', 'stim_continued', 'stim_encounter']


def stimuli_from_params(params: dict) -> dict[int, StimulusEllipse]:
    """{flip_state: (cx, cy, width, height, angle_deg)} -> StimulusEllipses."""
    return {int(k): StimulusEllipse(*v) for k, v in params.items()}


def find_session_files(bonsai_dir: Path, events_dir: Path):
    """(video, video_timestamp, events.csv) paths, matching cbm-viewer's
    session discovery: exactly one *.avi and *_video_timestamp.csv in the
    bonsai session dir, and events.csv in the events session dir."""
    avi = list(bonsai_dir.glob('*.avi'))
    vts = list(bonsai_dir.glob('*_video_timestamp.csv'))
    events = events_dir / 'events.csv'
    if len(avi) != 1 or len(vts) != 1 or not events.exists():
        raise FileNotFoundError(f"{bonsai_dir}: need exactly one .avi and *_video_timestamp.csv, "
                                f"plus {events}")
    return avi[0], vts[0], events


def load_session_frames(events_path: Path, video_timestamp_path: Path) -> pd.DataFrame:
    """events.csv on the video's frame grid, exactly as cbm-viewer loads it:
    one row per video frame (count = lines in the video-timestamp file),
    indexed by frame_idx, with any missing (leading) frames filled from the
    nearest event row."""
    with open(video_timestamp_path) as f:
        n_frames = sum(1 for _ in f)
    events = pd.read_csv(events_path).set_index('frame_idx')
    return events.reindex(range(n_frames), method='nearest')


def build_vision_events(frames: pd.DataFrame, stim_on: pd.DataFrame, stimuli: dict[int, StimulusEllipse],
                        span_deg: float = 240, origin_fraction: float = 2 / 3) -> pd.DataFrame:
    """The vision_events.csv table for one session (see EVENT_COLUMNS above)."""
    df = add_visual_columns(frames, stimuli, span_deg, origin_fraction, stim_on=stim_on)
    out = pd.DataFrame(index=df.index)
    out.index.name = 'frame_idx'
    out['trial_number'] = df['trial_number']
    out['flip_state'] = df['flip_state']
    out['head_direction'] = df['head_direction']
    for k in stimuli:
        out[f'fs{k}_on'] = df[f'fs{k}_on']
        out[f'fs{k}_in_fov'] = df[f'fs{k}_in_fov']
    for col in EVENT_COLUMNS:
        out[col] = False
    for enc in first_encounters(df, stimuli).itertuples():
        if not pd.isna(enc.onset_frame):
            out.loc[enc.onset_frame, 'stim_continued' if enc.continued else 'stim_onset'] = True
        if not pd.isna(enc.encounter_frame):
            out.loc[enc.encounter_frame, 'stim_encounter'] = True
    for k in stimuli:
        out[f'fs{k}_on_votes'] = stim_on[f'fs{k}_on_votes'].reindex(out.index)
        out[f'fs{k}_valid'] = stim_on[f'fs{k}_valid'].reindex(out.index)
    return out


def detection_qc(frames: pd.DataFrame, stim_on: pd.DataFrame, stimuli, max_lag: int = 8) -> dict:
    """Agreement between detected on-screen state and the protocol model
    (stimulus k shown during flip_state == k, lagged by a few frames), at the
    best-fitting lag. A session whose display tracks the protocol should
    agree on >99.9% of frames at a lag of ~3 frames."""
    qc = {}
    fs = frames['flip_state'].to_numpy()
    for k in stimuli:
        detected = stim_on[f'fs{k}_on'].reindex(frames.index).to_numpy(dtype=bool)
        expected = fs == k
        best = max(range(max_lag + 1),
                   key=lambda lag: np.mean(detected[lag:] == expected[:len(expected) - lag]))
        qc[f'fs{k}_lag'] = best
        qc[f'fs{k}_agree'] = float(np.mean(detected[best:] == expected[:len(expected) - best]))
        qc[f'fs{k}_unknown'] = int(np.sum(stim_on[f'fs{k}_valid'].to_numpy() < 0.3))
    return qc


def process_session(animal: str, session: str, bonsai_dir, events_dir, stimulus_params: dict,
                    span_deg: float = 240, origin_fraction: float = 2 / 3,
                    out_name: str = 'vision_events.csv', overwrite: bool = False) -> dict:
    """Detect, compute and write <events_dir>/<out_name> for one session.
    Returns a summary row (QC + trial counts, or 'error'). Top-level and
    picklable so the notebook can run sessions in a process pool."""
    import time
    bonsai_dir, events_dir = Path(bonsai_dir), Path(events_dir)
    out_path = events_dir / out_name
    row = {'animal': animal, 'session': session, 'out_path': str(out_path)}
    if out_path.exists() and not overwrite:
        row['status'] = 'skipped (exists)'
        return row
    t0 = time.perf_counter()
    try:
        stimuli = stimuli_from_params(stimulus_params)
        video, vts, events = find_session_files(bonsai_dir, events_dir)
        frames = load_session_frames(events, vts)
        stim_on = detect_stimulus_on(video, stimuli)
        if len(stim_on) != len(frames):
            row['frame_count_mismatch'] = f"video {len(stim_on)} vs timestamps {len(frames)}"
        table = build_vision_events(frames, stim_on, stimuli, span_deg, origin_fraction)
        table.to_csv(out_path)

        stim_trials = (table['stim_onset'] | table['stim_continued']).sum()
        row.update(detection_qc(frames, stim_on, stimuli))
        row.update(n_frames=len(table), n_onset=int(table['stim_onset'].sum()),
                   n_continued=int(table['stim_continued'].sum()),
                   n_encounter=int(table['stim_encounter'].sum()), n_stim_trials=int(stim_trials),
                   status='ok')
    except Exception as e:
        row['status'] = f"error: {type(e).__name__}: {e}"
    row['seconds'] = round(time.perf_counter() - t0, 1)
    return row


def read_vision_events(path) -> pd.DataFrame:
    """Load a vision_events.csv with its nullable-boolean columns restored
    (fs<k>_in_fov is <NA> where the head direction is undefined)."""
    df = pd.read_csv(path, index_col='frame_idx')
    for col in df.columns:
        if col.endswith('_on') or col.endswith('_in_fov') or col in EVENT_COLUMNS:
            df[col] = df[col].astype('boolean')
    return df
