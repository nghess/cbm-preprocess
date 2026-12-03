# cbm-preprocess

(Renamed from `clickbait-preprocess` on Dec 3, 2026; the GitHub repo was renamed too, and the old URL redirects.)

Preprocessing pipeline for the Smear Lab "clickbait" / `cbm-*` behavioral electrophysiology experiments (`cbm-odor`, `cbm-vision`, `cbm-multisensory`, and the older `clickbait-odor-alpha`). It takes raw Open Ephys recordings, Bonsai event logs and behavior video, and produces spike-sorted units, pose tracking, and per-frame `events.csv` files aligned to ephys time.

## Data layout

Each notebook starts by setting `root_path`, `experiment` and `session_type`. Paths are found by searching recursively under `<root>/<experiment>/`, and mouse/session IDs are read from the directory structure:

```
<root>/<experiment>/
├── open-ephys/<mouse>/<session>/.../continuous.dat, sync_messages.txt   # raw ephys
├── bonsai/<mouse>/<session>/                                            # video (.avi), eventsA/eventsB csvs, SLEAP output
├── preprocessed/<mouse>/<session>/                                      # output of step 1
├── {ob,hc}-ks/<mouse>/<session>/                                        # Kilosort4 results (step 2)
├── events_temp/<mouse>/<session>/events.csv                              # output of step 5
└── events/<mouse>/<session>/events.csv, vision_events.csv               # aligned outputs of steps 6–6a
```

## Pipeline

Run the steps in order. Step 3 runs on Talapas. The others are notebooks, and each one loops over every session it finds.

| Step | File | What it does | Main outputs |
|---|---|---|---|
| 1 | `1_process_ephys.ipynb` | Reads the 40-channel `continuous.dat` (32 tetrode channels + ADC). Bandpass filters (300–6000 Hz) and applies median common-average referencing per region (ch 1–16 hippocampus, ch 17–32 olfactory bulb). Also extracts LFP, sniff, camera TTL, ITI state and reward state. | `hc_mua.bin`, `ob_mua.bin`, `lfp.npy`, `sniff.npy`, `ttl_signal.npy`, `ttl_times.npy`, `iti_state.npy`, `reward_state.npy` |
| 1 (alt) | `1_process_ephys_rew_iti_only.ipynb` | Variant that only re-extracts the reward/ITI state channels | `reward_state.npy`, `iti_state.npy` |
| 2 | `2_kilosort4_batch.ipynb` | Kilosort4 spike sorting of both regions' `*_mua.bin`, matching `bash-scripts/kilosort_multiregion.sh`. Skips sessions that are already sorted unless `overwrite = True`, which also replaces phy curation. | `{ob,hc}-ks/<mouse>/<session>/` |
| 3 | `bash-scripts/sleap_batch.sh` (Talapas) | SLEAP (`sleap-nn track`) pose inference and CSV export for every `.avi`, with every tracking gap interpolated. All tracking runs on Talapas and is finished before it is merged into `events.csv`. | `<stem>.predictions.slp`, `<stem>.slp.csv` beside each video |
| 4 | `4_get_slp.ipynb` | Final check of the finished SLEAP CSVs. Fills any NaN gaps (normally none) and updates `events.csv` for any session it changes. | Only writes if it finds gaps |
| 5 | `5_process_events.ipynb` | Merges the Bonsai event streams (pokes, water, reward state, ITI, click, flip state, centroid, ...) into one frame-indexed table and joins the SLEAP keypoints. Sets `bonsai_ts`; `timestamp_ms` is left empty for step 6. | `events_temp/<mouse>/<session>/events.csv` |
| 6 | `6_sync_events_and_ephys.ipynb` | Aligns Bonsai time to Open Ephys time with `align_session` (`cbm/alignment.py`). It fits a robust affine model (Theil-Sen offset + drift, with iterative outlier rejection) to matched reward/ITI transitions across the whole session, fills in `timestamp_ms`, flags sessions that fail QC thresholds, and writes diagnostic plots. | `events/<mouse>/<session>/events.csv`, `qc_plots/alignment/` |
| 6a | `6a_sync_vision_stimuli.ipynb` | `cbm-vision` / `cbm-multisensory` only. Detects from the video when each visual stimulus is on screen, computes head direction and a 240° field of view from the SLEAP keypoints, and marks stimulus onsets and the first frame the animal encounters each stimulus. Code is in `cbm/vision.py`. | `events/<mouse>/<session>/vision_events.csv` |

`vision_events.csv` has one row per frame, keyed by `frame_idx`. Join it to `events.csv` to get `timestamp_ms`. The column definitions are in the first cell of `6a_sync_vision_stimuli.ipynb`.

## HPC batch scripts (Talapas)

`bash-scripts/` contains SLURM versions of the heavy steps. Each script submits itself: run it once from a login node and it builds a manifest of input files, then resubmits as a job array with one task per file. Pass `--dry-run` to print the plan without submitting.

| Script | Equivalent step |
|---|---|
| `preprocess_multiregion.sh` → `python-scripts/preprocess_multi_region.py` | 1 (CPU) |
| `kilosort_multiregion.sh` → `python-scripts/kilosort4_batch_multi_region.py` | 2 (GPU; region inferred from filename; writes `{ob,hc}_ks/`) |
| `sleap_batch.sh` | 3 (inference and CSV export; the only SLEAP pipeline) |
| `centroid_batch.sh`, `centroid_extract.sh` | OpenCV threshold-based centroid extraction → `<video>_centroid.csv` |

```bash
bash bash-scripts/preprocess_multiregion.sh --data /scratch/smearlab/cbm-vision --dry-run
bash bash-scripts/preprocess_multiregion.sh --data /scratch/smearlab/cbm-vision
```

Conda paths, resource requests and concurrency limits are set in the `CONFIGURATION` block at the top of each script. Logs are written to `logs/`, `ks_logs/` and `pp_logs/`.

## Shared code

Shared functions live in the `cbm/` package. Import from the module you need, for example `from cbm.paths import get_file_paths`.

| Module | Contents |
|---|---|
| `cbm.paths` | Path discovery and filtering (`get_file_paths`, `filter_paths`, `get_ids_from_path`) |
| `cbm.ephys` | Ephys loading, outlier clipping and TTL handling |
| `cbm.alignment` | Timestamp conversion and Bonsai-to-Open Ephys alignment (`load_reward_iti_bool`, `align_session`, `plot_alignment_overlay`) |
| `cbm.events` | Bonsai event merging (`process_events`) and speed, direction and drinking columns |
| `cbm.sorting` | Kilosort4 wrapper (`kilosort`). The only module that imports `torch` and `kilosort` |
| `cbm.vision` | Head direction, field of view and stimulus detection for step 6a |

Install the package once in each conda env that runs these notebooks (on the workstation, `sldata` and `kilosort4`). It's an editable install, so code changes apply immediately:

```bash
python -m pip install --no-deps --no-build-isolation -e .
```

`probe-maps/` contains the Kilosort probe geometry JSONs and `make_probe.ipynb`, which generates them.

`bash-scripts/python-scripts/batch_utils.py` is a separate, self-contained copy for the Talapas jobs, which don't need `cbm` installed. Its `kilosort()` matches `cbm.sorting.kilosort`, so change them together.

## Tools

`tools/` contains one-off maintenance tools:

- `file_mover.ipynb` copies or moves outputs between drives and directory trees.
- `file_cleanup.ipynb` finds and deletes stray files and record-node directories. **It deletes files**, so check the printed paths before running the delete cells.
- `tsv2csv.ipynb` converts Kilosort `cluster_info.tsv` files to CSV.
- `fix_trial_counts.py` regenerates `*_trialsFixed.csv`, recomputing trial numbers from ITI transitions because the raw `eventsA.csv` undercounts trials.
- `update_sleap_columns.py` replaces the SLEAP columns in existing `events.csv` files after re-tracking, leaving all other columns alone. Run it from the repo root: `python tools/update_sleap_columns.py e:/cbm-odor --dry-run`.

## Exploratory notebooks (`exploratory/`)

These are work in progress and not part of the main pipeline.

- `x_pca_axes.ipynb` extracts each frame's body principal axes from the thresholded mouse contour.
- `x_sam3_segment.ipynb` segments the mouse with a SAM 3 text prompt. It replaces an earlier EdgeTAM attempt.

## Environment

Python 3 with `numpy`, `scipy`, `pandas`, `matplotlib`, `opencv-python`, `kilosort` (v4) and `torch`. SLEAP tracking runs on Talapas with `sleap-nn` and `sleap-io`. On the workstation this runs in the `sldata` conda env. On Windows, set `KMP_DUPLICATE_LIB_OK=TRUE` if PyTorch and OpenCV hit an OpenMP conflict.
