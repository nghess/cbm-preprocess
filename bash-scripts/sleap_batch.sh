#!/bin/bash
# =============================================================================
# sleap_batch_infer.sh
#
# Batch single-instance SLEAP inference (sleap-nn, installed globally via
# `uv tool install`) over a directory tree of .avi files on Talapas T2.
#
# Self-submitting: run once from a login node with no arguments and it will
# (1) build a manifest of .avi files, then (2) resubmit itself as a SLURM job
# array with one task per video, throttled to MAX_CONCURRENT at a time.
#
#   Usage:
#     bash sleap_batch.sh --data /path/to/videos --dry-run   # build manifest, print plan, exit
#     bash sleap_batch.sh --data /path/to/videos             # build manifest + submit array
#
#     bash sleap_batch.sh --model /path/to/model --data /path/to/videos
#     bash sleap_batch.sh -m /path/to/model -d /path/to/videos --dry-run
#
#   Options:
#     -d, --data DIR     root searched recursively for .avi (required;
#                        -v/--videos is accepted as an alias)
#     -m, --model DIR    trained model directory   (default: MODEL_DIR)
#         --overwrite [true|false]
#                        re-run inference and rebuild CSVs even if outputs
#                        exist; bare flag = true (default: OVERWRITE and
#                        OVERWRITE_CSV)
#         --dry-run      build manifest, print plan, exit
#     -h, --help         show this help
#
#   Monitor:
#     squeue -u $USER
#     sacct -j <ARRAY_JOB_ID> --format=JobID,State,Elapsed,MaxRSS,ExitCode
#     tail -f logs/sleap_<ARRAY_JOB_ID>_0.out
#
#   Cancel:
#     scancel <ARRAY_JOB_ID>
# =============================================================================

# --- NO #SBATCH HEADER, ON PURPOSE -------------------------------------------
# Every resource is passed on the sbatch command line by the dispatcher below.
#
# A header here would be actively harmful: command-line flags override script
# directives only where the two conflict, so a directive the dispatcher does
# not happen to repeat survives into the job. A leftover "#SBATCH --gpus=1" and
# "#SBATCH --constraint=gpu-10gb" is what makes a CSV-only run -- which asks
# for no GPU at all -- fail on the CPU partition with:
#
#     sbatch: error: Batch job submission failed:
#             Requested node configuration is not available
#
# Edit the resource variables in the CONFIGURATION block instead.

set -euo pipefail

# =============================================================================
# CONFIGURATION -- edit this block only
# =============================================================================

# Root directory searched recursively for .avi files, at any depth. One .avi
# per session subdirectory is the expected layout, but nothing depends on that.
# Required: set with -d/--data on the command line.
VIDEO_ROOT=""

# Optional grep -E pattern; any manifest path matching it is dropped. Useful
# for skipping calibration clips, a scratch folder, one bad session, etc.
# Leave empty to keep everything found under VIDEO_ROOT.
EXCLUDE_PATTERN=""

# Trained single-instance model directory (contains best.ckpt and
# training_config.yaml).
MODEL_DIR="/projects/smearlab/shared/sleap-models/cbm-sparse/models/n=1057"

# Where `uv tool install` put the sleap-nn launcher. Compute nodes run
# non-interactive shells that never source ~/.bashrc, so PATH must be set
# explicitly here even though it works fine when you type it by hand.
UV_TOOL_BIN="$HOME/.local/bin"

# Inference subcommand:
#   "predict" -- sleap-nn >= 0.3.0 (predict is now the pose-inference command)
#   "track"   -- sleap-nn <= 0.2.x, still accepted as a legacy alias in 0.3.x
INFER_CMD="predict"

# --- SLURM resources ---------------------------------------------------------
# These are passed on the sbatch COMMAND LINE by the dispatcher, not left to a
# #SBATCH header. Slurm's precedence is: command line > environment variables >
# script directives. An inherited SLURM_MEM_PER_NODE (e.g. from submitting
# inside an interactive session) silently outranks "#SBATCH --mem=32G" and you
# get that session's memory instead. Command-line flags outrank everything.
ACCOUNT="smearlab"
PARTITION="gpu"                # gpu = 1 day max; gpulong = 14 day max
CONSTRAINT="gpu-10gb"          # MiG slice size; inference is not GPU-mem bound
CPUS=4
MEM="96G"                      # CPU RAM. sleap-nn 0.3.x accumulates predictions
                               # in memory and writes once at the end, so peak
                               # RSS scales with video length. A ~28 GB peak was
                               # observed OOM-killing tasks at 32G.
WALLTIME="0-08:00:00"          # per-video wall clock, not total

# Job array behaviour.
MAX_CONCURRENT=16      # max array tasks running at once
OVERWRITE=0            # 1 = re-run videos that already have a .predictions.slp
OVERWRITE_CSV=0        # 1 = rebuild CSVs that already exist
BATCH_SIZE=2          # frames per forward pass; raise if the 10 GB slice allows

# --- CSV export --------------------------------------------------------------
# 1 = write <video_stem><CSV_SUFFIX> beside each .slp. Columns are frame_idx
# then <node>_x, <node>_y per skeleton node, with missing frames linearly
# interpolated and edge-clamped (same result as .interpolate().ffill().bfill()).
EXPORT_CSV=1
CSV_SUFFIX=".slp.csv"

# Resources used when a run has NO inference left to do -- CSV export is pure
# numpy and needs neither a GPU nor much RAM. The dispatcher switches to these
# automatically, so a "just make the CSVs" pass does not sit in the GPU queue.
# Verify the partition name against: sinfo -o "%P"
CPU_PARTITION="compute"
CPU_MEM="16G"
CPU_WALLTIME="0-01:00:00"

# As of 0.3.0 predictions are NOT embedded by default -- the .slp references
# the source video by path rather than carrying its own frames. Set to 1 to
# add `--embed true` and get self-contained output instead (much larger files,
# but portable off the cluster). See the note at the bottom of this script.
EMBED_OUTPUT=0

# Python interpreter inside the uv tool venv, used only for the post-inference
# sanity check below. Confirm the location with: uv tool dir
SLEAP_NN_PYTHON="$HOME/.local/share/uv/tools/sleap-nn/bin/python"

# Optional extra flags, one token per array element, e.g.
#   EXTRA_ARGS=( --peak_threshold 0.15 )
EXTRA_ARGS=()

# =============================================================================
# DISPATCHER -- runs on the login node when SLURM_ARRAY_TASK_ID is unset
# =============================================================================

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then

  # --- Command-line arguments (override the CONFIGURATION defaults) ------------
  DRY_RUN=0
  while (( $# )); do
    case "$1" in
      -m|--model)    MODEL_DIR="${2:?$1 requires a directory}"; shift 2 ;;
      --model=*)     MODEL_DIR="${1#*=}"; shift ;;
      -d|--data|-v|--videos)
                     VIDEO_ROOT="${2:?$1 requires a directory}"; shift 2 ;;
      --data=*|--videos=*)
                     VIDEO_ROOT="${1#*=}"; shift ;;
      --overwrite|--overwrite=*)
        # Bare flag = true; also accepts "--overwrite false" / "--overwrite=false".
        # Sets both OVERWRITE and OVERWRITE_CSV so a re-run never leaves a CSV
        # that was built from the old predictions.
        if [[ "$1" == *=* ]]; then val="${1#*=}"; shift
        elif [[ "${2:-}" =~ ^(true|false|1|0)$ ]]; then val="$2"; shift 2
        else val=true; shift; fi
        case "${val,,}" in
          true|1)  OVERWRITE=1; OVERWRITE_CSV=1 ;;
          false|0) OVERWRITE=0; OVERWRITE_CSV=0 ;;
          *)       echo "ERROR: --overwrite expects true or false, got: $val" >&2; exit 1 ;;
        esac ;;
      --dry-run)     DRY_RUN=1; shift ;;
      -h|--help)    sed -n '2,/^# =====*$/p' "$0" | sed 's/^# \{0,1\}//' | head -n -1; exit 0 ;;
      *)             echo "ERROR: unknown argument: $1 (try --help)" >&2; exit 1 ;;
    esac
  done

  if [[ -z "$VIDEO_ROOT" ]]; then
    echo "ERROR: no data directory given. There is no built-in default, so pass the" >&2
    echo "       directory to search (recursively) for .avi files with -d/--data, e.g." >&2
    echo "         bash $(basename "$0") --data /scratch/smearlab/cbm-odor --dry-run" >&2
    exit 1
  fi

  # Make both absolute now: the script cd's before submitting, and the worker
  # tasks receive MODEL_DIR through the environment.
  [[ -d "$MODEL_DIR" ]]  && MODEL_DIR="$(readlink -f "$MODEL_DIR")"
  [[ -d "$VIDEO_ROOT" ]] && VIDEO_ROOT="$(readlink -f "$VIDEO_ROOT")"

  SCRIPT_PATH="$(readlink -f "$0")"
  SCRIPT_DIR="$(dirname "$SCRIPT_PATH")"
  mkdir -p "$SCRIPT_DIR/logs" "$SCRIPT_DIR/manifests"

  MANIFEST="$SCRIPT_DIR/manifests/videos_$(date +%Y%m%d_%H%M%S).txt"

  # Preflight: fail here rather than after waiting in the queue.
  [[ -x "$UV_TOOL_BIN/sleap-nn" ]] || {
    echo "ERROR: sleap-nn launcher not found at $UV_TOOL_BIN/sleap-nn" >&2
    echo "       Check with: uv tool dir; ls \$(uv tool dir)/../bin" >&2
    exit 1
  }
  [[ -d "$MODEL_DIR" ]]  || { echo "ERROR: MODEL_DIR not found: $MODEL_DIR" >&2; exit 1; }
  [[ -d "$VIDEO_ROOT" ]] || { echo "ERROR: VIDEO_ROOT not found: $VIDEO_ROOT" >&2; exit 1; }

  # Recursive discovery. -L follows symlinked session directories; drop it if
  # you have symlink loops. Sorted so array index -> video is stable.
  if [[ -n "$EXCLUDE_PATTERN" ]]; then
    find -L "$VIDEO_ROOT" -type f -name '*.avi' | { grep -Ev "$EXCLUDE_PATTERN" || true; } | sort > "$MANIFEST"
  else
    find -L "$VIDEO_ROOT" -type f -name '*.avi' | sort > "$MANIFEST"
  fi
  N=$(wc -l < "$MANIFEST")
  (( N > 0 )) || { echo "ERROR: no .avi files under $VIDEO_ROOT" >&2; exit 1; }

  # Sanity check: two .avi files in one directory would produce two outputs in
  # the same place, which is fine, but two identically-named files in different
  # directories are worth knowing about before you go looking for the results.
  DUPES=$(awk -F/ '{print $NF}' "$MANIFEST" | sort | uniq -d || true)
  if [[ -n "$DUPES" ]]; then
    echo "NOTE: repeated filenames across directories (outputs stay beside each source):"
    echo "$DUPES" | sed 's/^/         /'
  fi

  # Count the two kinds of work separately. The array still spans all N; tasks
  # with nothing to do exit within a couple of seconds.
  TODO_INFER=0
  TODO_CSV=0
  while IFS= read -r v; do
    slp="${v%.avi}.predictions.slp"
    csv="${v%.avi}${CSV_SUFFIX}"
    [[ -s "$slp" && "$OVERWRITE" != "1" ]] || TODO_INFER=$((TODO_INFER + 1))
    if [[ "$EXPORT_CSV" == "1" ]]; then
      [[ -s "$csv" && "$OVERWRITE_CSV" != "1" ]] || TODO_CSV=$((TODO_CSV + 1))
    fi
  done < "$MANIFEST"

  # A pass with no inference left needs no GPU. Switch to the CPU partition so
  # a CSV-only run does not queue behind GPU work it will never use.
  if (( TODO_INFER == 0 )); then
    GPU_NEEDED=0
    RUN_PARTITION="$CPU_PARTITION"
    RUN_MEM="$CPU_MEM"
    RUN_WALLTIME="$CPU_WALLTIME"
    RUN_MODE="csv-only (no GPU requested)"
  else
    GPU_NEEDED=1
    RUN_PARTITION="$PARTITION"
    RUN_MEM="$MEM"
    RUN_WALLTIME="$WALLTIME"
    RUN_MODE="inference + csv"
  fi

  echo "Manifest : $MANIFEST"
  echo "Videos   : $N total"
  echo "Inference: $TODO_INFER to run (OVERWRITE=$OVERWRITE)"
  echo "CSV      : $TODO_CSV to write (EXPORT_CSV=$EXPORT_CSV, OVERWRITE_CSV=$OVERWRITE_CSV)"
  echo "Mode     : $RUN_MODE"
  echo "Videos   : root $VIDEO_ROOT"
  echo "Model    : $MODEL_DIR"
  echo "Command : sleap-nn $INFER_CMD  ($("$UV_TOOL_BIN/sleap-nn" --version 2>&1 | head -1))"
  echo "Resources: $RUN_PARTITION, ${CPUS} cpus, $RUN_MEM, $RUN_WALLTIME"
  echo "Array    : 0-$((N - 1))%${MAX_CONCURRENT}"

  if (( TODO_INFER == 0 && TODO_CSV == 0 )); then
    echo
    echo "Nothing to do -- every video already has its outputs."
    exit 0
  fi

  if (( DRY_RUN )); then
    echo
    echo "Discovered videos (index, what each task would do):"
    i=0
    while IFS= read -r v; do
      slp="${v%.avi}.predictions.slp"
      csv="${v%.avi}${CSV_SUFFIX}"
      want=()
      [[ -s "$slp" && "$OVERWRITE" != "1" ]] || want+=("infer")
      if [[ "$EXPORT_CSV" == "1" ]]; then
        [[ -s "$csv" && "$OVERWRITE_CSV" != "1" ]] || want+=("csv")
      fi
      (( ${#want[@]} )) || want=("skip")
      printf '  %4d  %-10s %s\n' "$i" "$(IFS=+; echo "${want[*]}")" "$v"
      i=$((i + 1))
    done < "$MANIFEST"
    echo
    echo "Dry run -- nothing submitted."
    exit 0
  fi

  cd "$SCRIPT_DIR"

  # Drop any SLURM_* variables inherited from an interactive session. With
  # --export=ALL these would otherwise ride along into the array tasks and
  # override the resource request below.
  for v in $(compgen -v | grep '^SLURM_' || true); do unset "$v"; done

  GPU_ARGS=()
  (( GPU_NEEDED )) && GPU_ARGS=( --gpus=1 --constraint="$CONSTRAINT" )

  sbatch --array=0-$((N - 1))%${MAX_CONCURRENT} \
         --account="$ACCOUNT" \
         --partition="$RUN_PARTITION" \
         "${GPU_ARGS[@]+"${GPU_ARGS[@]}"}" \
         --nodes=1 \
         --ntasks=1 \
         --cpus-per-task="$CPUS" \
         --mem="$RUN_MEM" \
         --time="$RUN_WALLTIME" \
         --job-name=sleap_infer \
         --output="logs/sleap_%A_%a.out" \
         --error="logs/sleap_%A_%a.err" \
         --requeue \
         --export=ALL,SLEAP_MANIFEST="$MANIFEST",SLEAP_MODEL_DIR="$MODEL_DIR",SLEAP_OVERWRITE="$OVERWRITE",SLEAP_OVERWRITE_CSV="$OVERWRITE_CSV" \
         "$SCRIPT_PATH"
  exit 0
fi

# =============================================================================
# WORKER -- runs on a GPU node, one video per array task
# =============================================================================

MANIFEST="${SLEAP_MANIFEST:?SLEAP_MANIFEST unset; run this script directly, do not sbatch it}"
MODEL_DIR="${SLEAP_MODEL_DIR:-$MODEL_DIR}"   # dispatcher's --model choice, if any
OVERWRITE="${SLEAP_OVERWRITE:-$OVERWRITE}"                  # dispatcher's --overwrite choice
OVERWRITE_CSV="${SLEAP_OVERWRITE_CSV:-$OVERWRITE_CSV}"
VIDEO=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")
[[ -n "$VIDEO" ]] || { echo "ERROR: no manifest line for index $SLURM_ARRAY_TASK_ID" >&2; exit 1; }

OUT="${VIDEO%.avi}.predictions.slp"
# NOTE: the temp name must still end in .slp -- sleap-io picks its writer from
# the file extension, so a trailing ".partial" makes save_file() raise
# "Unknown format 'None'". Staying in the same directory keeps the final mv an
# atomic rename rather than a cross-filesystem copy.
TMP="${OUT%.slp}.partial.slp"
CSV="${VIDEO%.avi}${CSV_SUFFIX}"

echo "=========================================================="
echo "Array task : ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "Host       : $(hostname)"
echo "Allocated  : ${SLURM_CPUS_PER_TASK:-?} cpus, ${SLURM_MEM_PER_NODE:-?} MB RAM"
echo "Video      : $VIDEO"
echo "Output     : $OUT"
echo "CSV        : $CSV"
echo "Started    : $(date -Is)"
echo "=========================================================="

# --- What work does this task actually have? ---------------------------------
NEED_INFER=0
NEED_CSV=0
[[ -s "$OUT" && "$OVERWRITE" != "1" ]] || NEED_INFER=1
if [[ "$EXPORT_CSV" == "1" ]]; then
  [[ -s "$CSV" && "$OVERWRITE_CSV" != "1" ]] || NEED_CSV=1
fi

if (( NEED_INFER == 0 && NEED_CSV == 0 )); then
  echo "Both outputs already exist -- skipping."
  echo "Set OVERWRITE=1 and/or OVERWRITE_CSV=1 to force."
  exit 0
fi
echo "Work       : infer=$NEED_INFER csv=$NEED_CSV"

# A CSV-only task needs the .slp to exist, which it does unless something was
# deleted between the dispatcher's scan and this task starting.
if (( NEED_INFER == 0 && NEED_CSV == 1 )) && [[ ! -s "$OUT" ]]; then
  echo "ERROR: CSV requested but $OUT is missing" >&2
  exit 1
fi

# --- Preflight: is the data actually visible from THIS node? ------------------
# Storage that mounts on the login nodes does not always mount on the compute
# nodes. Check here so the failure is one obvious line instead of a frames=0
# run followed by an ENOENT deep inside h5py.
OUT_DIR="$(dirname "$VIDEO")"
if [[ ! -d "$OUT_DIR" ]]; then
  echo "ERROR: directory not visible from $(hostname): $OUT_DIR" >&2
  echo "       It exists on the login node, so this is almost certainly a" >&2
  echo "       filesystem that is not mounted on the compute nodes." >&2
  exit 1
fi
if (( NEED_INFER )) && [[ ! -r "$VIDEO" ]]; then
  echo "ERROR: video not readable from $(hostname): $VIDEO" >&2
  exit 1
fi
if ! touch "$OUT_DIR/.sleap_write_test.$$" 2>/dev/null; then
  echo "ERROR: cannot write to $OUT_DIR from $(hostname)" >&2
  exit 1
fi
rm -f "$OUT_DIR/.sleap_write_test.$$"
echo "Preflight  : $OUT_DIR readable and writable from $(hostname)"

# --- Environment -------------------------------------------------------------
# No conda, no modules: the uv tool install is a self-contained venv with its
# own Python and PyTorch. All it needs is to be on PATH.
export PATH="$UV_TOOL_BIN:$PATH"
command -v sleap-nn >/dev/null || { echo "ERROR: sleap-nn not on PATH" >&2; exit 1; }

# Headless node, and keep BLAS/OpenCV threads inside our CPU allocation.
export MPLBACKEND=Agg
export QT_QPA_PLATFORM=offscreen
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"

# Only worth printing when there is a GPU to report on.
if (( NEED_INFER )); then
  sleap-nn --version
  sleap-nn system || true
fi

# --- Inference ---------------------------------------------------------------
# SLURM exposes exactly one GPU to this task, so plain "cuda" is unambiguous.
if (( NEED_INFER )); then
  rm -f "$TMP"

  EMBED_ARGS=()
  [[ "$EMBED_OUTPUT" == "1" ]] && EMBED_ARGS=( --embed true )

  sleap-nn "$INFER_CMD" \
    --data_path "$VIDEO" \
    --model_paths "$MODEL_DIR" \
    --output_path "$TMP" \
    --device cuda \
    --batch_size "$BATCH_SIZE" \
    "${EMBED_ARGS[@]+"${EMBED_ARGS[@]}"}" \
    "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"

  # Guard against the silent-empty-output case: if the video backend read zero
  # frames, inference "succeeds" but produces a labels file with nothing in it.
  # Better to fail this task than to leave a plausible-looking empty .slp that
  # the skip logic will treat as done on the next run.
  if [[ ! -s "$TMP" ]]; then
    echo "ERROR: no output written to $TMP" >&2
    exit 1
  fi

  N_FRAMES=$("$SLEAP_NN_PYTHON" -c "
import sys, sleap_io as sio
print(len(sio.load_slp(sys.argv[1]).labeled_frames))
" "$TMP" 2>/dev/null || echo "unknown")

  if [[ "$N_FRAMES" == "0" ]]; then
    echo "ERROR: inference produced 0 labeled frames for $VIDEO" >&2
    echo "       The video backend likely read no frames. Check with:" >&2
    echo "         uvx sleap-io show \"$VIDEO\"" >&2
    rm -f "$TMP"
    exit 1
  fi
  echo "Labeled frames: $N_FRAMES"

  # Publish the final filename only once inference succeeded, so a timed-out or
  # preempted task never leaves a truncated file that the skip logic trusts.
  mv -f "$TMP" "$OUT"
  echo "Wrote $OUT"
else
  echo "Predictions already present -- skipping inference."
fi

# --- CSV export --------------------------------------------------------------
# Written to a .partial file and renamed, same reasoning as the .slp above.
# Uses only numpy plus the stdlib csv module, both guaranteed present alongside
# sleap-io, so nothing extra needs installing on the compute nodes.
if (( NEED_CSV )); then
  CSV_TMP="${CSV}.partial"
  rm -f "$CSV_TMP"

  "$SLEAP_NN_PYTHON" - "$OUT" "$CSV_TMP" <<'PY'
import csv, sys
import numpy as np
import sleap_io as sio

slp_path, csv_path = sys.argv[1], sys.argv[2]
labels = sio.load_slp(slp_path)

skeleton = labels.skeletons[0]
node_names = [n.name for n in skeleton.nodes]

# Total frame count from the video itself, so gaps at the tail are preserved.
# Falls back to the highest labeled frame if the video cannot be opened.
try:
    n_frames = int(labels.videos[0].shape[0])
except Exception as e:
    n_frames = max((lf.frame_idx for lf in labels.labeled_frames), default=-1) + 1
    print(f"WARNING: could not read video shape ({e}); using {n_frames} frames")

coords = np.full((n_frames, len(node_names) * 2), np.nan)
for lf in labels.labeled_frames:
    if not lf.instances or lf.frame_idx >= n_frames:
        continue
    pts = lf.instances[0].numpy()          # (n_nodes, 2), NaN where not visible
    coords[lf.frame_idx, 0::2] = pts[:, 0]
    coords[lf.frame_idx, 1::2] = pts[:, 1]

n_present = int(np.isfinite(coords[:, 0]).sum())

# Linear interpolation over gaps; np.interp clamps at the edges, which is the
# same result as pandas .interpolate().ffill().bfill().
frames = np.arange(n_frames)
n_filled = 0
for c in range(coords.shape[1]):
    col = coords[:, c]
    ok = np.isfinite(col)
    if ok.sum() == 0:
        continue
    n_filled += int((~ok).sum())
    coords[:, c] = np.interp(frames, frames[ok], col[ok])

header = ["frame_idx"]
for name in node_names:
    header += [f"{name}_x", f"{name}_y"]

with open(csv_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(header)
    for i in range(n_frames):
        w.writerow([i] + [f"{v:.4f}" if np.isfinite(v) else "" for v in coords[i]])

print(f"CSV: {n_frames} frames, {len(node_names)} nodes, "
      f"{n_present} frames with a detection, {n_filled} values interpolated")
PY

  [[ -s "$CSV_TMP" ]] || { echo "ERROR: CSV export produced nothing" >&2; exit 1; }
  mv -f "$CSV_TMP" "$CSV"
  echo "Wrote $CSV"
fi

echo "Finished   : $(date -Is)"