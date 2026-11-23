#!/bin/bash
# =============================================================================
# centroid_extract.sh
#
# Batch OpenCV centroid extraction over a directory tree of .avi files on
# Talapas. Self-submitting: run once from a login node and it builds a
# manifest, then resubmits itself as a job array with one task per video.
#
#   bash centroid_extract.sh --data /path/to/videos --dry-run   # build manifest, print plan, exit
#   bash centroid_extract.sh --data /path/to/videos             # build manifest + submit array
#
#   Options:
#     -d, --data DIR   root searched recursively for .avi files (required)
#         --dry-run    build manifest, print plan, exit
#     -h, --help       show this help
#
#   squeue -u $USER
#   sacct -j <ARRAY_JOB_ID> --format=JobID,State,Elapsed,MaxRSS,ExitCode
#   scancel <ARRAY_JOB_ID>
#
# No #SBATCH header on purpose: every resource is passed on the sbatch command
# line by the dispatcher, so nothing can survive into a job unnoticed.
# =============================================================================

set -euo pipefail

# =============================================================================
# CONFIGURATION -- edit this block only
# =============================================================================

VIDEO_ROOT=""                  # required: set with -d/--data on the command line
CSV_SUFFIX="_centroid.csv"     # written as <video_stem>_centroid.csv beside the .avi
OVERWRITE=0                    # 1 = rebuild CSVs that already exist

# Conda. Batch jobs run non-interactive shells that never source ~/.bashrc, so
# the conda initialize block never fires and the system miniconda module wins.
# Sourcing conda.sh explicitly after a module purge is what makes personal
# envs visible on the compute nodes.
CONDA_SH="/home/nhess/miniconda3/etc/profile.d/conda.sh"
CONDA_ENV="sldata"

# Vision parameters -- these reproduce cv2_centroid.ipynb exactly.
BLUR_KSIZE=27                  # must be odd
BLUR_SIGMA=20
THRESH_VAL=64

# SLURM resources (command line beats environment beats script directives).
ACCOUNT="smearlab"
PARTITION="compute"
CPUS=4
MEM="12G"
WALLTIME="0-04:00:00"          # per video, not total
MAX_CONCURRENT=32

# =============================================================================
# DISPATCHER -- runs on the login node when SLURM_ARRAY_TASK_ID is unset
# =============================================================================

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then

  DRY_RUN=0
  while (( $# )); do
    case "$1" in
      -d|--data)  VIDEO_ROOT="${2:?$1 requires a directory}"; shift 2 ;;
      --data=*)   VIDEO_ROOT="${1#*=}"; shift ;;
      --dry-run)  DRY_RUN=1; shift ;;
      -h|--help)  sed -n '2,/^# =====*$/p' "$0" | sed 's/^# \{0,1\}//' | head -n -1; exit 0 ;;
      *)          echo "ERROR: unknown argument: $1 (try --help)" >&2; exit 1 ;;
    esac
  done

  if [[ -z "$VIDEO_ROOT" ]]; then
    echo "ERROR: no data directory given. There is no built-in default, so pass the" >&2
    echo "       directory to search (recursively) for .avi files with -d/--data, e.g." >&2
    echo "         bash $(basename "$0") --data /scratch/smearlab/cbm-odor --dry-run" >&2
    exit 1
  fi
  [[ -d "$VIDEO_ROOT" ]] && VIDEO_ROOT="$(readlink -f "$VIDEO_ROOT")"

  SCRIPT_PATH="$(readlink -f "$0")"
  SCRIPT_DIR="$(dirname "$SCRIPT_PATH")"
  mkdir -p "$SCRIPT_DIR/logs" "$SCRIPT_DIR/manifests"
  MANIFEST="$SCRIPT_DIR/manifests/centroid_$(date +%Y%m%d_%H%M%S).txt"

  [[ -d "$VIDEO_ROOT" ]] || { echo "ERROR: VIDEO_ROOT not found: $VIDEO_ROOT" >&2; exit 1; }
  [[ -r "$CONDA_SH" ]]   || { echo "ERROR: conda.sh not found: $CONDA_SH" >&2; exit 1; }

  find -L "$VIDEO_ROOT" -type f -name '*.avi' | sort > "$MANIFEST"
  N=$(wc -l < "$MANIFEST")
  (( N > 0 )) || { echo "ERROR: no .avi files under $VIDEO_ROOT" >&2; exit 1; }

  TODO=0
  while IFS= read -r v; do
    [[ -s "${v%.avi}${CSV_SUFFIX}" && "$OVERWRITE" != "1" ]] || TODO=$((TODO + 1))
  done < "$MANIFEST"

  echo "Manifest : $MANIFEST"
  echo "Videos   : $N total, $TODO to process (OVERWRITE=$OVERWRITE)"
  echo "Env      : $CONDA_ENV"
  echo "Resources: $PARTITION, ${CPUS} cpus, $MEM, $WALLTIME"
  echo "Array    : 0-$((N - 1))%${MAX_CONCURRENT}"

  if (( TODO == 0 )); then
    echo; echo "Nothing to do -- every video already has a CSV."
    exit 0
  fi

  if (( DRY_RUN )); then
    echo; echo "Discovered videos:"
    i=0
    while IFS= read -r v; do
      [[ -s "${v%.avi}${CSV_SUFFIX}" && "$OVERWRITE" != "1" ]] && act="skip" || act="run"
      printf '  %4d  %-5s %s\n' "$i" "$act" "$v"
      i=$((i + 1))
    done < "$MANIFEST"
    echo; echo "Dry run -- nothing submitted."
    exit 0
  fi

  cd "$SCRIPT_DIR"

  # Drop SLURM_* inherited from an interactive session; with --export=ALL they
  # would ride along and override the resource request below.
  for v in $(compgen -v | grep '^SLURM_' || true); do unset "$v"; done

  sbatch --array=0-$((N - 1))%${MAX_CONCURRENT} \
         --account="$ACCOUNT" \
         --partition="$PARTITION" \
         --nodes=1 \
         --ntasks=1 \
         --cpus-per-task="$CPUS" \
         --mem="$MEM" \
         --time="$WALLTIME" \
         --job-name=centroid \
         --output="logs/centroid_%A_%a.out" \
         --error="logs/centroid_%A_%a.err" \
         --requeue \
         --export=ALL,CENTROID_MANIFEST="$MANIFEST" \
         "$SCRIPT_PATH"
  exit 0
fi

# =============================================================================
# WORKER -- one video per array task
# =============================================================================

MANIFEST="${CENTROID_MANIFEST:?CENTROID_MANIFEST unset; run this script directly, do not sbatch it}"
VIDEO=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")
[[ -n "$VIDEO" ]] || { echo "ERROR: no manifest line for index $SLURM_ARRAY_TASK_ID" >&2; exit 1; }
CSV="${VIDEO%.avi}${CSV_SUFFIX}"

echo "Task    : ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname)"
echo "Video   : $VIDEO"
echo "CSV     : $CSV"
echo "Started : $(date -Is)"

if [[ -s "$CSV" && "$OVERWRITE" != "1" ]]; then
  echo "CSV already exists -- skipping. Set OVERWRITE=1 to force."
  exit 0
fi

# Storage that mounts on the login nodes does not always mount on the compute
# nodes; fail here with one clear line rather than deep inside cv2.
[[ -r "$VIDEO" ]] || { echo "ERROR: video not readable from $(hostname): $VIDEO" >&2; exit 1; }

module purge 2>/dev/null || true
set +u                                  # conda activate trips `set -u`
# shellcheck disable=SC1090
# source "$CONDA_SH"
# conda activate "$CONDA_ENV"  # Use if personal env needed, otherwise use system miniconda base
set -u

export MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export BLUR_KSIZE BLUR_SIGMA THRESH_VAL

# Write to .partial and rename, so a timed-out or preempted task never leaves a
# truncated CSV that the skip logic will trust on the next run.
CSV_TMP="${CSV}.partial"
rm -f "$CSV_TMP"

if ! python - "$VIDEO" "$CSV_TMP" <<'PY'
import csv, os, sys
import cv2

video_path, csv_path = sys.argv[1], sys.argv[2]
k = int(os.environ["BLUR_KSIZE"])
sigma = float(os.environ["BLUR_SIGMA"])
thresh_val = int(os.environ["THRESH_VAL"])
cv2.setNumThreads(int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))

cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    sys.exit(f"ERROR: could not open {video_path}")

n_frames = n_found = 0
with open(csv_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["X", "Y"])
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        n_frames += 1

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (k, k), sigmaX=sigma, sigmaY=sigma)
        # Invert so the mouse is white on black.
        _, th = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)
        th = cv2.bitwise_not(th)
        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            w.writerow(["", ""])
            continue

        M = cv2.moments(max(contours, key=cv2.contourArea))
        if M["m00"] == 0:
            w.writerow(["", ""])
            continue

        w.writerow([int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])])
        n_found += 1
cap.release()

# A backend that reads zero frames "succeeds" and leaves a header-only CSV that
# the skip logic would treat as done. Fail instead.
if n_frames == 0:
    sys.exit("ERROR: read 0 frames")
print(f"{n_frames} frames, {n_found} with a centroid, {n_frames - n_found} empty")
PY
then
  rm -f "$CSV_TMP"
  exit 1
fi

[[ -s "$CSV_TMP" ]] || { echo "ERROR: no CSV written" >&2; exit 1; }
mv -f "$CSV_TMP" "$CSV"
echo "Wrote $CSV"
echo "Finished: $(date -Is)"