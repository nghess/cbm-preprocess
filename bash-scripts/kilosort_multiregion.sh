#!/bin/bash
# =============================================================================
# kilosort_multiregion.sh
#
# Batch Kilosort4 spike sorting over every {ob,hc}_mua.bin file on Talapas T2.
# One SLURM array task per file, one GPU node per file. Brain area ('ob' or
# 'hc') is inferred per-file from its filename, so both regions run in the
# same array without ever touching a brain_area variable by hand.
#
# Self-submitting, same pattern as sleap_batch.sh: run once from a login node
# with no arguments and it will (1) build a manifest of *_mua.bin files, then
# (2) resubmit itself as a SLURM job array with one task per file, throttled
# to MAX_CONCURRENT at a time.
#
#   Usage:
#     bash kilosort_multiregion.sh --data /scratch/smearlab/cbm-vision --dry-run   # print plan, exit
#     bash kilosort_multiregion.sh --data /scratch/smearlab/cbm-vision             # submit array
#
#   Options:
#     -d, --data DIR   experiment directory (required). Searched recursively
#                      for ob_mua.bin / hc_mua.bin; sorted results are written
#                      to DIR/{ob,hc}_ks/<mouse>/<session>/
#         --dry-run    build manifest, print plan, exit
#     -h, --help       show this help
#
#   Monitor:
#     squeue -u $USER
#     sacct -j <ARRAY_JOB_ID> --format=JobID,State,Elapsed,MaxRSS,ExitCode
#     tail -f ks_logs/kilosort_<ARRAY_JOB_ID>_0.out
#
#   Cancel:
#     scancel <ARRAY_JOB_ID>
# =============================================================================

# --- NO #SBATCH HEADER, ON PURPOSE -------------------------------------------
# The array size is the number of mua.bin files on disk, which is only known
# after the dispatcher scans for them below -- a static header can't express
# that. Every resource is passed on the sbatch command line instead. Edit the
# resource variables in the CONFIGURATION block, not a header.

set -euo pipefail

# =============================================================================
# CONFIGURATION -- edit this block only
# =============================================================================

# Searched recursively for ob_mua.bin / hc_mua.bin files, at any depth.
# Experiment directory, e.g. /scratch/smearlab/cbm-vision. Required: set with
# -d/--data on the command line.
DATA_DIR=""

# Optional grep -E pattern; any manifest path matching it is dropped.
# Leave empty to keep everything found under DATA_DIR.
EXCLUDE_PATTERN=""

# python-scripts/ is self-contained: kilosort4_batch_multi_region.py and its
# own copy of utils.py (renamed batch_utils.py) live side by side there, so
# Python's default sys.path (script's own directory) finds the import with no
# PYTHONPATH needed. Keep that copy in sync with the repo-root utils.py by
# hand if either changes.

# --- SLURM resources ---------------------------------------------------------
# Passed on the sbatch COMMAND LINE, not left to a #SBATCH header -- see the
# note above. Same GPU slice as sleap_batch.sh (gpu-10gb); adjust CPUS/MEM/
# WALLTIME once you've watched a real run's sacct MaxRSS/Elapsed, these are
# starting guesses for a single Kilosort4 file, not the old whole-region loop.
ACCOUNT="smearlab"
PARTITION="gpu"                # gpu = 1 day max; gpulong = 14 day max
CONSTRAINT="gpu-10gb"
CPUS=4
MEM="64G"
WALLTIME="0-08:00:00"          # per-file wall clock, not total

# Job array behaviour.
MAX_CONCURRENT=16      # max array tasks running at once
OVERWRITE=0            # 1 = re-sort files that already have spike_times.npy

# =============================================================================
# DISPATCHER -- runs on the login node when SLURM_ARRAY_TASK_ID is unset
# =============================================================================

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then

  DRY_RUN=0
  while (( $# )); do
    case "$1" in
      -d|--data)  DATA_DIR="${2:?$1 requires a directory}"; shift 2 ;;
      --data=*)   DATA_DIR="${1#*=}"; shift ;;
      --dry-run)  DRY_RUN=1; shift ;;
      -h|--help)  sed -n '2,/^# =====*$/p' "$0" | sed 's/^# \{0,1\}//' | head -n -1; exit 0 ;;
      *)          echo "ERROR: unknown argument: $1 (try --help)" >&2; exit 1 ;;
    esac
  done

  if [[ -z "$DATA_DIR" ]]; then
    echo "ERROR: no data directory given. There is no built-in default, so pass the" >&2
    echo "       experiment directory with -d/--data. It is searched recursively for" >&2
    echo "       ob_mua.bin / hc_mua.bin, and results go to DIR/{ob,hc}_ks/. e.g." >&2
    echo "         bash $(basename "$0") --data /scratch/smearlab/cbm-vision --dry-run" >&2
    exit 1
  fi
  # Absolute, because the worker receives it through the environment.
  [[ -d "$DATA_DIR" ]] && DATA_DIR="$(readlink -f "$DATA_DIR")"

  SCRIPT_PATH="$(readlink -f "$0")"
  SCRIPT_DIR="$(dirname "$SCRIPT_PATH")"
  mkdir -p "$SCRIPT_DIR/ks_logs" "$SCRIPT_DIR/manifests"

  MANIFEST="$SCRIPT_DIR/manifests/mua_$(date +%Y%m%d_%H%M%S).txt"

  # Preflight: fail here rather than after waiting in the queue.
  [[ -d "$DATA_DIR" ]] || {
    echo "ERROR: not found: $DATA_DIR" >&2; exit 1;
  }
  [[ -f "$SCRIPT_DIR/python-scripts/batch_utils.py" ]] || {
    echo "ERROR: batch_utils.py not found under $SCRIPT_DIR/python-scripts/" >&2
    exit 1
  }

  # Recursive discovery, both regions in one manifest. -L follows symlinked
  # session directories; drop it if you have symlink loops. Sorted so array
  # index -> file is stable.
  if [[ -n "$EXCLUDE_PATTERN" ]]; then
    find -L "$DATA_DIR" -type f \( -name 'ob_mua.bin' -o -name 'hc_mua.bin' \) \
      | { grep -Ev "$EXCLUDE_PATTERN" || true; } | sort > "$MANIFEST"
  else
    find -L "$DATA_DIR" -type f \( -name 'ob_mua.bin' -o -name 'hc_mua.bin' \) \
      | sort > "$MANIFEST"
  fi
  N=$(wc -l < "$MANIFEST")
  (( N > 0 )) || { echo "ERROR: no ob_mua.bin/hc_mua.bin files under $DATA_DIR" >&2; exit 1; }

  # Preview what each task will do, using the same results-path convention as
  # the Python worker (get_savedirs: the file's two parent dirs, e.g. 7001/o1).
  TODO=0
  while IFS= read -r v; do
    fname="$(basename "$v")"
    brain_area="${fname%_mua.bin}"
    session_dir="$(dirname "$v")"
    mouse_dir="$(dirname "$session_dir")"
    savedirs="$(basename "$mouse_dir")/$(basename "$session_dir")"
    results_path="$DATA_DIR/${brain_area}_ks/$savedirs"
    [[ -s "$results_path/spike_times.npy" && "$OVERWRITE" != "1" ]] || TODO=$((TODO + 1))
  done < "$MANIFEST"

  echo "Manifest : $MANIFEST"
  echo "Files    : $N total (ob + hc)"
  echo "To sort  : $TODO (OVERWRITE=$OVERWRITE)"
  echo "Resources: $PARTITION/$CONSTRAINT, ${CPUS} cpus, $MEM, $WALLTIME"
  echo "Array    : 0-$((N - 1))%${MAX_CONCURRENT}"

  if (( TODO == 0 )); then
    echo
    echo "Nothing to do -- every file already has spike_times.npy."
    exit 0
  fi

  if (( DRY_RUN )); then
    echo
    echo "Discovered files (index, brain area, what each task would do):"
    i=0
    while IFS= read -r v; do
      fname="$(basename "$v")"
      brain_area="${fname%_mua.bin}"
      session_dir="$(dirname "$v")"
      mouse_dir="$(dirname "$session_dir")"
      savedirs="$(basename "$mouse_dir")/$(basename "$session_dir")"
      results_path="$DATA_DIR/${brain_area}_ks/$savedirs"
      want="sort"
      [[ -s "$results_path/spike_times.npy" && "$OVERWRITE" != "1" ]] && want="skip"
      printf '  %4d  %-4s %-6s %s\n' "$i" "$brain_area" "$want" "$v"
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

  sbatch --array=0-$((N - 1))%${MAX_CONCURRENT} \
         --account="$ACCOUNT" \
         --partition="$PARTITION" \
         --gpus=1 \
         --constraint="$CONSTRAINT" \
         --nodes=1 \
         --ntasks=1 \
         --cpus-per-task="$CPUS" \
         --mem="$MEM" \
         --time="$WALLTIME" \
         --job-name=kilosort_multiregion \
         --output="ks_logs/kilosort_%A_%a.out" \
         --error="ks_logs/kilosort_%A_%a.err" \
         --requeue \
         --export=ALL,KS_MANIFEST="$MANIFEST",KS_OVERWRITE="$OVERWRITE",KS_SCRIPT_DIR="$SCRIPT_DIR",KS_DATA_DIR="$DATA_DIR" \
         "$SCRIPT_PATH"
  exit 0
fi

# =============================================================================
# WORKER -- runs on a GPU node, one mua.bin file per array task
# =============================================================================

MANIFEST="${KS_MANIFEST:?KS_MANIFEST unset; run this script directly, do not sbatch it}"
DATA_PATH=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")
[[ -n "$DATA_PATH" ]] || { echo "ERROR: no manifest line for index $SLURM_ARRAY_TASK_ID" >&2; exit 1; }

# NOT recomputed via readlink -f "$0" here: sbatch stages the submitted
# script into a per-job spool directory on the compute node (e.g.
# /var/spool/slurm/job<id>/...) and runs that copy, so $0 no longer points at
# the real bash-scripts/ location once this file is running as the worker.
# The dispatcher above computes SCRIPT_DIR correctly (it runs directly, never
# staged) and hands it down through --export instead.
SCRIPT_DIR="${KS_SCRIPT_DIR:?KS_SCRIPT_DIR unset; run this script directly, do not sbatch it}"
DATA_DIR="${KS_DATA_DIR:?KS_DATA_DIR unset; run this script directly, do not sbatch it}"

echo "=========================================================="
echo "Array task : ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "Host       : $(hostname)"
echo "Allocated  : ${SLURM_CPUS_PER_TASK:-?} cpus, ${SLURM_MEM_PER_NODE:-?} MB RAM"
echo "File       : $DATA_PATH"
echo "Started    : $(date -Is)"
echo "=========================================================="

# --- Preflight: is the data actually visible from THIS node? ------------------
# Storage that mounts on the login nodes does not always mount on the compute
# nodes. Check here so the failure is one obvious line instead of a cryptic
# error deep inside kilosort.
FILE_DIR="$(dirname "$DATA_PATH")"
if [[ ! -d "$FILE_DIR" ]]; then
  echo "ERROR: directory not visible from $(hostname): $FILE_DIR" >&2
  exit 1
fi
if [[ ! -r "$DATA_PATH" ]]; then
  echo "ERROR: file not readable from $(hostname): $DATA_PATH" >&2
  exit 1
fi
if ! touch "$FILE_DIR/.ks_write_test.$$" 2>/dev/null; then
  echo "ERROR: cannot write to $FILE_DIR from $(hostname)" >&2
  exit 1
fi
rm -f "$FILE_DIR/.ks_write_test.$$"

module load cuda/11.8.0
module load miniconda3
eval "$(conda shell.bash hook)"
conda activate /home/nhess/miniconda3/envs/kilosort

python "$SCRIPT_DIR/python-scripts/kilosort4_batch_multi_region.py" "$DATA_PATH" --data-dir "$DATA_DIR"

echo "Finished   : $(date -Is)"
