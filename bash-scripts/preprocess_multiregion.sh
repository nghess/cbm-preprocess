#!/bin/bash
# =============================================================================
# preprocess_multiregion.sh
#
# Open Ephys continuous.dat preprocessing on Talapas T2 -- bandpass filter,
# common-average reference, hc/ob MUA split, LFP, sniff, TTL, ITI state,
# reward state, sync_messages.txt copy (1_process_ephys_mr.ipynb, cell 8).
# One SLURM array task per continuous.dat file, one node per file. CPU only
# -- this is plain numpy/scipy signal processing, no GPU involved.
#
# Self-submitting, same pattern as sleap_batch.sh / kilosort_multiregion.sh:
# run once from a login node with no arguments and it will (1) build a
# manifest of continuous.dat files, then (2) resubmit itself as a SLURM job
# array with one task per file, throttled to MAX_CONCURRENT at a time.
#
#   Usage:
#     bash preprocess_multiregion.sh --data /scratch/smearlab/cbm-vision --dry-run   # print plan, exit
#     bash preprocess_multiregion.sh --data /scratch/smearlab/cbm-vision             # submit array
#
#   Options:
#     -d, --data DIR   experiment directory (required). continuous.dat files
#                      are searched for under DIR/open-ephys/; results are
#                      written to DIR/preprocessed/<mouse>/<session>/
#         --dry-run    build manifest, print plan, exit
#     -h, --help       show this help
#
#   Monitor:
#     squeue -u $USER
#     sacct -j <ARRAY_JOB_ID> --format=JobID,State,Elapsed,MaxRSS,ExitCode
#     tail -f pp_logs/ephys_<ARRAY_JOB_ID>_0.out
#
#   Cancel:
#     scancel <ARRAY_JOB_ID>
# =============================================================================

# --- NO #SBATCH HEADER, ON PURPOSE -------------------------------------------
# The array size is the number of continuous.dat files on disk, which is only
# known after the dispatcher scans for them below -- a static header can't
# express that. Every resource is passed on the sbatch command line instead.
# Edit the resource variables in the CONFIGURATION block, not a header.

set -euo pipefail

# =============================================================================
# CONFIGURATION -- edit this block only
# =============================================================================

# Experiment directory, e.g. /scratch/smearlab/cbm-vision. Required: set with
# -d/--data on the command line. Input is read from DATA_ROOT/open-ephys/.
DATA_ROOT=""

# Carried over from the notebook's not_keyword='106' filter (drops a second
# Record Node's duplicate stream). Leave empty to keep everything found.
EXCLUDE_PATTERN="106"

# python-scripts/ is self-contained: preprocess_multi_region.py and its
# own copy of the shared code (batch_utils.py) live side by side there, so
# Python's default sys.path (script's own directory) finds the import with no
# PYTHONPATH needed. Keep that copy in sync with the cbm/ package by
# hand if either changes.

# --- SLURM resources ---------------------------------------------------------
# Passed on the sbatch COMMAND LINE, not left to a #SBATCH header -- see the
# note above. No GPU here -- pure CPU/RAM signal processing. CPUS/MEM/WALLTIME
# are starting guesses: sosfiltfilt on a full ~30-90M-sample x 32-channel
# recording is the heavy step, peaking somewhere well above the raw file size
# once scipy's float64 intermediates are in play. Retune after watching a
# real run's sacct MaxRSS/Elapsed.
ACCOUNT="smearlab"
PARTITION="compute"            # verify against: sinfo -o "%P"
CPUS=4
MEM="128G"
WALLTIME="0-12:00:00"          # per-file wall clock, not total

# Job array behaviour.
MAX_CONCURRENT=32      # max array tasks running at once
OVERWRITE=0            # 1 = re-process recordings that already have sync_messages.txt


# Conda. Batch jobs run non-interactive shells that never source ~/.bashrc, so
# the conda initialize block never fires and the system miniconda module wins.
# Sourcing conda.sh explicitly after a module purge is what makes personal
# envs visible on the compute nodes.
CONDA_SH="/home/nhess/miniconda3/etc/profile.d/conda.sh"
CONDA_ENV="base"

# =============================================================================
# DISPATCHER -- runs on the login node when SLURM_ARRAY_TASK_ID is unset
# =============================================================================

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then

  DRY_RUN=0
  while (( $# )); do
    case "$1" in
      -d|--data)  DATA_ROOT="${2:?$1 requires a directory}"; shift 2 ;;
      --data=*)   DATA_ROOT="${1#*=}"; shift ;;
      --dry-run)  DRY_RUN=1; shift ;;
      -h|--help)  sed -n '2,/^# =====*$/p' "$0" | sed 's/^# \{0,1\}//' | head -n -1; exit 0 ;;
      *)          echo "ERROR: unknown argument: $1 (try --help)" >&2; exit 1 ;;
    esac
  done

  if [[ -z "$DATA_ROOT" ]]; then
    echo "ERROR: no data directory given. There is no built-in default, so pass the" >&2
    echo "       experiment directory with -d/--data. continuous.dat files are read" >&2
    echo "       from DIR/open-ephys/ and results go to DIR/preprocessed/. e.g." >&2
    echo "         bash $(basename "$0") --data /scratch/smearlab/cbm-vision --dry-run" >&2
    exit 1
  fi
  # Absolute, because the worker receives it through the environment.
  [[ -d "$DATA_ROOT" ]] && DATA_ROOT="$(readlink -f "$DATA_ROOT")"
  OPEN_EPHYS_DIR="$DATA_ROOT/open-ephys"

  SCRIPT_PATH="$(readlink -f "$0")"
  SCRIPT_DIR="$(dirname "$SCRIPT_PATH")"
  mkdir -p "$SCRIPT_DIR/pp_logs" "$SCRIPT_DIR/manifests"

  MANIFEST="$SCRIPT_DIR/manifests/ephys_$(date +%Y%m%d_%H%M%S).txt"

  # Preflight: fail here rather than after waiting in the queue.
  [[ -d "$OPEN_EPHYS_DIR" ]] || {
    echo "ERROR: not found: $OPEN_EPHYS_DIR" >&2; exit 1;
  }
  [[ -f "$SCRIPT_DIR/python-scripts/batch_utils.py" ]] || {
    echo "ERROR: batch_utils.py not found under $SCRIPT_DIR/python-scripts/" >&2
    exit 1
  }

  # Recursive discovery. -L follows symlinked session directories; drop it if
  # you have symlink loops. Sorted so array index -> file is stable.
  if [[ -n "$EXCLUDE_PATTERN" ]]; then
    find -L "$OPEN_EPHYS_DIR" -type f -name 'continuous.dat' \
      | { grep -Ev "$EXCLUDE_PATTERN" || true; } | sort > "$MANIFEST"
  else
    find -L "$OPEN_EPHYS_DIR" -type f -name 'continuous.dat' | sort > "$MANIFEST"
  fi
  N=$(wc -l < "$MANIFEST")
  (( N > 0 )) || { echo "ERROR: no continuous.dat files under $OPEN_EPHYS_DIR" >&2; exit 1; }

  # Preview what each task will do. mouse_id/session_id mirror
  # cbm.paths.get_ids_from_path: the Open Ephys save dir is the path component
  # directly under OPEN_EPHYS_DIR, named like cbmm_<mouse_id>_<date>_<session_id>.
  TODO=0
  while IFS= read -r v; do
    rel="${v#"$OPEN_EPHYS_DIR"/}"
    savedir="${rel%%/*}"
    mouse_id=$(echo "$savedir" | cut -d'_' -f2)
    session_id="${savedir##*_}"
    results_path="$DATA_ROOT/preprocessed/$mouse_id/$session_id"
    [[ -s "$results_path/sync_messages.txt" && "$OVERWRITE" != "1" ]] || TODO=$((TODO + 1))
  done < "$MANIFEST"

  echo "Manifest : $MANIFEST"
  echo "Files    : $N total"
  echo "To sort  : $TODO (OVERWRITE=$OVERWRITE)"
  echo "Resources: $PARTITION, ${CPUS} cpus, $MEM, $WALLTIME"
  echo "Array    : 0-$((N - 1))%${MAX_CONCURRENT}"

  if (( TODO == 0 )); then
    echo
    echo "Nothing to do -- every recording already has sync_messages.txt."
    exit 0
  fi

  if (( DRY_RUN )); then
    echo
    echo "Discovered files (index, mouse-session, what each task would do):"
    i=0
    while IFS= read -r v; do
      rel="${v#"$OPEN_EPHYS_DIR"/}"
      savedir="${rel%%/*}"
      mouse_id=$(echo "$savedir" | cut -d'_' -f2)
      session_id="${savedir##*_}"
      results_path="$DATA_ROOT/preprocessed/$mouse_id/$session_id"
      want="process"
      [[ -s "$results_path/sync_messages.txt" && "$OVERWRITE" != "1" ]] && want="skip"
      printf '  %4d  %-12s %-8s %s\n' "$i" "${mouse_id}-${session_id}" "$want" "$v"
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
         --nodes=1 \
         --ntasks=1 \
         --cpus-per-task="$CPUS" \
         --mem="$MEM" \
         --time="$WALLTIME" \
         --job-name=process_ephys_multiregion \
         --output="pp_logs/ephys_%A_%a.out" \
         --error="pp_logs/ephys_%A_%a.err" \
         --requeue \
         --export=ALL,PP_MANIFEST="$MANIFEST",PP_OVERWRITE="$OVERWRITE",PP_SCRIPT_DIR="$SCRIPT_DIR",PP_DATA_ROOT="$DATA_ROOT" \
         "$SCRIPT_PATH"
  exit 0
fi

# =============================================================================
# WORKER -- runs on a compute node, one continuous.dat file per array task
# =============================================================================

MANIFEST="${PP_MANIFEST:?PP_MANIFEST unset; run this script directly, do not sbatch it}"
DATA_PATH=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$MANIFEST")
[[ -n "$DATA_PATH" ]] || { echo "ERROR: no manifest line for index $SLURM_ARRAY_TASK_ID" >&2; exit 1; }

module purge 2>/dev/null || true
set +u                                  # conda activate trips `set -u`
# shellcheck disable=SC1090
source "$CONDA_SH"
conda activate "$CONDA_ENV"
set -u

# NOT recomputed via readlink -f "$0" here: sbatch stages the submitted
# script into a per-job spool directory on the compute node (e.g.
# /var/spool/slurm/job<id>/...) and runs that copy, so $0 no longer points at
# the real bash-scripts/ location once this file is running as the worker.
# The dispatcher above computes SCRIPT_DIR correctly (it runs directly, never
# staged) and hands it down through --export instead.
SCRIPT_DIR="${PP_SCRIPT_DIR:?PP_SCRIPT_DIR unset; run this script directly, do not sbatch it}"
DATA_ROOT="${PP_DATA_ROOT:?PP_DATA_ROOT unset; run this script directly, do not sbatch it}"
OPEN_EPHYS_DIR="$DATA_ROOT/open-ephys"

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
# error deep inside numpy's memmap.
DATA_DIR="$(dirname "$DATA_PATH")"
if [[ ! -d "$DATA_DIR" ]]; then
  echo "ERROR: directory not visible from $(hostname): $DATA_DIR" >&2
  exit 1
fi
if [[ ! -r "$DATA_PATH" ]]; then
  echo "ERROR: file not readable from $(hostname): $DATA_PATH" >&2
  exit 1
fi

# mouse_id/session_id mirror cbm.paths.get_ids_from_path: the Open Ephys save dir
# is the path component directly under OPEN_EPHYS_DIR, named like
# cbmm_<mouse_id>_<date>_<session_id>.
rel="${DATA_PATH#"$OPEN_EPHYS_DIR"/}"
savedir="${rel%%/*}"
mouse_id=$(echo "$savedir" | cut -d'_' -f2)
session_id="${savedir##*_}"
RESULTS_DIR="$DATA_ROOT/preprocessed/$mouse_id/$session_id"
mkdir -p "$RESULTS_DIR"
if ! touch "$RESULTS_DIR/.pp_write_test.$$" 2>/dev/null; then
  echo "ERROR: cannot write to $RESULTS_DIR from $(hostname)" >&2
  exit 1
fi
rm -f "$RESULTS_DIR/.pp_write_test.$$"

python "$SCRIPT_DIR/python-scripts/preprocess_multi_region.py" "$DATA_PATH" --data-dir "$DATA_ROOT"

echo "Finished   : $(date -Is)"
