"""
Kilosort4 batch sort, one mua.npy file per invocation.

Non-interactive counterpart to 2_kilosort4_batch_multi_region.ipynb, for
running on a Talapas GPU node via bash-scripts/kilosort_multiregion.sh, which
calls this once per file as a SLURM array task (one node per file, brain area
inferred from the filename, no manual brain_area edits).

Usage:
    python kilosort4_batch_multi_region.py /path/to/ob_mua.bin --data-dir /scratch/smearlab/cbm-vision
    python kilosort4_batch_multi_region.py /path/to/hc_mua.bin --data-dir /scratch/smearlab/cbm-vision

Results are written to <data-dir>/{ob,hc}_ks/<mouse>/<session>/.
"""
import argparse
import sys
import os
from pathlib import Path
from batch_utils import get_savedirs, kilosort, reset_dat_path_in_params

# =============================================================================
# CONFIGURATION -- edit this block only
# =============================================================================

probe = '/home/nhess/smearlab/probe-maps/4_tetrode_1region_2x2_20um_200umsep.json'

settings = {
    'n_chan_bin': 16,
    'Th_universal': 9.0,
    'Th_learned': 8.0,
    'nblocks': 0,
    'drift_smoothing': [0, 0, 0],
    'dmin': 10.0,
    'dminx': 40.0,
    'nearest_chans': 4
}

# 1 = re-sort files that already have a spike_times.npy in their results dir
OVERWRITE = os.environ.get('KS_OVERWRITE', '0') == '1'

# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data_path', type=Path, help='ob_mua.bin or hc_mua.bin file to sort')
    parser.add_argument('--data-dir', required=True, type=Path,
                        help='experiment directory (e.g. /scratch/smearlab/cbm-vision); '
                             'results go to <data-dir>/{ob,hc}_ks/. No default -- must be given.')
    return parser.parse_args()


def main():
    args = parse_args()
    data_path = args.data_path
    brain_area = data_path.stem.split('_')[0]
    if brain_area not in ('ob', 'hc'):
        sys.exit(f"could not infer brain_area ('ob'/'hc') from filename: {data_path.name!r}")

    save_path = args.data_dir / f"{brain_area}_ks"
    results_path = save_path / get_savedirs(data_path)

    if (results_path / 'spike_times.npy').exists() and not OVERWRITE:
        print(f"Already sorted, skipping: {results_path}")
        print("Set KS_OVERWRITE=1 to force a re-run.")
        return

    print(f'Processing {brain_area}_mua.npy: {data_path}')
    kilosort(data_path, results_path, probe_path=probe, clean_outliers=False, settings=settings)

    params_path = results_path / 'params.py'
    if params_path.exists():
        reset_dat_path_in_params(params_path, new_dat_path='temp_wh.dat')
        print(f'{params_path} updated to point to local temp_wh.dat')

    print(f'Done: {results_path}')


if __name__ == '__main__':
    main()
