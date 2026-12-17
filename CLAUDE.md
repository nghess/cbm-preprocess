# cbm-preprocess

@README.md

## Working here

- This is the pipeline every cbm project reads from: raw ephys, Kilosort, SLEAP and Bonsai into `preprocessed/`,
  `<region>-ks/`, `events_temp/` and `events/` under `E:/<experiment>/`. A change to a column of `events.csv` or to the
  alignment changes every project's inputs: say which projects read it (the wiki's data pages, `cbm-wiki/wiki/data/`) and
  get the user's go-ahead before rerunning a step over existing sessions.
- The steps are numbered notebooks at the top level (`1_...` to `6a_...`); shared code goes in the `cbm/` package
  (installed editable in `sldata` and `kilosort4`), and `bash-scripts/` holds the Talapas (SLURM) versions.
  `bash-scripts/python-scripts/batch_utils.py` is a self-contained copy for Talapas: change its `kilosort()` together with
  `cbm.sorting.kilosort`.
- Analysis definitions (epochs, the arena grid, unit selection) belong in cbmcore, not here. What `events.csv`'s columns
  mean is in `cbm-core/docs/events_csv.md`.
- Spike times and `timestamp_ms` are on the ephys clock, `bonsai_ts` on Bonsai's; step 6 aligns them.
- `tools/file_cleanup.ipynb` deletes files: check the printed paths, and ask the user, before running its delete cells.
- Bad sessions (d:/code/CLAUDE.md) are still preprocessed; the analyses leave them out (`cbmcore.paths.BAD_SESSIONS`).
