# Analysis layer

Run from the repository root. All scripts read `runs/<name>/...` (name = config file stem from `configs/MANIFEST.tsv`) and never crash on missing files (NaN / skipped panel).

| module | produces | inputs |
|---|---|---|
| `collect.py` | `table_rows(table_id, pool, runs_root, natural_pool, boot)` DataFrame, one row per manifest row | `runs/<name>/eval/<pool>/<tag>[__mute|__blank|__real].jsonl`, `runs/<name>/ext/<bench>.jsonl`, `runs/<name>/efficiency.json` |
| `tables.py` | `<id>.csv`, `<id>.tex` (booktabs body), `<id>_all.csv` for aggregated tables, in `runs/analysis/tables/` | as above. ids: main, ext_av, ext_gen, abl_cigt, abl_cpa, abl_cha, factorial, transfer, efficiency |
| `figures.py` | `fig_frontier|sensitivity|rq_audio|rq_binding|timing.pdf` in `runs/analysis/figures/` | eval jsonl (traces for timing), `runs/<name>/attn/<pool>.npz`, `--thresholds` JSON `{"kappa":..,"gamma":..}` |
| `errors.py` | `errors_by_family.csv`, `errors_by_method.csv` | eval jsonl of every manifest run |
| `rq1.py` | `rq1_mutegap.csv`, `rq1_bacc_namb.csv`, `rq1_gap.csv`, `fig_diag_audio.pdf`, `fig_diag_bind.pdf` | `__mute` jsonl, zero-shot eval jsonl, attn npz |

Conventions: rate metrics (Acc, GAcc, ARI, BAcc*, OffF1, OffECE, PR, TWA, MuteGap, AULC) are in percent; latency in seconds.
Primary controller of a config: `cha` if evaluated, else the first of trigger / immediate / listed order.
Natural-sound columns come from pool `natural` (`--natural-pool`); transfer rows use pools `natural_kitchen`, `third_person`.
AULC (abl_cha): fixed delays use fixed1..8 points, `hazard_typed_offscreen` adds the lambda-sweep runs, other rows are single points.
Frontier prefers `__real` files, falls back to paused-clock files.
