# Adding your part to `main`

`main` is the version we submit: one repository, one `README.md`, one `reproduce.py`. Each person moves their work into their folder, without touching the other folders.

| folder | owner | from branch |
|---|---|---|
| `sim/`, `lab/`, `kalshi/`, `polymarket/` | Hamza | `hamza-all-work` (done) |
| `electricity/` | Chema | `Chema-electricity` (`electricity/`) |
| `shading/` | Chema | `Chema-electricity` (`sim/shading_experiments/`, `sim/robust_learning/`, `sim/robust_data/`, `report_evidence/`) |
| `enriched/` | Alfin | `Alfin-Enriched` |

## Steps

1. Start from the new `main`, not from your old branch (your branch is based on an older `main`; merging it would bring back the old layout):
   ```bash
   git fetch origin
   git switch -c chema-to-main origin/main        # or alfin-to-main
   ```
2. Copy your files from your branch into your folder, for example:
   ```bash
   git restore --source origin/Chema-electricity -- electricity
   git restore --source origin/Chema-electricity -- sim/shading_experiments sim/robust_learning sim/robust_data report_evidence
   git mv sim/shading_experiments sim/robust_learning sim/robust_data report_evidence shading/
   ```
   (Alfin: `git restore --source origin/Alfin-Enriched -- baselines.ipynb ml.ipynb eda.ipynb scripts figures data` then move them into `enriched/`.)
3. Fix the paths in your code so that it runs **from the repository root** (`python reproduce.py` runs every script with the root as working directory). Import the shared code instead of copying it:
   - the simulator: `import sim_market` (the folder `sim/` is on the path);
   - the paper's code: `import lin_eval`, `from data_helpers ...` (`inverse_experimental_markets-main/` and its `scripts/` are on the path).
4. Fill in `STEPS` in your `<folder>/reproduce_steps.py`: one entry per script, in the order they must run:
   ```python
   STEPS = [
       dict(name="evaluate",                  # unique within your folder
            report="Table III",               # what it produces in the report
            script="electricity/scripts/evaluate.py", args=["--out", "electricity/results"],
            needs=["electricity/data/orders_202312.zip"],   # inputs; the step is skipped if one is missing
            makes=["electricity/results/scores.csv"],       # outputs, compared with the committed versions
            slow=False, network=False),       # slow: > 10 minutes; network: downloads data
   ]
   PATHS = ["electricity/scripts"]            # optional: extra folders to put on PYTHONPATH
   ```
5. Add your packages to `requirements.txt` (with versions if they matter) and your data to the **Data** table of `README.md`, and your rows to the **Report tables** table.
6. Check: `python reproduce.py` lists your steps; `python reproduce.py --run --part electricity` runs them and says whether the outputs match the committed ones.
7. Commit, push, and open a pull request to `main`:
   ```bash
   git push -u origin chema-to-main
   ```

## Rules

- **Files over 100 MB cannot go on GitHub.** Keep large data outside the repository and add a download script with a checksum (see `kalshi/download_recordings.py`). Small derived files that let others rerun your tables can be committed.
- **Do not commit raw data you may not redistribute** (OMIE archives, the paper's data): say where to get them.
- **Commit results and figures that appear in the report**, so they can be checked without rerunning.
- **No secrets** (API keys, passwords) in the code or the notebooks.
- Keep notebooks runnable from top to bottom; clear outputs that contain local paths.
- Only edit your own folder. For changes to shared files (`README.md`, `reproduce.py`, `requirements.txt`, `sim/`), say so in the pull request.

## Before submitting (deadline 17 December, 16:00)

- `main` contains everyone's folder and `python reproduce.py` lists every report table.
- The README follows the course rules: code organisation, how to reproduce, all external data and libraries cited, versions.
- The submission links to the final commit: `https://github.com/<owner>/inverse-market-efficiency/tree/<commit-hash>` (press `y` on the GitHub page of the repository to get it).
- The graders can open the repository (public, or access given).
