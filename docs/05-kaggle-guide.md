# 5. Kaggle guide

Sections 1-3 worked for T2 on 2026-12-01. Write down every difference you meet. Kaggle may have changed its buttons.

## 1. Pack the project (laptop)
```bash
git archive --format=zip -o /tmp/paintcode.zip HEAD
```
Only committed files are packed, so commit first. The zip has no secrets. Delete it afterwards.

## 2. Upload
Kaggle > Datasets > New dataset > upload `paintcode.zip`. Keep it **private**. Kaggle may unpack it; the notebook handles both.
To update later: new version of the dataset, and delete `/kaggle/working/paintcode` in the notebook.

## 3. Notebook
1. Open the dataset page > **Code** > **Create a notebook**. This attaches the dataset.
2. File > **Import Notebook** > File > choose the notebook of the task (table below) > Import.
3. Right panel > **Session options**: Accelerator **GPU T4 x2** (confirm), Internet **on**. If the panel is hidden, click the small arrow at the bottom right.
4. Rename the notebook, for example `paintcode-t5`.
5. **Save Version** > Save & Run All > Advanced Settings must say **Run with GPU** > Save.
6. Read the **Logs** tab of the notebook page. "Queued" can last a long time and uses no quota.
7. When it is done: **Output** tab > download `results.zip`.

| Task | Notebook | Extra input |
|---|---|---|
| T3 step 1 | `kaggle_t3.ipynb` (saves `base-try1.zip`) | none |
| T3 step 4 | `kaggle_t3b_baseline.ipynb` | none |
| T5 | `kaggle_t5_grpo30.ipynb` | none |
| T7a | `kaggle_t7a_grpo100.ipynb` | none |
| T7b | `kaggle_t7b_sft.ipynb` | output of the T3 step 4 notebook |

Every notebook runs only its own task, so Save & Run All is safe. pip prints conflicts for packages we do not use; T2 worked anyway.

## 4. Long runs
- Use **Save Version > Save & Run All** for the long run, so closing the browser does not stop it. Each notebook holds one task.
- The docs list a 12-hour limit for GPU sessions. Plan for at most 9.
- Run the save cell at the end. An interrupted session can lose files in `/kaggle/working`.
- To resume: attach the saved output, copy `outputs/grpo-1` back, and add `--resume`. Resume works in the CPU smoke test; it is not tested on Kaggle.

## 5. Bring results home
Download `results.zip`, then in the repository root:
```bash
unzip -n results.zip                 # in the repository root; -n never overwrites
unzip -n base-try1.zip -d results/runs   # T3 step 1 only; its zip has no folder path
uv run python scripts/rerender.py base-try1   # T3 step 1 used the old texture
uv run python -m web.app
```
Runs are ignored by git. To commit one on purpose: `git add -f results/runs/NAME`. Never commit `outputs/`.

## Do not
Put tokens in the notebook, make the dataset public, use both GPUs in one process, or leave a session running unused.
