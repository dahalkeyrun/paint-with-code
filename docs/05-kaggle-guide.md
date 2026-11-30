# 5. Kaggle guide

Not yet executed by anyone in this project. Write down every difference you meet.

## 1. Pack the project (laptop)
```bash
git archive --format=zip -o /tmp/paintcode.zip HEAD
```
Only committed files are packed, so commit first. The zip has no secrets. Delete it afterwards.

## 2. Upload
Kaggle > Datasets > New dataset > upload `paintcode.zip`. Keep it **private**. Kaggle may unpack it; the notebook handles both.
To update later: new version of the dataset, and delete `/kaggle/working/paintcode` in the notebook.

## 3. Notebook
1. New notebook > File > Import > `training/kaggle_grpo.ipynb`.
2. Accelerator **GPU T4 x2**, Internet **on**, add the dataset as input.
3. Run the setup cells, then A. Check `nvidia-smi` in a second cell for memory.
4. After `pip install`, restart the session if an import fails, then run again from the copy cell.

## 4. Long runs
- Use **Save Version > Save & Run All** for the long run, so closing the browser does not stop it. First remove cells you do not need.
- The docs list a 12-hour limit for GPU sessions. Plan for at most 9.
- Run the save cell at the end. An interrupted session can lose files in `/kaggle/working`.
- To resume: attach the saved output, copy `outputs/grpo-1` back, and add `--resume`. Resume works in the CPU smoke test; it is not tested on Kaggle.

## 5. Bring results home
Download `results.zip`, then in the repository root:
```bash
unzip -n results.zip                 # -n never overwrites
uv run python -m web.app
```
Runs are ignored by git. To commit one on purpose: `git add -f results/runs/NAME`. Never commit `outputs/`.

## Do not
Put tokens in the notebook, make the dataset public, use both GPUs in one process, or leave a session running unused.
