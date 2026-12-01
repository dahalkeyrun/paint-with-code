"""Write one small Kaggle notebook per task, so 'Save & Run All' runs only that task.

  uv run python training/make_notebooks.py
Edit this file, not the notebooks.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent
SETUP = [
    '!nvidia-smi\n!python --version\n!python -c "import torch; print(torch.__version__, torch.cuda.is_available())"',
    """import pathlib, shutil, zipfile, os
src = list(pathlib.Path('/kaggle/input').rglob('pyproject.toml'))
zips = list(pathlib.Path('/kaggle/input').rglob('paintcode.zip'))
dst = pathlib.Path('/kaggle/working/paintcode')
if not dst.exists():
    if src: shutil.copytree(src[0].parent, dst)
    elif zips: zipfile.ZipFile(zips[0]).extractall(dst)
    else: raise SystemExit('attach the paintcode project dataset first')
os.chdir(dst)
print(sorted(p.name for p in dst.iterdir()))""",
    "!pip install -q -r training/requirements-kaggle.txt\n!pip install -q --no-deps -e .",
    '!python -c "import trl, transformers, peft, torch; print(trl.__version__, transformers.__version__, torch.__version__, torch.cuda.is_available())"',
]
MEM_ON = "import subprocess\ngpu_log = subprocess.Popen('nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -l 2 > /kaggle/working/gpu_mem.csv', shell=True)"
MEM_OFF = """gpu_log.terminate()
peak = {}
for l in open('/kaggle/working/gpu_mem.csv'):
    p = l.split(',')
    if len(p) == 2: peak[p[0].strip()] = max(peak.get(p[0].strip(), 0), int(p[1]))
print('PEAK GPU MiB', peak)"""


def report(run: str) -> str:
    return f"""import json, collections
S = [json.loads(l) for l in open('results/runs/{run}/samples.jsonl')]
print('N', len(S), 'valid', sum(s['valid'] for s in S), 'mean reward', round(sum(s['reward'] for s in S) / len(S), 3))
print(collections.Counter(s['reason'] for s in S if not s['valid']).most_common())
for sub in dict.fromkeys(s['subject'] for s in S):
    g = [s for s in S if s['subject'] == sub]
    print(sub, sum(s['valid'] for s in g), 'of', len(g), round(sum(s['reward'] for s in g) / len(g), 3))"""


def save(*paths: str) -> str:
    return ("!zip -q -r /kaggle/working/results.zip " + " ".join(paths)
            + " -x '*/checkpoint-*/optimizer.pt'\n!rm -rf /kaggle/working/paintcode && ls -la /kaggle/working")


def rollouts(run: str) -> str:
    return f"""import json
S = [json.loads(l) for l in open('outputs/{run}/rollouts/samples.jsonl')]
steps = sorted({{s['step'] for s in S}})
def part(name, st):
    g = [s for s in S if s['step'] in st]
    print(name, 'samples', len(g), 'valid', sum(s['valid'] for s in g), 'mean reward', round(sum(s['reward'] for s in g) / len(g), 3))
part('first 10 steps', steps[:10]); part('last 10 steps', steps[-10:])
L = [l for l in json.load(open('outputs/{run}/log_history.json')) if 'step_time' in l]
print('mean step time s', round(sum(l['step_time'] for l in L) / len(L), 1), 'bad grad_norm', [l['step'] for l in L if not (l['grad_norm'] < 1e6)])"""


BASE15 = """import pathlib, zipfile
zips = [z for z in pathlib.Path('/kaggle/input').rglob('*.zip') if z.name == 'results.zip']
runs = [p.parent for p in pathlib.Path('/kaggle/input').rglob('meta.json') if p.parent.name == 'base-15b']
if runs: shutil.copytree(runs[0], 'results/runs/base-15b')
elif zips: zipfile.ZipFile(zips[0]).extractall('.')
assert os.path.exists('results/runs/base-15b/samples.jsonl'), 'add the output of the t3b notebook as input'"""

GEN = "!python scripts/generate.py --run {run} --method {m} --per-subject 16"
NOTEBOOKS = {
    "kaggle_t3c_compare": ("T3 comparison of prompts and models. Smoke runs, not results.",
        ["!python scripts/gpu_compare.py --check", MEM_ON, "!python scripts/gpu_compare.py", MEM_OFF,
         save("results/runs", "results/reports/gpu_compare*")]),
    "kaggle_t3b_baseline": ("T3 step 4: real baseline, 128 samples. Needs an approved freeze.",
        [GEN.format(run="base-15b", m="base"), report("base-15b"), save("results/runs/base-15b")]),
    "kaggle_t5_grpo30": ("T5: 30 GRPO steps on one subject.",
        [MEM_ON, "!python training/train_grpo.py --run k-30 --steps 30 --subject 'a sunset over mountains'", MEM_OFF,
         rollouts("k-30"), save("outputs/k-30")]),
    "kaggle_t7a_grpo100": ("T7a: long GRPO and its samples. Only if T6 chose T7a.",
        [MEM_ON, "!python training/train_grpo.py --run grpo-1 --steps 100", MEM_OFF, rollouts("grpo-1"),
         GEN.format(run="grpo-1", m="grpo") + " --adapter outputs/grpo-1/final", report("grpo-1"),
         save("outputs/grpo-1", "results/runs/grpo-1")]),
    "kaggle_t7b_sft": ("T7b: fallback SFT, not RL. Add the t3b notebook output as a second input.",
        [BASE15, "!python training/train_sft.py --source base-15b --run sft-1",
         GEN.format(run="sft-1", m="sft") + " --adapter outputs/sft-1/final", report("sft-1"),
         save("outputs/sft-1", "results/runs/sft-1")]),
}


def main() -> None:
    for name, (title, cells) in NOTEBOOKS.items():
        code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
        nb = {"cells": [{"cell_type": "markdown", "metadata": {},
                         "source": f"# {title}\nGPU T4 x2, Internet on, private dataset attached. Made by make_notebooks.py."}]
              + [code(s) for s in SETUP + cells],
              "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                           "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
        (HERE / f"{name}.ipynb").write_text(json.dumps(nb, indent=1) + "\n")
        print("wrote", name)


if __name__ == "__main__":
    main()
