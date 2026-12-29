# Paint with code

A language model paints **Mithila** pictures by writing SVG drawing code. The code becomes a picture, the picture is
compared with real Mithila paintings, and reinforcement learning (GRPO) uses that score to improve the model.
Oil landscapes were the first test style and still work.

Plan: [research/plan.md](research/plan.md). Running on a GPU cluster: [hpc/README.md](hpc/README.md).
Thanks to the artists of our reference paintings: [credits](research/images/CREDITS.md).
**Status: everything except the GPU part is ready and tested. No model has been trained yet.** See [docs/02-progress.md](docs/02-progress.md).

```
prompt -> small coding model -> SVG code -> safety gate -> render (flat) -> judge, rules, CLIP -> reward
                ^                                              |                              |
                |                                              +-> web app                    |
                +------------------------------ GRPO update <---------------------------------+
```

## The work this follows

| Reference work (watercolour) | Our hand-coded test drawing (oil texture) |
|---|---|
| <img src="docs/images/reference_work_example.png" width="300" alt="White hibiscus watercolour made from code"> | <img src="docs/images/handcoded_sunset.png" width="300" alt="Sunset drawn with SVG strokes"> |
| A reference painting written as p5.brush code by GLM-5.2, from the [watercolour reference pool](https://huggingface.co/datasets/FineEnvs/watercolour-reference-pool) published by FineEnvs (CC BY 4.0). Shown unchanged. | Written by hand to test the scorer. **Not model output.** |

- Original idea: **Surya Narreddi**, with Cameron Franz and Alex Wang, [Training AI to Paint with Code](https://surya.website/rling-qwen-to-paint-with-code)
- Open reproduction: **Sergio Paniego**, [Training a coding model to paint watercolours](https://huggingface.co/blog/train-to-paint-with-code)
- Drawing library they used: [p5.brush](https://github.com/acamposuribe/p5.brush) by Alejandro Campos Uribe

Our code is written separately and is much smaller: [comparison](docs/08-reference-work.md).

## Run it

Needs [uv](https://docs.astral.sh/uv/). No GPU is needed for the app. First use downloads about 2 GB of models.

```bash
uv sync --all-extras
uv run pytest                      # 93 tests
uv run python -m web.app           # open http://127.0.0.1:8000
```

![Web app](docs/images/app_gallery.png)

The app has a gallery, a method comparison, a page to score SVG code or an uploaded image,
scorer test results, the reference paintings, and blind human rating.

**Diagrams:** [what happens after what, who does what, and when](docs/10-architecture.md)

## Where things are

| Path | What |
|---|---|
| `src/paintcode/` | gate, renderer, scorer, reward, storage |
| `scripts/` | download references, validate, generate, evaluate |
| `training/` | GRPO and SFT, one Kaggle notebook per task |
| `web/` | FastAPI app |
| `data/references/` | curated paintings with a licence manifest |
| `domains/` | one JSON file per painting style |
| `results/` | reports and runs |
| `docs/` | start at [docs/01-project.md](docs/01-project.md), then the [plan](docs/03-plan.md) |
| `AGENTS.md` | rules for AI agents; every main folder has its own. Handing work to another agent: [handbook](docs/09-agent-handbook.md) |

## Honest limits

- The oil texture is added by the renderer, so it is not evidence of learning. Only the flat drawing is scored.
- The score is a proxy for taste. A higher reward alone proves nothing.
- GRPO has run for one step on a GPU, with learning rate 0 (warmup). Learning is not shown yet.

## Licences

Oil references are CC0 from the [Cleveland Museum of Art](https://www.clevelandart.org/open-access); see
`data/references/oil_landscape/manifest.csv`. The example image above is CC BY 4.0. This project's own code has no licence yet.
