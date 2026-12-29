# Base work: "Training AI to Paint with Code" and its open reproduction

All pages below were opened on 2026-12-30. Numbers are copied from the pages, not measured by us.
BibTeX keys are in [`references.bib`](references.bib).

Our paper builds on **Narreddi and Franz (2026)** [`narreddi2026painting`]. The open reproduction by
**Paniego (2026)** [`paniego2026watercolour`] gives the only public code, settings and numbers, so we lean on it
for engineering details.

---

## B1. Narreddi and Franz, "Training AI to Paint with Code" (blog, March 2026)

- URL: <https://surya.website/rling-qwen-to-paint-with-code>
- Authors: Surya Narreddi and Cameron Franz (from the BibTeX on the page). Alex Wang is credited for guidance.
- Date: the header and BibTeX say March 2026. The page metadata says 28 Dec 2026, which probably means a later edit.
  The page also promised a full technical report "June 26". We did not find that report.
- Length: about 1,200–1,300 words. Sections: My contributions, The team, How it works, Reward Functions,
  The reference pool, System prompt evolution, Progression, Closing.
- A thesis presentation video is linked. No code or dataset is linked.

### Problem
Image models are steered only by prompts, so the output is hard to edit. If the model instead writes p5.brush
code, the code is the artwork and a person can edit it. The general question is how to do RL on a subjective,
creative task where no reward can be checked the way a maths answer can.

### Model
- The page body does not name the model. The URL slug says "qwen".
- Simon Willison's post [`willison2026pelicanwatercolor`] says it was Qwen 3.5 at 35B. Paniego used
  Qwen3.5-35B-A3B. We treat "Qwen 3.5, 35B" as likely, not confirmed by the authors.

### Renderer
- p5.brush sketches are run in a sandboxed Puppeteer (headless browser) and saved as PNG.
- Render time is not reported.

### Prompt / API design
- First system prompt: about 400 lines of p5.brush API reference. The model wrote confident calls to methods that
  do not exist.
- Final system prompt: tuned with **GEPA** [`agrawal2025gepa`] for 200 iterations against a "7-shot" judge
  anchored on the author's taste. It is a strict allowlist of **eight** brush methods with no docs and no examples.
- First time 3 of 3 generations showed a visible hibiscus: after the 400-line reference was removed.

### Reward
Original rubric, nine signals: compile gate; "uses p5.brush, not plain p5" check; length ramp towards about 3,000
tokens; HPSv3 [`ma2025hpsv3`]; prompt adherence by a council of GPT-5.4 and Gemini; four quality judges
(recognisability, aesthetics, technique, depth).

Revised rubric, four parts:

| Part | Weight |
|---|---|
| compile + uses-brush gate (binary) | 0.05 |
| length check (binary) | 0.05 |
| HPSv3 | 0.30 |
| pairwise judge against the reference pool | 0.60 |

- Pairwise judge: a separate judge sees the rollout and two references sampled from the pool and says which is the
  better watercolour. Reward = share of comparisons won.
- They dropped absolute 0–10 scores because scores bunched near zero.

### Reference pool
- 581 paintings, all made by models (no human p5.brush corpus exists).
- Picked from 1,664 generations rated by hand as love / okay / nope: 117 love, 266 okay, plus 198 extra from another
  run to fill sparse colours.
- Two generation routes: an "AutoResearch" loop (Opus 4.6, GPT-5.4, Gemini 3.1 Pro iterating against reference
  photos under a VLM judge) and a larger batch on Gemini 3.1 Pro.

### RL settings and compute
- Algorithm: GRPO [`shao2024deepseekmath`].
- **Not reported:** learning rate, group size, batch, steps, KL, `scale_rewards`, LoRA rank, loss type, temperature,
  max tokens, hardware, GPU hours.

### Results
- Old rubric: plateau near reward 0.65. Outputs converged on one flat clip-art flower with five round petals.
- Diagnosis: the four quality judges and prompt adherence correlated at 0.85–0.95, so they measured one thing
  several times. Length was about a third of the reward, saturated by about step 30 and then gave no gradient.
  HPSv3 was the only term with real variance but had weight 0.10.
- New rubric: reached the old plateau about 3x faster, kept rising, and code length fell from about 13,500 tokens
  to under 2,000.

### Failure modes / reward hacking
- Mode collapse to one flower (old rubric).
- Redundant, correlated judges.
- A saturated length term.
- Invented APIs from long docs.
- The page does not use the words "reward hacking". The length term and the repeated judges are the closest cases.

### Limitations (stated or clear from the page)
- A planned reward model trained on the hand ratings was not finished; pairwise judging is still needed every step.
- Pool is model-made and rated mostly by one person. 581 images, uneven colours.
- Much slower than prompting an image model; the gain is control through code.

---

## B2. Paniego, "Training a coding model to paint watercolours with TRL and OpenEnv" (Hugging Face blog, 3 Sep 2026)

- URL: <https://huggingface.co/blog/train-to-paint-with-code>
- Relation to B1: an open engineering reproduction of Narreddi's recipe, with some deliberate changes. It says
  Narreddi's viral video was posted on 23 August and that the earlier blog covered a narrower stage (close-up
  flowers) with no open artefacts.
- Code: `02-watercolour/` in <https://github.com/adithya-s-k/HuggingEnvs> (opened). Artefacts are in the
  FineEnvs collection (B3).

### Model
- `Qwen/Qwen3.5-35B-A3B`, LoRA, bf16, gradient checkpointing.
- The trainer's default model is `Qwen/Qwen3-4B-Instruct-2507`. The post says a 4B model wrote valid sketches in
  side tests (not a trained result).

### Renderer
- p5.brush in headless Chromium on a CPU Space (software WEBGL). **69–96 s per render** against a 90 s deadline.
  The author does not know the full cause.
- 70–80% of each 15–18 minute step is rendering.

### Prompt / API
- p5.brush has 47 methods. The prompt allows 10: `scaleBrushes, noStroke, fill, noFill, fillBleed, fillTexture,
  beginShape, vertex, endShape, circle`. So only filled shapes with bleed.
- No API docs in the prompt. One addition: paint each petal 2–3 times, large pass first, then a smaller, more
  opaque pass.
- About 150 lines of JavaScript per painting. The prompt asks for 15–30 shapes; the real mean was 7–9.
- Gate rejects: does not compile, bypasses the library with plain p5, paints no real pigment, or tries to game the
  scorer (for example text on the canvas).

### Reward
| Run | pairwise judge | HPSv3 | gate | length |
|---|---|---|---|---|
| `judge-led` (original mix) | 0.60 | 0.30 | 0.05 | 0.05 |
| `hps-led` | 0.30 | 0.60 | 0.05 | 0.05 |
| `hps-only` | 0.00 | 0.90 | 0.05 | 0.05 |

- Judge: `Qwen/Qwen3-VL-30B-A3B-Instruct` through HF Inference Providers. It sees the candidate next to **four**
  pool references, in both orders. Score = share won.
- HPSv3 (open 7B preference model) runs on an A100 Space for the whole run.
- Pool: **178** paintings (82 love, 96 okay), made by GLM-5.2 (64), Kimi-K3 (57), Qwen3-Coder-Next (35),
  Qwen3.5-122B-A10B (22) from openly licensed iNaturalist hibiscus photos, with three VLM-feedback refinement
  rounds. References are drawn half love, half okay so a weak early policy still gets signal.
- **Infrastructure failures** (timeouts, dead scorer) first scored 0.0. Changed to `None`, so the rollout is left
  out of its group. About 1.5% of rollouts overall, up to 5.2% in the worst run.

### RL settings (TRL `GRPOTrainer`, HF Jobs)
- Learning rate **5e-5** (was 2e-5), `constant_with_warmup`, 5 warmup steps (was `linear`).
- `scale_rewards="none"` (was `group`).
- LoRA `target_modules="all-linear"` (a hand list reached only about 10 of 40 layers on this MoE model).
- From the trainer script (opened): LoRA `r=16` by default, `lora_alpha=2r`, dropout 0.
- 8 generations per prompt, per-device batch 1, gradient accumulation 8, max completion 8,192 tokens,
  top-p 0.95, top-k 20, 240 episodes, 110 steps (60 for `hps-only`).
- `beta` (KL) and `loss_type` are not set in the post or the config call, so they are TRL defaults
  (in current TRL docs: `beta=0.0`, `loss_type="dapo"` [`trl_grpo_docs`]). TRL version is not pinned, so the
  exact defaults used are **not known**.
- The script notes that sampling with top-p/top-k while computing log-probs on the full distribution biases the
  gradient. The author accepted this because the untruncated tail kept producing invented methods.

### Compute
- Trainer: 1x H200. About 18 h for 60 steps; about 32–35 h for 110 steps.
- HPSv3: 1x A100 Space. Environment: CPU-upgrade Space. Judge: HF inference quota.

### Results (first third → final third of training, mean reward)
| Run | steps | start → end | Δ |
|---|---|---|---|
| `hps-only` | 60 | 0.58 → 0.71 | +0.13 |
| `judge-led` | 110 | 0.45 → 0.72 | +0.27 |
| `hps-led` | 110 | 0.57 → 0.82 | +0.24 |

- Rollouts under 0.3 fell from 99 to 16 (`judge-led`) and 37 to 4 (`hps-led`).
- `hps-only`: best painting +0.034, median +0.155. Learning showed up mostly as fewer bad paintings.
- With the judge on, the best painting rose +0.12 / +0.16 and paint coverage roughly doubled
  (0.11 → 0.23, 0.13 → 0.30).
- Shape count did not track reward (correlations +0.000, −0.14, +0.07).
- Viewer's opinion only (no human study): `judge-led` most varied, `hps-led` a consistent soft wet look,
  `hps-only` most collapsed on the same colours.

### Failure modes and limits
- Flat reward curves at first. Three reward-mix changes did not help. The fix was the **trainer config**
  (lr, scheduler, `scale_rewards`, LoRA targets), not the reward.
- Reference-draw noise: some steps score low only because they drew harder rivals.
- Mode collapse to one subject, because the pool holds one flower.
- No human paintings in the pool; the pool sets what counts as quality.
- Reward partly reflects one person's taste.
- An OpenEnv client bug (cached dead websocket) was fixed upstream.
- No explicit reward hacking reported beyond what the gate blocks.

### Future work listed by the author (untested)
Multi-turn training with the render shown back; smaller models; SFT on pool sources before RL; explicit pigment
rewards; easy-to-hard reference curriculum; wider allowlist; judge consistency checks (score the same image twice);
other subjects.

---

## B3. FineEnvs "Paint with Code" collection

- URL: <https://huggingface.co/collections/FineEnvs/paint-with-code>
- Description: an RL environment where the agent paints by writing p5.brush sketches, rewarded by an aesthetic
  preference model looking at the render.
- Items (13): three GRPO adapters for Qwen3.5-35B-A3B (`watercolour-grpo-hps-only`, `-judge-led`, `-hps-led`);
  the reference pool dataset; three rollout datasets (470, 861, 872 paintings with sketch and reward by step);
  Spaces for the environment, HPSv3, a gallery, and three trackio dashboards.
- Note: Paniego's post names the organisation "HuggingEnvs" in places. The collection itself is under **FineEnvs**.

### Reference pool dataset card
- URL: <https://huggingface.co/datasets/FineEnvs/watercolour-reference-pool>
- 178 rows, one `train` split, about 40 MB. Fields include the 600x600 PNG, the p5.brush source, tier, subject,
  generator model, refinement round, raw HPSv3 score, paint coverage, gate errors, and iNaturalist photo
  licence/attribution.
- Licence: paintings and sources CC-BY-4.0. 11 rows derive from CC-BY-SA photos; filtering them leaves 167.
- The card states that what the pool contains *is* the reward function.
- Renders are not exactly reproducible (p5.brush randomness), so PNGs are shipped.

**Use for us:** the rollout datasets are a free source of real GRPO trajectories with rewards. They could be used to
study reward dynamics without our own GPU time. They are watercolour hibiscus, not Mithila.

---

## B4. p5.brush (renderer used by B1 and B2)

- URL: <https://github.com/acamposuribe/p5.brush> — MIT licence.
- Adds natural media to p5.js: 11 built-in brushes, custom brushes, hatching, "mass" tone, watercolour fills with
  `fillBleed`, flat `wash`, and vector fields that bend strokes.
- Needs p5.js 2.x and a **WEBGL** canvas (or a WebGL2 browser for the standalone build). No performance figures.
- Why it matters: WEBGL without a GPU is the reason B2's renders took 69–96 s.

---

## B5. TRL `GRPOTrainer` (the trainer we use)

- URL: <https://huggingface.co/docs/trl/main/en/grpo_trainer> (opened, main branch).
- Defaults in the current docs: `beta=0.0` (no KL; cites Open-Reasoner-Zero [`hu2025orz`]),
  `scale_rewards="group"` (options `"batch"` [`liu2025tricks`] and `False`/none [`liu2025drgrpo`]),
  `num_generations=8`, `epsilon=0.2`, `loss_type="dapo"` [`yu2025dapo`] (also `"dr_grpo"`, `"sapo"`),
  `mask_truncated_completions=False`, `max_completion_length=512`, `use_vllm=False`.
- Reward functions may return `None` to skip a sample — the mechanism Paniego used for infrastructure failures.
- Several reward functions are summed or weighted by `reward_weights`, and extra values can be logged per sample.
- **Pin the TRL version** in our runs: defaults changed between versions, and B2 did not pin.

---

## B6. Simon Willison, "Buoyant Pigment — Pelican on a Bicycle" (25 Aug 2026)

- URL: <https://simonwillison.net/2026/Aug/25/pelican-watercolor/>
- Says Narreddi used RL to get Qwen 3.5 35B to paint watercolours with p5.js, and links B1.
- Willison then asked a frontier model for a p5.js watercolour of a pelican on a bicycle. Informal, no evaluation.

---

## B7. Differences between the two posts

| | Narreddi (B1) | Paniego (B2) |
|---|---|---|
| Model | not named in the body (Qwen 3.5 35B per Willison) | Qwen3.5-35B-A3B |
| Allowlist | 8 methods, found by GEPA | 10 methods, plus a "paint each petal 2–3 times" hint |
| Judge | separate judge, **2** references per comparison | Qwen3-VL-30B-A3B, **4** references, both orders |
| Pool | 581 model paintings; love/okay + 198 colour fillers | 178 model paintings, 82 love / 96 okay, open licence |
| Reference sampling | from the pool | half love, half okay on purpose |
| Infra failures | not discussed | `None`, excluded from the group |
| RL settings | not reported | fully reported (see B2) |
| Compute | not reported | 1x H200 + A100 + CPU Space; 18–35 h |
| Artefacts | none | code, adapters, pool, rollouts, dashboards |
| Weights tested | one revised mix | three mixes |
| Evaluation | reward curves and examples | reward curves, sub-score stats, viewer opinion |

Neither post has a human rating study, held-out evaluator, second seed, or comparison against best-of-N or SFT.

---

## B8. What we keep, what we change, and why

| Topic | Keep / change | Why |
|---|---|---|
| Code as the artwork | **Keep** | It is the core idea of B1 and what makes the output editable. |
| p5.brush | **Change** to restricted SVG | B2's renders took 69–96 s with no GPU. Our SVG render is about 30 ms on a CPU. SVG is also a common, inspectable format. Mithila painting is line and flat fill, which suits SVG better than wet watercolour. |
| Short allowlist, no long docs | **Keep** | Both posts found long docs caused invented APIs. |
| GEPA prompt search | **Not now** | Costs many judge calls; could be a later baseline. |
| Model size 35B | **Change** to 1.5B–7B coder models | Fits one university GPU node with LoRA; makes the "small model" question the point. |
| Pairwise VLM judge + HPSv3 | **Change** to CLIP ViT-L/14 + reference similarity; DINOv2 held-out evaluator | No paid inference, much cheaper per image. HPSv3 is trained on general preference, not Mithila. Weaker judge is a known limitation. |
| Reference pool | **Change** to about 40 **human** Mithila paintings with clear licence | B1/B2 pools are model output. For a cultural style, real paintings by named artists must define the target. Held-out references are kept for the evaluator only. |
| Gate weight 0.05, rejects get 0 | **Keep** | Same small validity bonus; gate rejects score 0. |
| Infra failures → `None` | **Keep** | Lesson from B2; a crashed scorer must not look like a bad painting. |
| lr 5e-5, constant with warmup, `scale_rewards="none"`, `all-linear` LoRA | **Keep as start** | Only working public settings. Must be re-checked for a 1.5B model. |
| Length reward | **Drop** | B1 shows it saturated and wasted a third of the reward. |
| Correlated judges | **Avoid** | B1's main lesson. We should log correlations between our sub-scores. |
| Coverage term | **Keep, as a multiplier** | B2 found coverage rose with judge reward; our multiplier only blocks near-blank images. |
| Single subject | **Change** to many subjects (fish, peacock, lotus, sun, wedding scene…) with held-out subjects | B2's mode collapse came from one subject in the pool. |
| Evaluation | **Add** baselines (base, best-of-N, SFT), held-out DINOv2 evaluator, blind human ratings, ideally Mithila artists | Neither post had these. |
| Seeds | **Add** at least 2–3 seeds if HPC time allows | Neither post reports more than one run per mix. |
