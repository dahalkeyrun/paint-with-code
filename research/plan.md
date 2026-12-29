# Research plan: painting Mithila with code

Written 2026-12-30. Replaces the oil-landscape schedule in `docs/03-plan.md`. Status: **draft; rewards and subjects are frozen when the first real run starts.**
Entry numbers such as c3 refer to [related-work.md](literature/related-work.md); S-numbers to [sources.csv](mithila/sources.csv).

## 1. The study in short
**Base work.** Narreddi and Franz trained a language model to paint one watercolour subject by writing code, with a judge comparing
each picture to references ([log](literature/base-work.md)). Paniego published an open version with settings we can copy.

**Problem.** That approach was shown on one Western subject, with references made by other AI models. We found little generative work on Mithila
painting, and none where Mithila artists judged the output or shaped the reward (searches: [gaps](literature/gaps-and-novelty.md)).

**Main question.** Can reinforcement learning teach a code-writing model to follow the visual rules of Mithila painting, using a small set of
credited human paintings, and do people, and later Mithila artists, agree that it improved?

| | Question | Compared |
|---|---|---|
| RQ1 | Does RL beat simply sampling more? | base, best-of-N with the same number of samples, GRPO |
| RQ2 | Do checkable Mithila rules help, and how does the model cheat them? | judge only, rules only, judge + rules |
| RQ3 | Which automatic score agrees best with people? | CLIP, judge, rules, DINOv2 against blind choices |

**What is new (as far as our searches show):** (1) rewards built from the rules of a traditional art, with a record of how they are cheated;
(2) later, evaluation by Mithila artists. Google Scholar was not searched: do that before claiming novelty in the paper.
**What is not new:** GRPO for SVG (c1), rewards computed on code, supervised training before RL.

## 2. What we keep from the base work and what we change
| Part | Base work | Ours | Why |
|---|---|---|---|
| Idea | model writes code, picture is judged, GRPO | same | this is the base |
| Model | Qwen 3.5 35B, according to Willison; the post does not name it | Qwen/Qwen3.5-35B-A3B | named in the open version |
| Code | p5.brush in a browser, 69-96 s per picture in the open version | SVG, about 0.03 s | speed; flat colour and outlines suit Mithila |
| References | 581 AI-made pictures | credited human Mithila paintings | culture, credit |
| Reward | 0.05 valid, 0.05 length, 0.30 HPSv3, 0.60 judge | 0.05 valid, 0.05 shape count, 0.20 subject, 0.70 split by arm (section 4) | HPSv3 follows general taste, not Mithila |
| Evaluation | reward and pictures | held-out score, blind ratings, artists | reward alone proves nothing |

## 3. Data
- One table holds every label and credit: [data/curation/mithila.csv](../data/curation/mithila.csv). Credits for readers: [CREDITS.md](images/CREDITS.md).
- 36 paintings kept, 26 for training and 10 held out. 8 have a named artist or studio (Bharti Dayal, Bhuvana Meenakshi, Janakpur Art, Sunaina Thakur); for the other 28 the source gives no name. 3 are recorded as made in Nepal.
- The split is **by artist or collection**, so none is in both. Labels were made by eye by an AI agent and still need a person's check.
- Every image needs artist, source and licence. A photo licence may not cover the painting in it.
- Best source: works in Janakpur, photographed with the artists' written permission.
- Subjects, train: fish, peacock, elephant, sun with a face, lotus, tree with leaves. Held out: turtle, bird on a branch.

## 4. Reward
Arms, fixed before the first real run. Each also gets 0.05 for valid SVG, 0.05 for enough shapes and 0.20 for the subject (CLIP).
Subject is in every arm because rules alone cannot tell a fish from random dots. Code: `src/paintcode/{rules,judge,arms}.py`.

| Arm | Judge | Rules |
|---|---|---|
| judge, closest to the base work | 0.70 | 0 |
| rules | 0 | 0.70 |
| both | 0.35 | 0.35 |

**Judge.** A vision-language model sees the new picture and references in both orders. Score = share of comparisons won. The open version
used Qwen3-VL-30B-A3B-Instruct through a paid service; we run Qwen3-VL-8B-Instruct ourselves. It must first pass section 6, step 3.

**Rules**, from [documents.md](mithila/documents.md) section 8:

| Rule | Measured by | Likely cheat | Counter-check |
|---|---|---|---|
| Border | closed patterned band on all four sides | one thick frame | needs repeated shapes in the band |
| Black outline | share of filled shapes with a dark edge | black everywhere | cap on dark area |
| Little empty space | largest plain background area | random dots | judge and subject score |
| Flat colour | small set of strong colours | one-colour picture | minimum number of colours |

Checked without a model on 2026-12-30: held-out paintings average 0.853, the best cheat 0.512. **Known hack:** a good border with random
dots inside scores 1.000. The rules also cannot separate Gond paintings from Mithila well (0.62-0.83).
No symmetry rule: one source says the art lacks symmetry (i9).

## 5. Experiments
| Run | Model | Seeds | Size |
|---|---|---|---|
| E0 base | untrained | 1 | 16 pictures x 8 subjects |
| E1 best-of-N | untrained | 1 | same number of samples as one GRPO run (880) |
| E2 GRPO, judge | trained | 3 | 110 steps x 8 pictures |
| E3 GRPO, rules | trained | 3 | same |
| E4 GRPO, both | trained | 3 | same |

If time is left: supervised training first; reusable motifs (`defs`, `use`); a small Qwen for comparison.
Start with one seed of "both" and look at the pictures. Run the rest only if training is stable.
Settings from the open version: LoRA on all linear layers, learning rate 5e-5, constant with 5 warmup steps, `scale_rewards="none"`.
Compute: 10-15 H200 hours for a quick look, about 100-180 for everything; days per machine are in [hpc/README.md](../hpc/README.md).

## 6. Steps and when to stop
| Step | Where | Done when | If it fails |
|---|---|---|---|
| 1 References, labels, credits | laptop | done: see section 3; a person still has to check the labels | |
| 2 Code: rules, judge, rewards, training, job files | laptop | done: tests pass; nothing has run on a GPU | |
| 3 `validate` | HPC | paintings and drawings rank above cheats with CLIP and the judge | fix or drop that score **now**, not later |
| 4 10 training steps | HPC | memory, minutes per step, LoRA reaches all layers, resume works | more GPUs, 4-bit, or a smaller Qwen |
| 5 Pictures from the untrained model, then freeze | HPC | half or more valid; prompt, rules and judge locked | one prompt fix, then repeat |
| 6 Quick look: "both", 1 seed | HPC | reward up, valid rate steady | stop; report as a negative result |
| 7 Friends rate blind pairs | web app | trained pictures are chosen more often than untrained ones | look at the cheats, do not tune on the ratings |
| 8 Other rewards and seeds | HPC | 9 runs finished, none deleted | report fewer seeds |
| 9 Show to Mithila artists | people | see section 7 | |
| 10 Paper | laptop | every number traced to a file | |

## 7. Evaluation
1. Valid rate and reward, on train and held-out subjects separately.
2. Held-out DINOv2 score, never used in training.
3. Copy check: distance to the nearest training reference.
4. Blind pairs rated by us and friends in the web app (Rate page). This judges look and feel, not authenticity.
5. Later, Mithila artists, 3-5: blind pairs, a short form (border, line, filling, colour, motif, "would you call this Mithila?") and an interview.
6. Cheating record: pictures with high reward that people rate low, saved at steps 0, 30, 60, 110.

Report counts and all seeds. With 3-5 artists, describe what they said; do not claim statistical significance.

## 8. Credit and respect
Credit every reference artist; write "unknown" where the source gives no name. Label outputs as machine-made, never as authentic Mithila art,
and do not sell them. Artists who judge later give consent and get credit and fair pay.
We found no source giving a measurable difference between Nepali and Indian Mithila work, so claim Nepali **references and evaluators**,
not a uniquely Nepali style learned by the model.

## 9. Main risks
| Risk | Plan |
|---|---|
| The 35B model does not fit the available GPU | step 5 decides early |
| Too few licensed images | ask Janakpur artists for more |
| Rules are cheated | that is RQ2; record and report it |
| RL is no better than sampling | valid result; report it |
| Similar work appears | repeat the search before submission |

## 10. Paper
Working title: **"From Watercolour to Mithila: Learning to Paint a Living Tradition with Code"**.
Order: introduction (base work and gap), Mithila painting, related work, method, score tests, experiments, artist evaluation, cheating record, ethics, limits.
Possible venues, dates found by the literature agent and to be re-checked: ICCC 2027 (paper 1 March 2027, probably too soon),
C3NLP at ACL 2027 (25 April 2027, realistic for a pilot), NeurIPS Creative AI (mid-2027, call not published when checked).

## 11. Still open
1. GPU model, number and memory; scheduler; longest job (`hpc/probe.sh` answers this).
2. A person's check of the labels and split in `data/curation/mithila.csv`.
3. Paper target.
