# 4. The scorer

`reward = 0` if the gate rejects the code. Otherwise
`0.05 + 0.95 x (0.4 style + 0.4 subject + 0.2 reference) x min(1, coverage / 0.15)`.

| Signal | How | Known weakness |
|---|---|---|
| style | CLIP: oil landscape prompts against the strongest negative prompt | can be fooled by textures it likes |
| subject | asked subject against the median other subject or the strongest negative | "field" and "valley" are close |
| reference | mean of the 5 most similar train paintings | similarity is not quality |
| coverage | pixels that differ from the main colour | only blocks nearly blank pictures |

The weights are a choice, not a finding. They have not been fitted to human ratings.

## Tests (pass criteria fixed before the first run)
| Attempt | Setup | C1 | C2 | C3 | C4 |
|---|---|---|---|---|---|
| 1 | ViT-B/32, textured picture | pass | pass | **fail** | pass |
| 2 | ViT-B/32, flat picture | **fail** | pass | pass | pass |
| 3 | ViT-B/16, flat picture | **fail** | pass | **fail** | pass |
| 4, chosen | ViT-L/14, flat picture | pass | pass | pass | pass |

C1 every cheat below every landscape. C2 own subject beats at least 4 of 5 others. C3 clipart below the painted version.
C4 real paintings more painterly than cheats.

Because the scorer was chosen on these 14 drawings, C1 and C3 were repeated on three new seeds: all passed, but the gap
was small for seed 2 (0.461 against 0.398). The drawing types are the same, so this is a weak check.
Files: `results/reports/*.json`. The real test is T4 in the plan.

## Earlier mistakes, kept for the record
- Similarity to references alone was fooled: an empty border beat a real attempt (first Mithila test).
- About 70 ms per image was reported for CLIP ViT-B/32. The chosen ViT-L/14 takes about 500 ms on the laptop.
- CSD was suggested as an independent evaluator. It is built from CLIP ViT-L/14, so it is not independent. DINOv2 is used.
