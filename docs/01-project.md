# 1. What the project is

## Question
Can reinforcement learning improve a small coding model at painting in one style, using free compute?

## How it works
1. The prompt asks for a subject, for example "a river through a green valley".
2. Qwen2.5-Coder-1.5B writes SVG code.
3. The **gate** checks the code. Unsafe or broken code gets reward 0.
4. The **renderer** draws it (about 30 ms). This flat picture is scored.
5. The **scorer** gives three numbers: style, subject and similarity to real paintings.
6. **GRPO** compares 8 attempts and makes the better ones more likely.
7. For people to look at, a fixed oil texture is added. It is never scored.

## Words
| Word | Meaning |
|---|---|
| Base | the model before training |
| Best-of-N | make N paintings and keep the best-scored one; the model does not learn |
| SFT | training by copying good examples |
| RL / GRPO | training from scores on the model's own attempts |
| LoRA | training a small add-on instead of the whole model |
| Held-out | data never used for training, kept for a fair test |
| Reward hacking | getting a high score without making a good picture |

## Why these choices
| Choice | Reason |
|---|---|
| SVG, not p5.brush | no browser, about 30 ms; the reference work needed 69-96 s per render |
| Oil landscapes | many CC0 images, and simple shapes suit landscapes |
| 1.5B model | Apache-2.0 and should fit a free T4 (not yet measured) |
| CLIP ViT-L/14 | the smallest of three CLIP sizes that passed all checks |
| Score the flat picture | texture made even clipart score as painted |

## What we may claim
- If GRPO beats the baselines on held-out score **and** blind ratings: "in this pilot, GRPO improved ...".
- With one seed, say "pilot" and do not claim it always works.
- "Works for other styles" only if a second style is really run. Otherwise: "designed to be retargeted".
- Never claim authentic oil or Nepali art, or that the model learned brush texture.

The original idea file is [`idea.md`](../idea.md). Note: it is a Python script holding Markdown text, and it credits
the Hugging Face article to Narreddi. That article is Sergio Paniego's reproduction.
