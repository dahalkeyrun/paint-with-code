# 8. Reference work compared with ours

| | Narreddi (original) | Paniego (open reproduction) | This project |
|---|---|---|---|
| Subject | hibiscus watercolour | hibiscus watercolour | oil landscapes |
| Code | p5.brush JavaScript | p5.brush JavaScript | restricted SVG |
| Model | Qwen 3.5 35B (per Simon Willison) | Qwen3.5-35B-A3B | Qwen2.5-Coder-1.5B |
| Hardware | not checked | H200, plus A100 for the scorer | free T4 planned |
| Judge | pairwise judge + HPSv3 | Qwen3-VL-30B pairwise + HPSv3 | CLIP ViT-L/14 |
| References | 581 rated model paintings | 178 rated model paintings | 64 CC0 human paintings |
| Result | published | reward rose in 3 runs | none yet |

Lessons we reuse
- A short allowlist works better than long API documentation (both authors).
- Paniego's working settings: learning rate 5e-5, constant schedule with warmup, `scale_rewards="none"`, `all-linear` LoRA.
- Infrastructure failures must not become reward 0 (Paniego).
- The reference pool decides what the model is pushed towards.

Where ours is weaker: smaller model, weaker judge, fewer steps, one seed. A pairwise judge may follow taste better than CLIP.

Sources: [Narreddi](https://surya.website/rling-qwen-to-paint-with-code), [Paniego](https://huggingface.co/blog/train-to-paint-with-code),
[collection](https://huggingface.co/collections/FineEnvs/paint-with-code), [Willison](https://simonwillison.net/2026/Aug/25/pelican-watercolor/).
