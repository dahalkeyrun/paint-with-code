# Related work

How this list was built (2026-12-30):
- Every arXiv entry was checked against the arXiv API (title, authors, date, authors' venue comment). Summaries are
  our paraphrase of the abstract; we did **not** read every full paper. Where a summary comes from less than the
  abstract, the entry says so.
- Non-arXiv entries were checked on Crossref (DOI record) or on the official page.
- Venues marked "(arXiv comment)" are what the authors wrote on arXiv; they were not checked on the venue site.
- Author lists are shortened here; the full list is in [`references.bib`](references.bib) under the key shown.
- "Our project" = a 1.5B–7B coder LM writing restricted SVG in the Mithila style, safety gate, CLIP ViT-L/14 reward,
  DINOv2 held-out evaluator, GRPO with LoRA (TRL), about 40 reference paintings.

Entry counts (numbered entries): a 16 · b 12 · c 16 · d 15 · e 14 · f 9 · g 13 · h 7 · i 14 · j 18 · k 8 = **142**.
Some entries hold two references (d9, e14, g7); `references.bib` has 152 records including the base work.

---

## a. Language models and other models that generate SVG / vector graphics

**a1. StarVector.** Rodriguez, J. A., Puri, A., Agarwal, S., et al. "StarVector: Generating Scalable Vector Graphics
Code from Images and Text." arXiv:2312.11556, 2023. <https://arxiv.org/abs/2312.11556> `rodriguez2023starvector`
- A multimodal LLM that writes SVG code directly, from an image or text. Uses SVG primitives (not only paths) for
  compact output. Comes with a large SVG dataset and benchmark.
- Borrow: treating SVG as code that an LM writes token by token; using primitives beyond `<path>`.
- Differ: StarVector is trained with SFT on large paired data; we have no Mithila SVG data and use RL from a pixel reward.

**a2. OmniSVG.** Yang, Y., Cheng, W., Chen, S., et al. "OmniSVG: A Unified Scalable Vector Graphics Generation
Model." arXiv:2504.06263, 2025. <https://arxiv.org/abs/2504.06263> `yang2025omnisvg`
- Builds on a pre-trained VLM and parameterises SVG commands as tokens to generate complex SVG from text, image or
  character references. Targets more than monochrome icons.
- Borrow: evidence that open VLM/LM backbones can be adapted to complex colour SVG.
- Differ: needs a large curated SVG corpus and custom tokens; we keep the plain text tokenizer and a tiny allowlist.

**a3. LLM4SVG.** Xing, X., Hu, J., Liang, G., et al. "Empowering LLMs to Understand and Generate Complex Vector
Graphics." arXiv:2412.11102, 2024; CVPR 2025 (arXiv comment). <https://arxiv.org/abs/2412.11102> `xing2024llm4svg`
- Notes that LLMs hallucinate vector primitives and ignore drawing order, causing occlusion. Adds semantic SVG tokens
  and training data so LLMs model render order.
- Borrow: drawing order matters (border and background first, motifs on top) — relevant to Mithila layering.
- Differ: SFT with new tokens; we keep plain SVG text and use RL.

**a4. Chat2SVG.** Wu, R., Su, W., Liao, J. "Chat2SVG: Vector Graphics Generation with Large Language Models and
Image Diffusion Models." arXiv:2411.16602, 2024. <https://arxiv.org/abs/2411.16602> `wu2024chat2svg`
- An LLM drafts an SVG template from simple shapes; a diffusion model then guides refinement of detail and shape.
- Borrow: "LLM writes structure, something else checks the look" — similar to our LM + visual scorer split.
- Differ: Chat2SVG optimises each output at test time; we update model weights so the policy itself improves.

**a5. IconShop.** Wu, R., Su, W., Ma, K., et al. "IconShop: Text-Guided Vector Icon Synthesis with Autoregressive
Transformers." arXiv:2304.14400, 2023. <https://arxiv.org/abs/2304.14400> `wu2023iconshop`
- An autoregressive transformer trained on tokenised SVG icons and text, for text-to-icon generation.
- Borrow: autoregressive SVG generation is feasible at small scale.
- Differ: monochrome icons, supervised; we want coloured, filled folk paintings with no paired data.

**a6. StrokeNUWA.** Tang, Z., Wu, C., Zhang, Z., et al. "StrokeNUWA: Tokenizing Strokes for Vector Graphic
Synthesis." arXiv:2401.17093, 2024. <https://arxiv.org/abs/2401.17093> `tang2024strokenuwa`
- Proposes "stroke tokens" from vector graphics as a more semantic image representation for LLMs.
- Borrow: the argument that strokes carry visual meaning — Mithila is a line-first art.
- Differ: learned tokenizer; we use raw SVG text.

**a7. SVGen.** Wang, F., Zhao, Z., Liu, Y., et al. "SVGen: Interpretable Vector Graphics Generation with Large
Language Models." arXiv:2508.09168, 2025. <https://arxiv.org/abs/2508.09168> `wang2025svgen`
- Releases SVG-1M (text–SVG pairs, some with chain-of-thought) and an end-to-end text-to-SVG model trained with
  curriculum learning and RL.
- Borrow: curriculum + RL on SVG; structural "integrity" style rewards (per a web search summary; not read in full).
- Differ: large paired corpus and general icons; we target one cultural style with ~40 references.

**a8. Reason-SVG.** Xing, X., Xue, Z., Guan, Y., et al. "Reason-SVG: Enhancing Structured Reasoning for Vector
Graphics Generation with Reinforcement Learning." arXiv:2505.24499, 2025; CVPR 2026 (arXiv comment).
<https://arxiv.org/abs/2505.24499> `xing2025reasonsvg`
- "Drawing-with-Thought" reasoning before SVG, SFT on 10k examples, then GRPO with a hybrid reward (reasoning,
  structural validity, semantic alignment, visual quality).
- Borrow: SFT then GRPO; a hybrid reward mixing validity and visual terms.
- Differ: general subjects and a large SFT set; no style/cultural target.

**a9. DeepSVG.** Carlier, A., Danelljan, M., Alahi, A., Timofte, R. "DeepSVG: A Hierarchical Generative Network for
Vector Graphics Animation." arXiv:2007.11301, 2020; NeurIPS 2020 (arXiv comment). <https://arxiv.org/abs/2007.11301>
`carlier2020deepsvg`
- A hierarchical transformer VAE over SVG commands, separating shape-level and command-level structure.
- Borrow: SVG has a natural hierarchy (groups of paths) — supports a reward on structure.
- Differ: a dedicated generative network, not an LLM; icons only.

**a10. SketchAgent.** Vinker, Y., Rott Shaham, T., Zheng, K., et al. "SketchAgent: Language-Driven Sequential Sketch
Generation." arXiv:2411.17673, 2024. <https://arxiv.org/abs/2411.17673> `vinker2024sketchagent`
- Prompts an off-the-shelf multimodal LLM to draw sketches stroke by stroke through a simple drawing language,
  without training.
- Borrow: a small custom drawing language works better than raw coordinates — matches our allowlist idea.
- Differ: no training; we train a small model.

**a11. VDLM.** Wang, Z., Hsu, J., Wang, X., et al. "Visually Descriptive Language Model for Vector Graphics
Reasoning." arXiv:2404.06479, 2024; TMLR 2025. <https://arxiv.org/abs/2404.06479> `wang2024vdlm`
- Converts images to SVG and then to an intermediate shape description so an LLM can reason about vector images.
- Borrow: shape-level descriptions of SVG can feed a code-level reward (count motifs, borders).
- Differ: understanding, not generation.

**a12. SVGFusion.** Xing, X., Hu, J., Xue, Z., et al. "SVGFusion: A VAE-Diffusion Transformer for Vector Graphic
Generation." arXiv:2412.10437, 2024. <https://arxiv.org/abs/2412.10437> `xing2024svgfusion`
- A VAE plus diffusion transformer in a learned SVG latent space for text-to-SVG.
- Borrow: a reference for non-LLM SVG generators as a possible comparison.
- Differ: diffusion in latent space; ours is an LM writing code.

**a13. NeuralSVG.** Polaczek, S., Alaluf, Y., Richardson, E., et al. "NeuralSVG: An Implicit Representation for
Text-to-Vector Generation." arXiv:2501.03992, 2025. <https://arxiv.org/abs/2501.03992> `polaczek2025neuralsvg`
- Encodes a layered SVG in a small network, optimised per prompt with score distillation, to keep shapes few and layered.
- Borrow: layered, compact SVG is a quality goal in itself.
- Differ: per-prompt optimisation; no reusable policy.

**a14. Im2Vec.** Reddy, P., Gharbi, M., Lukac, M., Mitra, N. J. "Im2Vec: Synthesizing Vector Graphics without Vector
Supervision." arXiv:2102.02798, 2021. <https://arxiv.org/abs/2102.02798> `reddy2021im2vec`
- Learns to generate vector graphics using only raster images and a differentiable rasteriser.
- Borrow: learning vector output from raster-only supervision — our case too (Mithila references are photos).
- Differ: differentiable training of a decoder; we use non-differentiable RL.

**a15. Sparks of AGI.** Bubeck, S., Chandrasekaran, V., Eldan, R., et al. "Sparks of Artificial General Intelligence:
Early experiments with GPT-4." arXiv:2303.12712, 2023. <https://arxiv.org/abs/2303.12712> `bubeck2023sparks`
- A broad report on GPT-4; it includes informal tests of drawing with code (TikZ/SVG).
- Borrow: informal motivation that LMs can "draw" through code.
- Differ: anecdotal; no training or measurement.

**a16. CTRL-S.** Wang, H., Wei, Q., Ma, Q., et al. "Reliable Reasoning in SVG-LLMs via Multi-Task Multi-Reward
Reinforcement Learning." arXiv:2603.16189, 2026. <https://arxiv.org/abs/2603.16189> `wang2026ctrls`
- Chain-of-thought SVG generation with a 145K dataset, group-level structured SVG, then GRPO with DINO, image–text,
  format and **code-efficiency** rewards.
- Borrow: proof that code-level rewards (efficiency) can be mixed with visual rewards in GRPO.
- Differ: general tasks; efficiency is not a style rule. Closest prior for our code-level reward idea (see gaps file).

---

## b. Optimisation-based vector drawing

**b1. DiffVG.** Li, T.-M., Lukáč, M., Gharbi, M., Ragan-Kelley, J. "Differentiable Vector Graphics Rasterization for
Editing and Learning." ACM Transactions on Graphics 39, 2020. <https://doi.org/10.1145/3414685.3417871> `li2020diffvg`
- A differentiable rasteriser so pixel losses can move SVG control points and colours.
- Borrow: the base of most optimisation methods below; a possible later "repair" step.
- Differ: we do not need gradients through the renderer; RL treats it as a black box.

**b2. CLIPDraw.** Frans, K., Soros, L. B., Witkowski, O. "CLIPDraw: Exploring Text-to-Drawing Synthesis through
Language-Image Encoders." arXiv:2106.14843, 2021. <https://arxiv.org/abs/2106.14843> `frans2021clipdraw`
- Optimises random Bézier strokes through DiffVG to maximise CLIP similarity to a text prompt.
- Borrow: CLIP as the pixel score for vector drawings; vector strokes bias results toward simple, recognisable shapes.
- Differ: per-image optimisation, no model learns; we optimise a policy.

**b3. VectorFusion.** Jain, A., Xie, A., Abbeel, P. "VectorFusion: Text-to-SVG by Abstracting Pixel-Based Diffusion
Models." arXiv:2211.11319, 2022. <https://ajayj.com/vectorfusion> · <https://arxiv.org/abs/2211.11319> `jain2022vectorfusion`
- Uses score distillation from a pixel diffusion model to optimise SVG paths for a text prompt.
- Borrow: diffusion priors as a richer signal than CLIP — a possible future reward.
- Differ: test-time optimisation; heavy GPU use per image.

**b4. SVGDreamer.** Xing, X., Zhou, H., Wang, C., et al. "SVGDreamer: Text Guided SVG Generation with Diffusion
Model." arXiv:2312.16476, 2023; CVPR 2024 (arXiv comment). <https://arxiv.org/abs/2312.16476> `xing2023svgdreamer`
- Improves score-distillation SVG with semantic-driven decomposition and particle-based optimisation for diversity
  and editability.
- Borrow: separating foreground objects and background — matches Mithila figure/border layout.
- Differ: optimisation, not a trained code writer.

**b5. LIVE.** Ma, X., Zhou, Y., Xu, X., et al. "Towards Layer-wise Image Vectorization." arXiv:2206.04655, 2022;
CVPR 2022 oral (arXiv comment). <https://arxiv.org/abs/2206.04655> `ma2022live`
- Vectorises a raster image layer by layer, adding paths progressively.
- Borrow: a way to turn our reference photos into SVG for an SFT warm-start or for code-level statistics.
- Differ: reconstruction, not generation.

**b6. CLIPasso.** Vinker, Y., Pajouheshgar, E., Bo, J. Y., et al. "CLIPasso: Semantically-Aware Object Sketching."
arXiv:2202.05822, 2022. <https://arxiv.org/abs/2202.05822> `vinker2022clipasso`
- Turns a photo into a sketch with a few strokes, using a CLIP-based geometric and semantic loss.
- Borrow: abstraction with few strokes is still recognisable — supports a budget on shape count.
- Differ: per-image optimisation from a photo.

**b7. Word-As-Image.** Iluz, S., Vinker, Y., Hertz, A., et al. "Word-As-Image for Semantic Typography."
arXiv:2303.01818, 2023. <https://arxiv.org/abs/2303.01818> `iluz2023wordasimage`
- Deforms letter outlines with score distillation to illustrate a word's meaning while keeping it legible.
- Borrow: combining a learned visual loss with hand-made geometric constraints — our rule + CLIP mix.
- Differ: fonts, per-word optimisation.

**b8. StyleCLIPDraw.** Schaldenbrand, P., Liu, Z., Oh, J. "StyleCLIPDraw: Coupling Content and Style in
Text-to-Drawing Synthesis." arXiv:2111.03133, 2021. <https://arxiv.org/abs/2111.03133> `schaldenbrand2021styleclipdraw`
- Adds a style loss from a style image to CLIPDraw so strokes follow both text and a reference style.
- Borrow: "content from text, style from reference image" — the same split as our subject and reference scores.
- Differ: one style image, per-drawing optimisation.

**b9. Text-to-Vector with Neural Path Representation.** Zhang, P., Zhao, N., Liao, J. arXiv:2405.10317, 2024;
SIGGRAPH 2024 (arXiv comment). <https://arxiv.org/abs/2405.10317> `zhang2024t2vnpr`
- Learns a path latent space with geometric constraints so optimised paths stay smooth and do not self-intersect.
- Borrow: geometric regularity is checkable — a candidate rule reward (no self-intersection, closed fills).
- Differ: optimisation.

**b10. Learning to Paint.** Huang, Z., Heng, W., Zhou, S. "Learning to Paint With Model-based Deep Reinforcement
Learning." arXiv:1903.04411, 2019; ICCV 2019 (arXiv comment). <https://arxiv.org/abs/1903.04411> `huang2019learningtopaint`
- An RL agent places strokes to reproduce a target image, using a neural renderer.
- Borrow: an early "RL paints with strokes" baseline to cite.
- Differ: reconstructs a given image; no language model, no style target.

**b11. SPIRAL.** Ganin, Y., Kulkarni, T., Babuschkin, I., et al. "Synthesizing Programs for Images using Reinforced
Adversarial Learning." arXiv:1804.01118, 2018. <https://arxiv.org/abs/1804.01118> `ganin2018spiral`
- An agent writes drawing programs for a painting engine and is rewarded by a GAN discriminator.
- Borrow: the closest early idea to ours — RL writes a program, a learned critic judges the render. A discriminator
  trained on our 40 references is a possible reward variant.
- Differ: no language model; small canvases; adversarial reward.

**b12. Stylized Neural Painting.** Zou, Z., Shi, T., Qiu, S., et al. "Stylized Neural Painting." arXiv:2011.08114,
2020. <https://arxiv.org/abs/2011.08114> `zou2020stylizedneuralpainting`
- Produces sequences of brush-stroke parameters that recreate an image, with optional style transfer.
- Borrow: stroke parameters as an editable output.
- Differ: optimisation to a target image.

---

## c. RL with rendering or visual rewards for code and graphics

**c1. RLRF.** Rodriguez, J. A., Zhang, H., Puri, A., et al. "Rendering-Aware Reinforcement Learning for Vector
Graphics Generation." arXiv:2505.20793, 2025. <https://arxiv.org/abs/2505.20793> `rodriguez2025rlrf`
- RL from rendering feedback for SVG: render each rollout, compare to the input image, reward fidelity, semantics and
  code efficiency. Beats SFT.
- Borrow: the render-then-score loop and a code-length/efficiency term.
- Differ: image-to-SVG with a ground-truth image per prompt; we have no target image, only a style pool.

**c2. Symbolic Graphics Programming with LLMs.** Chen, Y., Zhang, H., Huang, Y., et al. arXiv:2509.05208, 2025;
TMLR (arXiv comment). <https://arxiv.org/abs/2509.05208> `chen2025sgpllm`
- Introduces SGP-GenBench and RL with verifiable rewards for text-to-SVG: a format gate plus SigLIP text–image and
  DINO image–image rewards on Qwen-2.5-7B. RL leads to finer decomposition into primitives.
- Borrow: the closest recipe to ours (gate + vision-encoder rewards + GRPO-style RL on a 7B coder).
- Differ: general subjects and no style target; we add a cultural style pool and rule rewards.

**c3. RULER.** Ran, H., Zheng, Y., Zhang, Y., Lin, K. Q. "RULER: Instance-aware Rubric Rewards for SVG Generation."
arXiv:2609.25270, 2026. <https://arxiv.org/abs/2609.25270> `ran2026ruler`
- Argues CLIP and aesthetic scores transfer poorly to stylised vector art and get hacked as RL rewards. Builds a
  six-item rubric per instruction (semantic, visual, stylistic), scored by a VLM judge, optimised with GRPO.
- Borrow: rubrics beat scalar CLIP; log per-item scores. Strong evidence for our worry about CLIP hacking.
- Differ: rubric is judged by a VLM from text; ours would be *programmatic* rules from Mithila grammar.

**c4. GeoSVG-RL.** Li, S., Cai, Y., Chen, H., Wang, Y. "GeoSVG-RL: Geometry-Aware Reinforcement Learning for
Layout-Constrained Text-to-SVG Diagram Generation." arXiv:2605.25447, 2026. <https://arxiv.org/abs/2605.25447> `li2026geosvgrl`
- GRPO with rewards computed by executable geometric checks (validity, canvas fit, anchors, text containment, graph
  consistency, code cleanliness), after a supervised warm-start.
- Borrow: rule-based, executable rewards on SVG; warm-start then GRPO.
- Differ: diagrams with exact rules; our rules describe an art style and are softer.

**c5. IR4RL.** Kaduri, O., Feingold, K., Isola, P., Dekel, T. "IR4RL: Reinforcement Learning from Intermediate Renders
for Image-to-Code Generation." arXiv:2609.34587, 2026. <https://arxiv.org/abs/2609.34587> `kaduri2026ir4rl`
- Renders code prefixes during generation and turns render progress into token-level rewards for SVG and TikZ.
- Borrow: SVG prefixes are often renderable — a cheap source of denser credit (e.g. reward the border when drawn).
- Differ: needs a target image.

**c6. RefineSVG.** Liu, S., Mao, F., Zhou, S., et al. "RefineSVG: Visual Feedback-Driven Reinforcement Learning for
Image-to-SVG Generation." arXiv:2607.27699, 2026; ACM MM 2026 (arXiv comment). <https://arxiv.org/abs/2607.27699> `liu2026refinesvg`
- Renders a first SVG, feeds a difference map back, and trains a correction step; includes a compact SVG vocabulary.
- Borrow: render-observe-correct as future multi-turn work (also Paniego's suggestion).
- Differ: image-to-SVG, larger MLLM.

**c7. AutomaTikZ.** Belouadi, J., Lauscher, A., Eger, S. "AutomaTikZ: Text-Guided Synthesis of Scientific Vector
Graphics with TikZ." arXiv:2310.00367, 2023; ICLR 2024. <https://arxiv.org/abs/2310.00367> `belouadi2023automatikz`
- DaTikZ dataset and LLMs fine-tuned to write TikZ from captions.
- Borrow: graphics-as-code benchmarks and evaluation habits.
- Differ: supervised; scientific figures.

**c8. DeTikZify.** Belouadi, J., Ponzetto, S. P., Eger, S. "DeTikZify: Synthesizing Graphics Programs for Scientific
Figures and Sketches with TikZ." arXiv:2405.15306, 2024; NeurIPS 2024 spotlight (arXiv comment).
<https://arxiv.org/abs/2405.15306> `belouadi2024detikzify`
- Multimodal model that turns sketches/figures into TikZ, with an inference-time search that uses rendered-output similarity.
- Borrow: render-and-compare as a selection signal (like our best-of-N baseline).
- Differ: image-to-code.

**c9. TikZero.** Belouadi, J., Ilg, E., Keuper, M., et al. "TikZero: Zero-Shot Text-Guided Graphics Program
Synthesis." arXiv:2503.11509, 2025; ICCV 2025 (arXiv comment). <https://arxiv.org/abs/2503.11509> `belouadi2025tikzero`
- Bridges unaligned graphics programs and captioned images through image representations.
- Borrow: using image embeddings as a bridge when paired code–text data is scarce — our situation.
- Differ: supervised training.

**c10. TikZilla.** Greisinger, C., Eger, S. "TikZilla: Scaling Text-to-TikZ with High-Quality Data and Reinforcement
Learning." arXiv:2603.03072, 2026; ICLR 2026. <https://arxiv.org/abs/2603.03072> `greisinger2026tikzilla`
- Small Qwen models (3B, 8B) trained with SFT then RL, using an inverse-graphics image encoder as reward; human
  ratings over 1,000 judgments.
- Borrow: small models + SFT→RL + human evaluation — a template for our evaluation section.
- Differ: scientific figures, large dataset.

**c11. ChartMaster.** Tan, W., Cao, Q., Xue, C., et al. "ChartMaster: Advancing Chart-to-Code Generation with
Real-World Charts and Chart Similarity Reinforcement Learning." arXiv:2508.17608, 2025. <https://arxiv.org/abs/2508.17608> `tan2025chartmaster`
- GRPO with a chart-similarity reward: attribute overlap (layout, colour) plus CNN visual similarity.
- Borrow: splitting reward into checkable attributes and visual similarity — like rules + CLIP.
- Differ: target chart is known.

**c12. MSRL.** Chen, L., Zhao, X., Zeng, Z., et al. "Breaking the SFT Plateau: Multimodal Structured Reinforcement
Learning for Chart-to-Code Generation." arXiv:2508.13587, 2025; ICLR 2026 (arXiv comment). <https://arxiv.org/abs/2508.13587> `chen2025msrl`
- Rule-based text rewards on code details plus a model-based visual reward; two-stage curriculum (text rewards first,
  then visual).
- Borrow: closest prior for "code-level rules first, pixels later" curriculum.
- Differ: charts with ground truth.

**c13. VinciCoder.** Zhao, X., Jiang, D., Zeng, Z., et al. "VinciCoder: Unifying Multimodal Code Generation via
Coarse-to-fine Visual Reinforcement Learning." arXiv:2511.00391, 2025; EMNLP 2026 (arXiv comment).
<https://arxiv.org/abs/2511.00391> `zhao2025vincicoder`
- Large SFT corpus then RL with multi-scale patch similarity between render and target.
- Borrow: visual rewards avoid penalising different-but-equivalent code.
- Differ: needs targets; large scale.

**c14. CAD-Coder.** Guan, Y., Wang, X., Xing, X., Zhang, J. "CAD-Coder: Text-to-CAD Generation with Chain-of-Thought
and Geometric Reward." arXiv:2505.19713, 2025; NeurIPS 2025. <https://arxiv.org/abs/2505.19713> `guan2025cadcoder`
- CadQuery code generation: SFT then GRPO with Chamfer-distance and format rewards.
- Borrow: SFT warm-start before GRPO is standard in code-for-geometry.
- Differ: exact geometric targets.

**c15. cadrille.** Kolodiazhnyi, M., Tarasov, D., Zhemchuzhnikov, D., et al. "cadrille: Multi-modal CAD Reconstruction
with Reinforcement Learning." arXiv:2505.22914, 2025; ICLR 2026 oral (arXiv comment). <https://arxiv.org/abs/2505.22914> `kolodiazhnyi2025cadrille`
- A VLM writes CAD code from point clouds, images or text; trained with SFT then online RL.
- Borrow: online RL after SFT improves validity and robustness.
- Differ: reconstruction task.

**c16. RRVF.** Chen, Y., Shen, Y., Huang, W., Zhou, S. "Learning Only with Images: Visual Reinforcement Learning with
Reasoning, Rendering, and Visual Feedback." arXiv:2507.20766, 2025. <https://arxiv.org/abs/2507.20766> `chen2025rrvf`
- Learns image-to-code (charts, web pages) from raw images only, because checking a render is easier than writing
  code; multi-turn GRPO with visual feedback.
- Borrow: "verification is easier than generation" justifies our scorer-as-reward.
- Differ: target image exists; multi-turn.

---

## d. RL for image generators and image reward models

**d1. DDPO.** Black, K., Janner, M., Du, Y., Kostrikov, I., Levine, S. "Training Diffusion Models with Reinforcement
Learning." arXiv:2305.13301, 2023. <https://arxiv.org/abs/2305.13301> `black2023ddpo`
- Treats denoising as a multi-step decision process and uses policy gradients with rewards such as aesthetics and
  compressibility, and VLM-based prompt alignment.
- Borrow: RL on aesthetic-predictor rewards; we log example images, not only curves, to spot hacking.
- Differ: diffusion, not code.

**d2. DPOK.** Fan, Y., Watkins, O., Du, Y., et al. "DPOK: Reinforcement Learning for Fine-tuning Text-to-Image Diffusion
Models." arXiv:2305.16381, 2023; NeurIPS 2023 (arXiv comment). <https://arxiv.org/abs/2305.16381> `fan2023dpok`
- Online RL with a KL penalty for diffusion, using ImageReward.
- Borrow: the role of a KL term against reward hacking (TRL now defaults to no KL).
- Differ: diffusion.

**d3. Diffusion-DPO.** Wallace, B., Dang, M., Rafailov, R., et al. "Diffusion Model Alignment Using Direct Preference
Optimization." arXiv:2311.12908, 2023. <https://arxiv.org/abs/2311.12908> `wallace2023diffusiondpo`
- Adapts DPO to diffusion models using pairwise human preference data.
- Borrow: offline preference learning — an option once we have artist pairwise ratings.
- Differ: needs many preference pairs.

**d4. ImageReward.** Xu, J., Liu, X., Wu, Y., et al. "ImageReward: Learning and Evaluating Human Preferences for
Text-to-Image Generation." arXiv:2304.05977, 2023. <https://arxiv.org/abs/2304.05977> `xu2023imagereward`
- A reward model trained on expert comparisons of generated images.
- Borrow: a general preference model as an extra *evaluator* signal.
- Differ: trained on general prompts; not Mithila.

**d5. Pick-a-Pic / PickScore.** Kirstain, Y., Polyak, A., Singer, U., et al. "Pick-a-Pic: An Open Dataset of User
Preferences for Text-to-Image Generation." arXiv:2305.01569, 2023. <https://arxiv.org/abs/2305.01569> `kirstain2023pickapic`
- Open preference dataset from real users and the PickScore model trained on it.
- Borrow: pairwise preference collection design.
- Differ: crowd users, not culture holders — the contrast for our artist evaluation.

**d6. HPS.** Wu, X., Sun, K., Zhu, F., Zhao, R., Li, H. "Human Preference Score: Better Aligning Text-to-Image Models
with Human Preference." arXiv:2303.14420, 2023; ICCV 2023 (arXiv comment). <https://arxiv.org/abs/2303.14420> `wu2023hps`
- Collects user choices and trains a CLIP-based preference score.
- Borrow: CLIP + small head trained on choices — a model for a Mithila reward head later.
- Differ: general taste.

**d7. HPSv2.** Wu, X., Hao, Y., Sun, K., et al. "Human Preference Score v2: A Solid Benchmark for Evaluating Human
Preferences of Text-to-Image Synthesis." arXiv:2306.09341, 2023. <https://arxiv.org/abs/2306.09341> `wu2023hpsv2`
- Larger preference dataset and benchmark; a fine-tuned CLIP scorer.
- Borrow: benchmark structure (styles and prompts).
- Differ: general preference.

**d8. HPSv3.** Ma, Y., Shui, Y., Wu, X., et al. "HPSv3: Towards Wide-Spectrum Human Preference Score."
arXiv:2508.03789, 2025; ICCV 2025 (arXiv comment). <https://arxiv.org/abs/2508.03789> `ma2025hpsv3`
- 1.08M text–image pairs and 1.17M pairwise comparisons; a VLM-based preference model with an uncertainty-aware
  ranking loss. Used in both base posts.
- Borrow: an optional *evaluator* (not reward) to compare with the base work.
- Differ: 7B model; too heavy for our per-step reward and not culture-specific.

**d9. LAION aesthetic predictor.** Schuhmann, C. "improved-aesthetic-predictor" (software, Apache-2.0).
<https://github.com/christophschuhmann/improved-aesthetic-predictor> `schuhmann_aesthetic`; and Schuhmann, C., Beaumont,
R., Vencu, R., et al. "LAION-5B." arXiv:2210.08402, 2022; NeurIPS 2022 Datasets & Benchmarks (arXiv comment).
<https://arxiv.org/abs/2210.08402> `schuhmann2022laion5b`
- A small MLP on CLIP image embeddings predicting average human liking (filenames point to ViT-L/14 and AVA/SAC data).
- Borrow: same CLIP ViT-L/14 backbone as our scorer, so it is cheap to log as a side metric.
- Differ: photo-style aesthetics; may prefer realism over flat folk art. Not used as reward.

**d10. Aligning T2I with human feedback.** Lee, K., Liu, H., Ryu, M., et al. "Aligning Text-to-Image Models using
Human Feedback." arXiv:2302.12192, 2023. <https://arxiv.org/abs/2302.12192> `lee2023aligning`
- Collects human feedback, trains a reward function, and fine-tunes the generator with reward-weighted likelihood.
- Borrow: reward-weighted SFT is a cheap baseline between best-of-N and RL.
- Differ: diffusion.

**d11. DRaFT.** Clark, K., Vicol, P., Swersky, K., Fleet, D. J. "Directly Fine-Tuning Diffusion Models on
Differentiable Rewards." arXiv:2309.17400, 2023; ICLR 2024 (arXiv comment). <https://arxiv.org/abs/2309.17400> `clark2023draft`
- Backpropagates differentiable rewards through sampling and improves aesthetic scores of Stable Diffusion 1.4.
- Borrow: aesthetic score as a reward is common; we treat it as an evaluator only.
- Differ: needs differentiability.

**d12. AlignProp.** Prabhudesai, M., Goyal, A., Pathak, D., Fragkiadaki, K. "Aligning Text-to-Image Diffusion Models
with Reward Backpropagation." arXiv:2310.03739, 2023. <https://arxiv.org/abs/2310.03739> `prabhudesai2023alignprop`
- End-to-end reward backpropagation with LoRA and gradient checkpointing.
- Borrow: LoRA keeps reward fine-tuning cheap.
- Differ: differentiable path.

**d13. Flow-GRPO.** Liu, J., Liu, G., Liang, J., et al. "Flow-GRPO: Training Flow Matching Models via Online RL."
arXiv:2505.05470, 2025. <https://arxiv.org/abs/2505.05470> `liu2025flowgrpo`
- Brings GRPO to flow-matching image models.
- Borrow: GRPO practice for visual rewards and reward-hacking checks.
- Differ: pixel generator.

**d14. DanceGRPO.** Xue, Z., Wu, J., Gao, Y., et al. "DanceGRPO: Unleashing GRPO on Visual Generation."
arXiv:2505.07818, 2025. <https://arxiv.org/abs/2505.07818> `xue2025dancegrpo`
- A unified GRPO framework for diffusion/flow image and video models with several reward models.
- Borrow: multi-reward GRPO for images.
- Differ: pixel generator.

**d15. Adv-GRPO ("The Image as Its Own Reward").** Mao, W., Chen, H., Yang, Z., Shou, M. Z. arXiv:2511.20256, 2025.
<https://arxiv.org/abs/2511.20256> `mao2025advgrpo`
- Updates the reward model adversarially, using **reference images as positives** and DINO features, to avoid
  hacking fixed preference models.
- Borrow: closest prior for a reward built from reference images (our 40-image probe idea).
- Differ: pixel generator, many references; we have ~40.

> Count note: d9 holds two references (the predictor and LAION-5B), so group d has 15 numbered entries and 16 references.

---

## e. GRPO and variants

**e1. PPO.** Schulman, J., Wolski, F., Dhariwal, P., Radford, A., Klimov, O. "Proximal Policy Optimization
Algorithms." arXiv:1707.06347, 2017. <https://arxiv.org/abs/1707.06347> `schulman2017ppo`
- Clipped policy-gradient objective. GRPO keeps the clipping and drops the value network.
- Borrow: the clipping (`epsilon`) in TRL.
- Differ: needs a critic.

**e2. InstructGPT.** Ouyang, L., Wu, J., Jiang, X., et al. "Training language models to follow instructions with
human feedback." arXiv:2203.02155, 2022. <https://arxiv.org/abs/2203.02155> `ouyang2022instructgpt`
- RLHF with a learned reward model and a KL penalty to the starting model.
- Borrow: the KL idea and the warning that reward models are proxies.
- Differ: text preference.

**e3. DeepSeekMath (GRPO).** Shao, Z., Wang, P., Zhu, Q., et al. "DeepSeekMath: Pushing the Limits of Mathematical
Reasoning in Open Language Models." arXiv:2402.03300, 2024. <https://arxiv.org/abs/2402.03300> `shao2024deepseekmath`
- Introduces GRPO: sample a group per prompt, use the group-normalised reward as the advantage, no critic.
- Borrow: the algorithm we use.
- Differ: maths with exact answers.

**e4. DeepSeek-R1.** DeepSeek-AI, Guo, D., Yang, D., et al. "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs
via Reinforcement Learning." arXiv:2501.12948, 2025; Nature 645, 633–638 (2025). <https://arxiv.org/abs/2501.12948> `deepseek2025r1`
- Large-scale GRPO with rule-based accuracy and format rewards; also shows a cold-start SFT stage helps.
- Borrow: rule-based rewards, format rewards, cold-start SFT.
- Differ: verifiable answers.

**e5. Dr. GRPO.** Liu, Z., Chen, C., Li, W., et al. "Understanding R1-Zero-Like Training: A Critical Perspective."
arXiv:2503.20783, 2025. <https://arxiv.org/abs/2503.20783> `liu2025drgrpo`
- Shows GRPO's length and std normalisation add bias; proposes removing them.
- Borrow: justifies `scale_rewards="none"` (Paniego's working setting) and `loss_type="dr_grpo"` as an option.
- Differ: maths.

**e6. DAPO.** Yu, Q., Zhang, Z., Zhu, R., et al. "DAPO: An Open-Source LLM Reinforcement Learning System at Scale."
arXiv:2503.14476, 2025. <https://arxiv.org/abs/2503.14476> `yu2025dapo`
- Decoupled clipping, dynamic sampling of informative groups, token-level loss, overlong shaping.
- Borrow: dynamic sampling (skip groups with zero reward variance) — important when most SVGs fail the gate early.
- Differ: maths at scale.

**e7. Open-Reasoner-Zero.** Hu, J., Zhang, Y., Han, Q., et al. arXiv:2503.24290, 2025. <https://arxiv.org/abs/2503.24290> `hu2025orz`
- Vanilla PPO with rule-based rewards and **no KL** term scales on a base model.
- Borrow: TRL's `beta=0.0` default comes from here.
- Differ: maths.

**e8. GSPO.** Zheng, C., Liu, S., Li, M., et al. "Group Sequence Policy Optimization." arXiv:2507.18071, 2025.
<https://arxiv.org/abs/2507.18071> `zheng2025gspo`
- Sequence-level importance ratios and clipping; more stable, especially for MoE.
- Borrow: TRL `importance_sampling_level="sequence"` as an ablation if training is unstable.
- Differ: large models.

**e9. Tricks or Traps (Lite PPO).** Liu, Z., Liu, J., He, Y., et al. "Part I: Tricks or Traps? A Deep Dive into RL for
LLM Reasoning." arXiv:2508.08221, 2025. <https://arxiv.org/abs/2508.08221> `liu2025tricks`
- Re-tests common RL tricks in one framework and gives selection guidelines plus a minimal combination (TRL cites it for `scale_rewards="batch"`: group mean, batch std).
- Borrow: `scale_rewards="batch"` option; caution that tricks interact.
- Differ: maths.

**e10. RLOO / Back to Basics.** Ahmadian, A., Cremer, C., Gallé, M., et al. "Back to Basics: Revisiting REINFORCE
Style Optimization for Learning from Human Feedback in LLMs." arXiv:2402.14740, 2024. <https://arxiv.org/abs/2402.14740> `ahmadian2024rloo`
- Simple REINFORCE with leave-one-out baselines matches PPO for RLHF.
- Borrow: a simpler baseline algorithm if GRPO misbehaves.
- Differ: text.

**e11. Does RL really incentivize reasoning?** Yue, Y., Chen, Z., Lu, R., et al. arXiv:2504.13837, 2025; NeurIPS 2025
oral (arXiv journal-ref). <https://arxiv.org/abs/2504.13837> `yue2025doesrl`
- Finds RLVR mostly sharpens what the base model can already sample (pass@k at large k does not grow).
- Borrow: a key threat — GRPO may only match best-of-N. We must compare against best-of-N with the same budget.
- Differ: reasoning tasks.

**e12. LoRA.** Hu, E. J., Shen, Y., Wallis, P., et al. "LoRA: Low-Rank Adaptation of Large Language Models."
arXiv:2106.09685, 2021. <https://arxiv.org/abs/2106.09685> `hu2021lora`
- Trains low-rank adapters instead of full weights.
- Borrow: our training method; Paniego's lesson to target all linear layers.
- Differ: —

**e13. GEPA.** Agrawal, L. A., Tan, S., Soylu, D., et al. "GEPA: Reflective Prompt Evolution Can Outperform
Reinforcement Learning." arXiv:2507.19457, 2025; ICLR 2026 oral (arXiv comment). <https://arxiv.org/abs/2507.19457> `agrawal2025gepa`
- Evolves prompts using language reflection on traces; claims gains over RL with fewer rollouts. Narreddi used it for
  the allowlist prompt.
- Borrow: a prompt-only baseline to show what RL adds beyond prompt tuning.
- Differ: no weight updates.

**e14. TRL.** Hugging Face. "TRL: Transformer Reinforcement Learning" (software). <https://github.com/huggingface/trl>
`vonwerra_trl`; GRPOTrainer docs <https://huggingface.co/docs/trl/main/en/grpo_trainer> `trl_grpo_docs`
- The trainer we use; see base-work B5 for defaults.
- Borrow: everything. Differ: we pin the version.

---

## f. Benchmarks of symbolic graphics and code drawing

**f1. SGP-Bench.** Qiu, Z., Liu, W., Feng, H., et al. "Can Large Language Models Understand Symbolic Graphics
Programs?" arXiv:2408.08313, 2024; ICLR 2025 spotlight (arXiv comment). <https://arxiv.org/abs/2408.08313> `qiu2024sgpbench`
- Tests whether LLMs can answer questions about the image a graphics program would render, without seeing it.
- Borrow: evidence that "imagining the render" is hard — motivates rendering inside the loop.
- Differ: understanding.

**f2. VGBench.** Zou, B., Cai, M., Zhang, J., Lee, Y. J. "VGBench: Evaluating Large Language Models on Vector Graphics
Understanding and Generation." arXiv:2407.10972, 2024. <https://arxiv.org/abs/2407.10972> `zou2024vgbench`
- Benchmarks LLMs on SVG, TikZ and Graphviz understanding and generation.
- Borrow: a general sanity benchmark for our base model choice.
- Differ: no style.

**f3. SVGEditBench.** Nishina, K., Matsui, Y. arXiv:2404.13710, 2024; GDUG workshop at CVPR (arXiv comment).
<https://arxiv.org/abs/2404.13710> `nishina2024svgeditbench`
- Quantitative SVG editing tasks for LLMs.
- Borrow: editability is the selling point of code art; an edit test could show it.
- Differ: edits, not creation.

**f4. SVGEditBench V2.** Nishina, K., Matsui, Y. "SVGEditBench V2: A Benchmark for Instruction-based SVG Editing."
arXiv:2502.19453, 2025. <https://arxiv.org/abs/2502.19453> `nishina2025svgeditbenchv2`
- Instruction-based editing benchmark.
- Borrow/Differ: as f3.

**f5. SVGenius.** Chen, S., Dong, X., Xu, H., et al. "SVGenius: Benchmarking LLMs in SVG Understanding, Editing and
Generation." arXiv:2506.03139, 2025. <https://arxiv.org/abs/2506.03139> `chen2025svgenius`
- A combined benchmark of understanding, editing and generation with complexity levels.
- Borrow: complexity tiers for subjects.
- Differ: no cultural style.

**f6. VectorGym.** Rodriguez, J., Zhang, H., Puri, A., et al. "VectorGym: A Multi-Task Benchmark for SVG Code
Generation, Sketching and Editing." arXiv:2603.29852, 2026; EMNLP 2026 (arXiv comment). <https://arxiv.org/abs/2603.29852> `rodriguez2026vectorgym`
- Human-annotated SVG tasks plus a GRPO-with-curriculum baseline on Qwen3-VL 8B using rendering rewards.
- Borrow: curriculum + GRPO on SVG works at 8B; benchmark tasks for a generality check.
- Differ: design workflows, not folk art.

**f7. SVG-Score.** Cipriano, M., Zini, L., Schild, A., Teutschbein, V. "SVG-Score: Human-Aligned Evaluation of
Text-to-SVG Generation." arXiv:2609.03806, 2026. <https://arxiv.org/abs/2609.03806> `cipriano2026svgscore`
- Shows CLIP scores barely react to typical SVG errors (colour, count, layout) and VLM judges react unevenly; releases
  human-aligned scorers.
- Borrow: direct evidence our CLIP reward will miss count/colour errors → add rule checks.
- Differ: semantic alignment, not style.

**f8. SVG leave-one-out structural metrics.** Zhu, H., Deganutti, A., Hirsch, E., Mehta, P. "Structural Evaluation
Metrics for SVG Generation via Leave-One-Out Analysis." arXiv:2604.08809, 2026. <https://arxiv.org/abs/2604.08809> `zhu2026svgloo`
- Renders the SVG with and without each element to score elements and measure modularity (purity, coverage,
  compactness, locality).
- Borrow: cheap code-structure metrics we can compute with our 30 ms renderer (e.g. does each motif matter?).
- Differ: evaluation only.

**f9. Pelican on a bicycle (informal).** Willison, S. "pelican-bicycle" repository. <https://github.com/simonw/pelican-bicycle>
`willison_pelicanbicycle`
- One fixed prompt, "Generate an SVG of a pelican riding a bicycle", run across many LLMs; no scoring rubric.
- Borrow: a public, informal "can it draw in SVG" check for our base model before and after training.
- Differ: anecdotal; we cite it only as informal evidence.

---

## g. Style representation and similarity

**g1. CLIP.** Radford, A., Kim, J. W., Hallacy, C., et al. "Learning Transferable Visual Models From Natural Language
Supervision." arXiv:2103.00020, 2021. <https://arxiv.org/abs/2103.00020> `radford2021clip`
- Contrastive image–text model; zero-shot classification by prompts; linear probes.
- Borrow: our reward backbone (ViT-L/14), zero-shot style prompts, and the linear-probe idea for RQ on few references.
- Differ: —

**g2. OpenCLIP scaling.** Cherti, M., Beaumont, R., Wightman, R., et al. "Reproducible scaling laws for contrastive
language-image learning." arXiv:2212.07143, 2022; CVPR 2023. <https://arxiv.org/abs/2212.07143> `cherti2022openclip`
- Open CLIP models trained on LAION with scaling laws.
- Borrow: open alternatives if we need a second CLIP family for a robustness check.
- Differ: —

**g3. SigLIP.** Zhai, X., Mustafa, B., Kolesnikov, A., Beyer, L. "Sigmoid Loss for Language Image Pre-Training."
arXiv:2303.15343, 2023; ICCV 2023 oral (arXiv comment). <https://arxiv.org/abs/2303.15343> `zhai2023siglip`
- Pairwise sigmoid loss instead of softmax for image–text pre-training.
- Borrow: a second, independent text–image encoder for evaluation (used by c2).
- Differ: —

**g4. SigLIP 2.** Tschannen, M., Gritsenko, A., Wang, X., et al. arXiv:2502.14786, 2025. <https://arxiv.org/abs/2502.14786> `tschannen2025siglip2`
- Multilingual SigLIP with better localisation and dense features.
- Borrow: multilingual prompts (Nepali/Maithili names of motifs) — untested whether it helps.
- Differ: —

**g5. DINOv2.** Oquab, M., Darcet, T., Moutakanni, T., et al. "DINOv2: Learning Robust Visual Features without
Supervision." arXiv:2304.07193, 2023. <https://arxiv.org/abs/2304.07193> `oquab2023dinov2`
- Self-supervised image features without text.
- Borrow: our held-out evaluator (independent of CLIP training).
- Differ: —

**g6. CSD.** Somepalli, G., Gupta, A., Gupta, K., et al. "Measuring Style Similarity in Diffusion Models."
arXiv:2404.01292, 2024. <https://arxiv.org/abs/2404.01292> `somepalli2024csd`
- A style descriptor trained for style retrieval, with a style-labelled dataset.
- Borrow: a style-specific similarity to report.
- Differ: built from CLIP ViT-L/14, so **not independent** of our reward (project fact).

**g7. Neural style (Gram matrices).** Gatys, L. A., Ecker, A. S., Bethge, M. "A Neural Algorithm of Artistic Style."
arXiv:1508.06576, 2015 <https://arxiv.org/abs/1508.06576> `gatys2015neural`; and "Image Style Transfer Using
Convolutional Neural Networks," CVPR 2016 <https://doi.org/10.1109/cvpr.2016.265> `gatys2016cvpr`
- Style as correlations (Gram matrices) of CNN features.
- Borrow: a cheap, CLIP-independent style statistic to report.
- Differ: captures texture more than layout; Mithila style is largely layout and line.

**g8. ALADIN.** Ruta, D., Motiian, S., Faieta, B., et al. "ALADIN: All Layer Adaptive Instance Normalization for
Fine-grained Style Similarity." arXiv:2103.09776, 2021. <https://arxiv.org/abs/2103.09776> `ruta2021aladin`
- Learns fine-grained artistic style embeddings for search, weakly supervised.
- Borrow: style retrieval as a task distinct from content retrieval.
- Differ: trained on web art groupings.

**g9. DreamSim.** Fu, S., Tamir, N., Sundaram, S., et al. "DreamSim: Learning New Dimensions of Human Visual
Similarity using Synthetic Data." arXiv:2306.09344, 2023; NeurIPS 2023. <https://arxiv.org/abs/2306.09344> `fu2023dreamsim`
- A perceptual similarity metric tuned on human similarity judgments.
- Borrow: an extra human-aligned similarity for the evaluator.
- Differ: general similarity, not style.

**g10. LPIPS.** Zhang, R., Isola, P., Efros, A. A., Shechtman, E., Wang, O. "The Unreasonable Effectiveness of Deep
Features as a Perceptual Metric." arXiv:1801.03924, 2018; CVPR 2018 (arXiv comment). <https://arxiv.org/abs/1801.03924> `zhang2018lpips`
- Deep features match human perceptual similarity.
- Borrow: diversity measure across a group (mean pairwise LPIPS) to detect mode collapse.
- Differ: —

**g11. Fine-art classification.** Saleh, B., Elgammal, A. "Large-scale Classification of Fine-Art Paintings: Learning
The Right Metric on The Right Feature." arXiv:1505.00855, 2015. <https://arxiv.org/abs/1505.00855> `saleh2015largescale`
- Style, genre and artist classification on a large fine-art set.
- Borrow: historical baseline for computational style recognition.
- Differ: Western canon; no folk art.

**g12. Diffusion art or digital forgery?** Somepalli, G., Singla, V., Goldblum, M., Geiping, J., Goldstein, T.
arXiv:2212.03860, 2022. <https://arxiv.org/abs/2212.03860> `somepalli2022forgery`
- Measures how diffusion models copy training images.
- Borrow: a **copying check** — our reward pulls towards 40 references, so we must test for near-copies.
- Differ: diffusion.

**g13. CLIPScore.** Hessel, J., Holtzman, A., Forbes, M., Le Bras, R., Choi, Y. "CLIPScore: A Reference-free
Evaluation Metric for Image Captioning." arXiv:2104.08718, 2021; EMNLP 2021. <https://arxiv.org/abs/2104.08718> `hessel2021clipscore`
- CLIP similarity as a reference-free image–text metric.
- Borrow: our subject score is a CLIPScore variant.
- Differ: —

---

## h. Reward hacking and over-optimisation

**h1. Concrete Problems in AI Safety.** Amodei, D., Olah, C., Steinhardt, J., et al. arXiv:1606.06565, 2016.
<https://arxiv.org/abs/1606.06565> `amodei2016concrete`
- Names reward hacking as a core failure mode, with examples.
- Borrow: vocabulary and framing.

**h2. Goodhart variants.** Manheim, D., Garrabrant, S. "Categorizing Variants of Goodhart's Law." arXiv:1803.04585,
2018. <https://arxiv.org/abs/1803.04585> `manheim2018goodhart`
- Four ways a proxy fails under optimisation (regressional, extremal, causal, adversarial).
- Borrow: a taxonomy to label each hack we find (e.g. "extremal": flat colour blocks fooling CLIP).

**h3. Reward misspecification.** Pan, A., Bhatia, K., Steinhardt, J. "The Effects of Reward Misspecification: Mapping
and Mitigating Misaligned Models." arXiv:2201.03544, 2022; ICLR 2022 (arXiv comment). <https://arxiv.org/abs/2201.03544> `pan2022misspecification`
- More capable agents hack more; sudden "phase transitions" in proxy vs true reward.
- Borrow: compare hacking at 1.5B vs 7B.

**h4. Defining reward hacking.** Skalse, J., Howe, N. H. R., Krasheninnikov, D., Krueger, D. arXiv:2209.13085, 2022.
<https://arxiv.org/abs/2209.13085> `skalse2022rewardhacking`
- Formal definition; shows unhackable proxies are rare, and narrowing a reward does not make it safe.
- Borrow: argues against hoping rules alone will be unhackable — test it.

**h5. Scaling laws for RM over-optimisation.** Gao, L., Schulman, J., Hilton, J. arXiv:2210.10760, 2022.
<https://arxiv.org/abs/2210.10760> `gao2022scaling`
- Gold reward first rises then falls as optimisation against a proxy increases; fits functional forms.
- Borrow: our setup mirrors it — CLIP reward = proxy, DINOv2 held-out + humans = "gold". Plot both over steps.

**h6. Reward model ensembles.** Coste, T., Anwar, U., Kirk, R., Krueger, D. arXiv:2310.02743, 2023; ICLR 2024 (arXiv
comment). <https://arxiv.org/abs/2310.02743> `coste2023ensembles`
- Ensembles (worst-case or uncertainty-weighted) reduce over-optimisation.
- Borrow: combine CLIP and rule rewards with a min/penalty rather than a plain sum — testable ablation.

**h7. Over-optimisation in diffusion alignment.** Zhang, Z., Zhang, S., Zhan, Y., et al. arXiv:2402.08552, 2024; ICML 2024.
<https://arxiv.org/abs/2402.08552> `zhang2024tdpo`
- Studies reward over-optimisation for diffusion models and proposes a regulariser.
- Borrow: evidence that visual reward models are over-optimised in practice.

---

## i. Computational work on Mithila / Madhubani and South Asian folk art

Search summary (2026-12-30): arXiv full-text search for "madhubani" returned 6 hits, none about art (author names);
"mithila" 21 hits, none about the painting; "indian folk art" 0; "warli" 0; "folk art" + "reinforcement learning" 0.
Web search found the classification and SDXL papers below. **We found no work on Mithila painting with code/SVG
generation or with RL.**

**i1. Varshney et al. 2023.** Varshney, S., Lakshmi, C. V., Patvardhan, C. "Madhubani Art Classification using transfer
learning with deep feature fusion and decision fusion based techniques." Engineering Applications of Artificial
Intelligence 119, 105734, 2023. <https://doi.org/10.1016/j.engappai.2022.105734> `varshney2023madhubani`
- (ScienceDirect page returned 403; checked on Crossref and through FolkTalent's review.) A 680-image dataset of five
  Madhubani forms (Bharni, Godna, Kachni, Kohbar, Tantrik); CNN transfer learning; FolkTalent reports 98.82% accuracy.
- Borrow: the five sub-style names as subject/style labels; evidence that CNN features separate the sub-styles.
- Differ: classification, not generation; images scraped from websites (licence unclear).

**i2. Kumar et al. 2018.** Kumar, S., Tyagi, A., Sahu, T., Shukla, P., Mittal, A. "Indian Art Form Recognition Using
Convolutional Neural Networks." SPIN 2018, pp. 800–804. <https://doi.org/10.1109/spin.2018.8474290> `kumar2018indianart`
- (Crossref + FolkTalent review.) About 2,400 paintings in 8 Indian art forms including Madhubani; CNN features + SVM,
  about 86.6% accuracy per FolkTalent.
- Borrow: a Madhubani vs other folk art classifier is feasible — could be an extra *evaluator*.
- Differ: classification.

**i3. FolkTalent.** Hada, N., Singh, A., Vemuri, K. "FolkTalent: Enhancing Classification and Tagging of Indian Folk
Paintings." arXiv:2405.08776, 2024. <https://arxiv.org/abs/2405.08776> `hada2024folktalent`
- 2,279 paintings of 12 folk forms (187 Madhubani) from sellers' websites; classification (91.8%) and GPT-4 tags
  checked by an expert (colour, theme, style, pattern).
- Borrow: tag vocabulary as a draft for our rubric; it also reviews earlier datasets.
- Differ: classification; web-scraped images.

**i4. Kute and Naik 2026.** Kute, D., Naik, A. "Parameter-Efficient Folk Art Generation: Fine-Tuning SDXL with LoRA for
Madhubani Art Generation." In ICT Analysis and Applications (ICT4SD 2025), LNNS, Springer, pp. 168–177, 2026.
<https://doi.org/10.1007/978-3-032-06700-5_17> `kute2026madhubani`
- (Springer page redirected to a login; metadata from Crossref; summary from a search-engine abstract snippet, full
  text **not read**.) LoRA fine-tuning of SDXL on Madhubani images on consumer GPUs; reports style consistency across
  prompt languages.
- Borrow: the only Madhubani **generation** paper we could verify; a pixel-model baseline to contrast with code.
- Differ: diffusion pixels, not editable code; no RL; evaluation details unknown to us.

**i5. Jamini Roy dataset.** Agrawal, K., Banerjee, R. "Synthetic Art Generation and DeepFake Detection A Study on Jamini
Roy Inspired Dataset." arXiv:2503.23226, 2025. <https://arxiv.org/abs/2503.23226> `agrawal2025jaminiroy`
- Fine-tunes Stable Diffusion 3 (with ControlNet, IP-Adapter) on an Indian painter's style and studies detection of
  synthetic images.
- Borrow: shows style imitation of a named Indian artist raises detection/provenance issues — relevant to labelling outputs.
- Differ: a single named artist; pixel model.

**i6. AipanVR.** Chaudhary, N., Raj, M., Bhattacharjee, R., Srivastava, A. "AipanVR: A Virtual Reality Experience for
Preserving Uttarakhand's Traditional Art Form." arXiv:2404.12643, 2024. <https://arxiv.org/abs/2404.12643> `chaudhary2024aipanvr`
- VR to preserve Aipan floor art, informed by interviews with 10 Aipan designers.
- Borrow: method for interviewing practitioners before building — a model for our Janakpur study. Aipan is close to
  Mithila *aripan* floor drawing.
- Differ: VR, not generation.

**i7. CIRThan (Thangka).** Xu, J., Sun, Y., Zhang, J., Xie, Q. "A Sketch+Text Composed Image Retrieval Dataset for
Thangka." arXiv:2602.08411, 2026. <https://arxiv.org/abs/2602.08411> `xu2026cirthan`
- 2,287 Thangka images with human sketches and three-level text descriptions for retrieval.
- Borrow: structured, hierarchical descriptions for a symbolic Himalayan art (Thangka is also made in Nepal).
- Differ: retrieval.

**i8. Chinese painting style transfer.** Ma, W., Kong, Y. "Chinese Painting Style Transfer Using Deep Generative
Models." arXiv:2310.09978, 2023. <https://arxiv.org/abs/2310.09978> `ma2023chinesepainting`
- Applies generative style-transfer models to traditional Chinese painting.
- Borrow: an Asian traditional-art generation example; contrast with the larger Chinese-art literature vs almost none for Mithila.
- Differ: pixel style transfer.

**i9. Ghosh 2020 (art history, open access).** Ghosh, S. "Madhubani Painting—Vibrant Folk Art of Mithila." Art and
Design Review 8(2), 61–78, 2020. CC BY 4.0. <https://www.scirp.org/journal/paperinformation?paperid=99588> `ghosh2020madhubani`
- Describes Bharni (colour) and Kachni (line) styles, Kohbar paintings, natural pigments (turmeric, palash, kusum,
  rice powder, soot), and motif meanings (fish = fertility, peacock, lotus, sun and moon, turtle, bamboo). Notes animals
  fill empty space and the art "lacks symmetry".
- Borrow: motif vocabulary and palette for subjects and rule rewards. **Caution:** a symmetry reward may be wrong for this style.
- Differ: humanities source, not computational.

**i10. India's Mithila Painting (edited book).** Richman, P., Szanton, D. L. (eds.). University of Washington Press, 2025.
<https://doi.org/10.1515/9780295753232> `richman2025mithila`
- (Crossref metadata and chapter list only; not read.) Chapters on the politics of Mithila painting, the Mithila Art
  Institute, commerce, Dalit painters, and exhibiting in context.
- Borrow: authoritative background for the cultural section; to be read before writing claims.

**i11. Singh 2025 chapter.** Singh, M. S. "Color, Rhythm, and Repetition in Paintings by Dalit Women of Mithila." In
Richman and Szanton (eds.), pp. 160–179. <https://doi.org/10.1515/9780295753232-012> `singh2025dalit`
- (Title and metadata only; not read.) Title indicates repetition and rhythm as style features, and that Mithila
  painting is not one caste style.
- Borrow: a reason to define "Mithila style" with artists, not from one sub-style; possible support for repetition/`<use>` rewards — to be checked by reading.

**i12. Bhandari 2026 (Nepal).** Bhandari, N. R. "Mithila Art as a Transformative Framework for Gender Equality in
Nepal." Girlhood Studies 19(2), 34–49, 2026. <https://doi.org/10.3167/ghs.2026.190204> `bhandari2026mithila`
- (Abstract via Crossref.) Arts-based participatory study in Madhesh Province with nine girls and their mothers and
  grandmothers making Mithila art.
- Borrow: a recent Nepal-side, participatory method — supports community-in-the-loop framing.

**i13. Janakpur study 2018.** 김경학. "Painting of Ritual Art and Empowerment of Women: Case of Janakpur in Nepal."
Journal of Asia-Pacific Studies 25(1), 121–149, 2018. <https://doi.org/10.18107/japs.2018.25.1.005> `kim2018janakpur`
- (Metadata only; not read.) On ritual painting and women's empowerment in Janakpur.
- Borrow: Nepal-specific context for the Janakpur artist community.

**i14. Jain 1989 (Ganga Devi).** Jain, J. "Ganga Devi: Tradition and expression in Madhubani painting." Third Text 3(6),
43–50, 1989. <https://doi.org/10.1080/09528828908576213> `jain1989gangadevi`
- (Metadata only; not read.) On a named master of the Kachni line style.
- Borrow: Mithila art has named artists — outputs must not be passed off as theirs; credit references by artist.

---

## j. Cultural representation and bias in generative models; ethics of AI with traditional art

**j1. CUBE.** Kannen, N., Ahmad, A., Andreetto, M., et al. "Beyond Aesthetics: Cultural Competence in Text-to-Image
Models." arXiv:2407.06863, 2024; NeurIPS 2024 (arXiv comment). <https://arxiv.org/abs/2407.06863> `kannen2024cube`
- A benchmark of cultural artefacts measuring cultural awareness and diversity of T2I models.
- Borrow: "aesthetics is not cultural competence" — our CLIP style score is aesthetic-ish, not cultural.
- Differ: broad, many cultures; we go deep on one.

**j2. Navigating Cultural Chasms.** Ventura, M., Ben-David, E., Korhonen, A., Reichart, R. arXiv:2310.01929, 2023.
<https://arxiv.org/abs/2310.01929> `ventura2023chasms`
- Probes the cultural "point of view" encoded in T2I models and ways to steer it.
- Borrow: method for measuring the base model's default culture.

**j3. Demographic stereotypes.** Bianchi, F., Kalluri, P., Durmus, E., et al. "Easily Accessible Text-to-Image Generation
Amplifies Demographic Stereotypes at Large Scale." arXiv:2211.03759, 2022; FAccT 2023. <https://arxiv.org/abs/2211.03759> `bianchi2022stereotypes`
- Shows common prompts produce stereotyped images.
- Borrow: check our subject prompts (e.g. "a Mithila woman") for stereotyped output.

**j4. Geographical representativeness.** Basu, A., Babu, R. V., Pruthi, D. arXiv:2305.11080, 2023.
<https://arxiv.org/abs/2305.11080> `basu2023geographical`
- Crowdsourced study with 540 participants in 27 countries; underspecified prompts mostly show US surroundings.
- Borrow: raters from the represented culture.

**j5. AI's Regimes of Representation.** Qadri, R., Shelby, R., Bennett, C. L., Denton, R. arXiv:2305.11844, 2023; FAccT 2023.
<https://arxiv.org/abs/2305.11844> `qadri2023regimes`
- Community-centred study of T2I models in South Asia; finds outsider gaze and flattening of cultures.
- Borrow: key South Asian framing for our ethics section.

**j6. Stable Bias.** Luccioni, A. S., Akiki, C., Mitchell, M., Jernite, Y. arXiv:2303.11408, 2023; NeurIPS 2023 D&B
(arXiv comment). <https://arxiv.org/abs/2303.11408> `luccioni2023stablebias`
- Tools to analyse social representation in diffusion models.
- Borrow: reporting practice for bias.

**j7. Cultural Gap (C3).** Liu, B., Wang, L., Lyu, C., et al. "On the Cultural Gap in Text-to-Image Generation."
arXiv:2307.02971, 2023. <https://arxiv.org/abs/2307.02971> `liu2023culturalgap`
- A cross-cultural benchmark and a data-filtering metric to fine-tune for under-represented cultures.
- Borrow: framing — low-resource cultures get worse images; our pool is a small-data case.

**j8. CCUB.** Liu, Z., Shin, Y., Okogwu, B.-C., et al. "Towards Equitable Representation in Text-to-Image Synthesis
Models with the Cross-Cultural Understanding Benchmark (CCUB) Dataset." arXiv:2301.12073, 2023. <https://arxiv.org/abs/2301.12073> `liu2023ccub`
- A small, culturally curated dataset used to prime models, evaluated by people with a personal tie to the culture.
- Borrow: small curated data + culture-holder evaluators — very close to our plan.
- Differ: diffusion fine-tuning, not RL.

**j9. CuRe.** Rege, A., Nie, Z., Ramesh, M., et al. "CuRe: Cultural Gaps in the Long Tail of Text-to-Image Systems."
arXiv:2506.08071, 2025. <https://arxiv.org/abs/2506.08071> `rege2025cure`
- 300 cultural artefacts in a hierarchy; scorers based on response to more specific prompts; uses SigLIP 2, DINOv2.
- Borrow: art is one of their six cultural axes; prompt-specificity probing.

**j10. CulturalFrames.** Nayak, S., Bhatia, M., Zhang, X., et al. arXiv:2506.08835, 2025; EMNLP 2025 Findings (arXiv
comment). <https://arxiv.org/abs/2506.08835> `nayak2025culturalframes`
- Human evaluation across 10 countries; models miss cultural expectations about 44% of the time; metrics correlate
  poorly with humans.
- Borrow: evidence that automatic metrics are not enough — need human (artist) evaluation.

**j11. When Cultures Meet.** Bhalerao, P., Yalamarty, M., Trinh, B., Ignat, O. arXiv:2502.15972, 2025.
<https://arxiv.org/abs/2502.15972> `bhalerao2025cultures`
- Multicultural T2I benchmark with 9,000 images and five languages.
- Borrow: multi-language prompt evaluation.

**j12. Thick evaluations.** Qadri, R., Diaz, M., Wang, D., Madaio, M. "The Case for 'Thick Evaluations' of Cultural
Representation in AI." arXiv:2503.19075, 2025; AIES 2025. <https://arxiv.org/abs/2503.19075> `qadri2025thick`
- Argues for situated, community-defined evaluation; built through South Asian workshops.
- Borrow: the framework for our artist study (co-construct the rubric).

**j13. Dialogue with the Art World.** Qadri, R., Mirowski, P., Gabriellan, A., et al. arXiv:2412.14077, 2024; NeurIPS 2024
Creative AI Track (arXiv comment). <https://arxiv.org/abs/2412.14077> `qadri2024dialogue`
- Evaluates generative tools for culturally situated art via dialogues between artists, experts, and the tools.
- Borrow: an evaluation method beyond crowd ratings; also shows the Creative AI track accepts such work.

**j14. Community-informed rubrics.** Johnson, N., Sudharsan, D., Hamna, et al. "Evaluating AI-Generated Images of
Cultural Artifacts with Community-Informed Rubrics." arXiv:2604.02406, 2026; FAccT 2026 (arXiv comment).
<https://arxiv.org/abs/2604.02406> `johnson2026rubrics`
- Engages communities to define "cultural appropriateness" before automating measurement; case studies include Kerala.
- Borrow: closest method for Idea 5 (artist rubric); separate "systematise with community" from "automate".
- Differ: evaluates T2I images; no training loop.

**j15. Art and the science of generative AI.** Epstein, Z., Hertzmann, A., et al. arXiv:2306.04141, 2023.
<https://arxiv.org/abs/2306.04141> `epstein2023art`
- Expanded white paper of a Science article on generative AI's effects on art, authorship, labour and culture.
- Borrow: framing of authorship and the creative economy.

**j16. AI Art and its Impact on Artists.** Jiang, H. H., Brown, L., Cheng, J., et al. AIES 2023.
<https://doi.org/10.1145/3600211.3604681> `jiang2023aiart`
- Discusses harms of image generators to artists (labour, style mimicry, consent).
- Borrow: the ethics of imitating a living tradition; why we need consent and credit.

**j17. CARE Principles.** Carroll, S. R., Garba, I., Figueroa-Rodríguez, O. L., et al. "The CARE Principles for Indigenous
Data Governance." Data Science Journal 19, 2020. <https://doi.org/10.5334/dsj-2020-043> `carroll2020care`
- Collective benefit, Authority to control, Responsibility, Ethics for Indigenous data.
- Borrow: a data-governance frame for reference images from Mithila communities (Mithila is a regional, not
  formally "Indigenous", tradition — we use CARE as guidance only).

**j18. AI and traditional art forms.** Marella, V. C., Erukude, S. T., Veluru, S. R. arXiv:2509.07029, 2025.
<https://arxiv.org/abs/2509.07029> `marella2025traditional`
- A discussion paper on whether AI disrupts or enhances traditional arts (authenticity, data ethics, livelihoods).
- Borrow: framing only; light evidence.

---

## k. Learning from very few references / few-shot style

**k1. Textual Inversion.** Gal, R., Alaluf, Y., Atzmon, Y., et al. "An Image is Worth One Word." arXiv:2208.01618, 2022.
<https://arxiv.org/abs/2208.01618> `gal2022textualinversion`
- Learns a new word embedding from 3–5 images to represent a concept or style.
- Borrow: idea of learning a "Mithila" text token in CLIP space from ~40 images, to replace hand-written style prompts.
- Differ: for diffusion generation; we would use it inside the scorer.

**k2. DreamBooth.** Ruiz, N., Li, Y., Jampani, V., et al. arXiv:2208.12242, 2022; CVPR 2023 (arXiv comment).
<https://arxiv.org/abs/2208.12242> `ruiz2022dreambooth`
- Fine-tunes a T2I model on a few subject images with a prior-preservation loss.
- Borrow: prior preservation ≈ our KL / LoRA restraint.

**k3. StyleDrop.** Sohn, K., Ruiz, N., Lee, K., et al. "StyleDrop: Text-to-Image Generation in Any Style." arXiv:2306.00983,
2023. <https://arxiv.org/abs/2306.00983> `sohn2023styledrop`
- Learns a style from as little as one image with adapters and iterative training with feedback (human or CLIP).
- Borrow: iterative self-training on own outputs filtered by a scorer — like our SFT-on-best baseline.

**k4. InstantStyle.** Wang, H., Spinelli, M., Wang, Q., et al. arXiv:2404.02733, 2024. <https://arxiv.org/abs/2404.02733> `wang2024instantstyle`
- Separates style from content in image features to inject a reference style without training.
- Borrow: subtract content (subject) direction from reference embeddings so the reference score measures style, not subject.

**k5. B-LoRA.** Frenkel, Y., Vinker, Y., Shamir, A., Cohen-Or, D. "Implicit Style-Content Separation using B-LoRA."
arXiv:2403.14572, 2024. <https://arxiv.org/abs/2403.14572> `frenkel2024blora`
- Shows specific LoRA blocks capture style vs content from a single image.
- Borrow: style/content separation idea.

**k6. Few-shot image generation (cross-domain correspondence).** Ojha, U., Li, Y., Lu, J., et al. arXiv:2104.06820, 2021;
CVPR 2021 (arXiv comment). <https://arxiv.org/abs/2104.06820> `ojha2021fewshot`
- Adapts a GAN to a new domain from about 10 images while keeping diversity.
- Borrow: warns that small reference sets cause collapse/copying — we must measure diversity.

**k7. Tip-Adapter.** Zhang, R., Fang, R., Zhang, W., et al. arXiv:2111.03930, 2021. <https://arxiv.org/abs/2111.03930> `zhang2021tipadapter`
- Training-free few-shot CLIP adapter using a cache of few-shot image features.
- Borrow: exactly a "cache of 40 reference embeddings" — our reference score is a simple version; Tip-Adapter is a principled one.

**k8. CoOp.** Zhou, K., Yang, J., Loy, C. C., Liu, Z. "Learning to Prompt for Vision-Language Models." arXiv:2109.01134,
2021; IJCV 2022 (arXiv comment). <https://arxiv.org/abs/2109.01134> `zhou2021coop`
- Learns continuous prompt vectors for CLIP from few labelled images.
- Borrow: learn the style prompt from references vs hand-written prompts (Idea 3).

---

## Could not verify (left out of the counts and the .bib)

- Khan, Kumar, Ahluwalia, et al., a ShodhKosh journal paper using Madhubani as a case study with community-based
  analysis (found in web search; the PDF returned HTTP 403).
- A Semantic Scholar–listed paper said by a search summary to apply CycleGAN/StyleGAN2 to Madhubani, Warli, Pichwai
  and Chamba art (page returned 403; title on the URL did not match the summary).
- "Generative AI for reviving lost art traditions" (ResearchGate; not opened).
- Mane and Shrawankar 2023 (tribal art retrieval, IEEE SCEECS), Sharma and Jadon 2023 (Indian visual arts
  classification), Podder et al. 2021 (IHIRD) — seen only as references inside FolkTalent.
- The Narreddi technical report promised for "June 26" — not found.
- Venue of RLRF (c1) and StarVector (a1): search results suggest proceedings versions; we did not open them.
