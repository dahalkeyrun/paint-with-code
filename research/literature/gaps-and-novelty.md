# Gaps, research questions and novelty candidates

> The main model was changed to Qwen3.5-35B-A3B after this was written. Where this file says "small model" or 1.5B-7B, `research/plan.md` wins.
> Borders are supported by sources S1, S8 and S19 in `research/mithila/sources.csv`; double borders only by S8.

Entry numbers (a1, c3, …) refer to [`related-work.md`](related-work.md); B1–B8 to [`base-work.md`](base-work.md).
Written 2026-12-30. Nothing here is a result. Every "novel" statement below is limited to the searches listed.

## How the novelty checks were done

| Source | What we did | Limits |
|---|---|---|
| arXiv | Queried the arXiv API (`export.arxiv.org`, title+abstract field search) with the queries listed under each idea, on 2026-12-30. | Abstract-level search only. Papers outside arXiv are missed. |
| General web search | Several queries (listed per idea) through a web search engine, which also returns IEEE, Springer, ScienceDirect, ResearchGate and Semantic Scholar pages. | Not a systematic review. Some pages returned 403 and could not be read. |
| Crossref | Bibliographic search for Madhubani / Mithila titles. | Titles only. |
| Semantic Scholar API | Tried; **HTTP 429 (rate limit)**, so not used. | — |
| Google Scholar | **Not queried directly.** | Claims below do not cover it. Re-check before submission. |

Standard wording used below: "we found no prior work combining X and Y in searches of arXiv and a general web search
on 2026-12-30". This is not a claim that none exists.

---

## 1. Research problem

Mithila (Madhubani) painting is a living art of the Mithila region, practised in Janakpur and Madhesh Province of
Nepal as well as in Bihar, India, with its own visual grammar: framed borders, double outlines, densely filled
space, flat natural colours, and a vocabulary of motifs such as fish, peacock, lotus, sun and moon. (Colours,
motifs and filled space are described in i9; borders and double outlines come from the project brief, are **not**
covered by i9, and must be confirmed from i10 or by artists.)
Generative AI barely covers it: computational work is almost all classification (i1–i3), the one generation paper we
could verify uses a pixel diffusion model (i4), and cultural benchmarks show that image models and their metrics miss
cultural expectations (j1, j10). Code-based painting (B1, B2) gives an editable artwork, but it has only been tried
on one Western watercolour subject, with a 35B model, a paid VLM judge and model-made references.
We ask whether a **small open code model (1.5B–7B)** can be trained with **GRPO on one university GPU cluster** to
write SVG paintings that follow the Mithila grammar, using a reward built from **about 40 licensed human
paintings** and **checkable rules**, and whether the gains hold up with a held-out evaluator and with Mithila artists.

---

## 2. Research questions (each sized for one GPU cluster)

Fixed for all three: same prompt, gate, renderer, subjects and held-out split for every method (project rule).
Compute per run is **not yet measured on the KU HPC**; T2 measured one GRPO step for the 1.5B model at 140 s and
7.2 GB peak on a Kaggle T4 with 4 generations (project fact). Plan runs only after a timing step on the HPC.

**RQ1 — Does RL add anything over sampling?**
Does GRPO with the current CLIP + reference reward improve a 1.5B (and, if time allows, 7B) coder's Mithila SVG over
(a) the base model, (b) best-of-N with the **same number of samples** as training used, and (c) SFT on the
best-of-N picks — measured on **held-out subjects** with the DINOv2 held-out evaluator and blind pairwise human
ratings?
*Why it matters:* e11 finds RLVR often only sharpens what sampling already finds. Neither base post compared to
best-of-N (B7).
*Test:* 3 training seeds × 1 model; 3 baselines; one evaluation set. Report a negative result if GRPO ≈ best-of-N.

**RQ2 — Do checkable Mithila-grammar rewards help, and which parts get hacked?**
Does adding (or substituting) rule-based rewards from the Mithila grammar — computed on pixels and on the SVG code —
change held-out evaluator scores and artist ratings compared with CLIP alone? Which reward components does the
policy exploit, and how fast?
*Why:* c3 and f7 show CLIP-type scores miss SVG errors and are hacked; h4 says narrower rewards are not automatically
safe. No one has measured this for a cultural style (Idea 1).
*Test:* 3 reward arms (CLIP only / rules only / CLIP + rules) × 2 seeds, same budget. Track each sub-score, the
held-out evaluator and a fixed hack checklist every N steps.

**RQ3 — What style signal can 40 references support?**
With about 40 reference paintings, which style signal best agrees with artist judgements: zero-shot CLIP style
prompts, a few-shot probe on CLIP features (mean similarity, linear probe, Tip-Adapter-style cache, learned prompt),
or the rule score? Does the signal that agrees best with artists also train the best policy?
*Why:* k7, k8 and d15 suggest few-shot reference signals; their behaviour **as an RL reward** with ~40 images is
untested in our searches (Idea 3).
*Test:* first offline (no training): correlate each signal with artist pairwise choices on a fixed set of base and
best-of-N images. Then train only the top 1–2 signals.

---

## 3. Candidate contributions and untested ideas

Order: the seven requested ideas, then our additions. "Cheapest experiment" assumes the existing gate, renderer and
scorer.

### Idea 1. Rule-based, verifiable style rewards from the Mithila grammar
- **Idea:** compute rewards that a script can check on the rendered image: a closed **border** band (often
  patterned), **double outlines** on figures (two parallel strokes), **filled space** (low empty area), a
  **palette** close to Mithila colours (red, yellow, black, green, blue from natural pigments; i9), and a **motif
  count** within a range. Combine with CLIP or use alone. Then test which components the policy hacks.
- **Why it might help:** rules are transparent and cheap (no GPU), and each is tied to a named feature an artist can
  confirm or reject. They directly target CLIP's blind spots on colour and counts (f7).
- **Closest prior work:** c3 RULER (rubric rewards with a stylistic axis, but judged by a VLM from text);
  c4 GeoSVG-RL (executable geometric rules, but for diagrams); c11 ChartMaster (attribute rewards against a target
  chart); e4 DeepSeek-R1 (rule rewards for maths).
- **Novelty check:** arXiv API queries `abs:"folk art" AND abs:"reinforcement learning"` (0 hits),
  `abs:"traditional art" AND abs:"reinforcement learning"` (0), `abs:SVG AND abs:style AND abs:reinforcement` (3 hits:
  SVG-Score, RefineSVG, one unrelated), `abs:SVG AND abs:symmetry AND abs:reward` (0),
  `abs:"rule-based reward" AND abs:image AND abs:aesthetic` (2, neither about art style). Web search "reinforcement
  learning language model SVG code folk art OR Madhubani OR Mithila style reward" returned only general SVG-RL work
  (c1, c3, a7, c2, c6). **We found no prior work combining rule-based rewards derived from a traditional art
  grammar with RL for code-generated paintings, in searches of arXiv and a general web search on 2026-12-30.**
- **Risk:** rules may be hacked (thick border + random fill), may encode an outsider's simplification of the style,
  and some may be wrong: Ghosh (i9) says the art "lacks symmetry", so we **drop symmetry** unless artists say
  otherwise. Rules must be agreed with artists **before** the first real training run (project rule: no reward changes
  after it).
- **Cheapest experiment:** offline only. Score the ~40 references, the held-out references, the 14 existing cheat
  drawings, and 200 base-model samples with each rule. Pass if every rule ranks real paintings above cheats (same idea
  as the scorer tests C1–C4). Cost: CPU minutes.

### Idea 2. Rewards on the SVG code as well as pixels
- **Idea:** parse the gated SVG and reward structure: a border element drawn first, figures in separate `<g>` groups,
  count of distinct motifs, repetition of a motif, number of shapes within a budget, layer order (background → border
  → figures → details). Optionally use leave-one-out renders (f8) to check that each element changes the image.
- **Why:** code features are exact, cheap and harder to fake with texture; they reward the *editability* that is the
  point of code art (B1).
- **Closest prior work:** a16 CTRL-S (code-efficiency reward); c1 RLRF (code-length efficiency); c4 GeoSVG-RL
  ("code cleanliness"); c12 MSRL (rule-based rewards on code details); a7 SVGen (structural integrity, per search
  summary); f8 (structural metrics, evaluation only).
- **Novelty check:** prior work **does** use code-level rewards (above), so code rewards alone are not new. Our
  searches (`abs:SVG AND abs:reward AND abs:reinforcement` 17 hits; `abs:"symbolic" AND abs:"reward" AND
  abs:"structure" AND abs:SVG` 1 hit; web search on SVG reward design) found code rewards for **efficiency,
  validity and layout**, but **no prior work using code-level rewards that encode an art style's composition rules**,
  in arXiv and a general web search on 2026-12-30.
- **Risk:** the model may satisfy structure with meaningless groups; code rules can disagree with the picture.
- **Cheapest experiment:** compute the code features on 200 base samples and correlate with the pixel rules of Idea 1
  and with CLIP. If they are near-duplicates (B1 found 0.85–0.95 correlation between its judges), drop the redundant ones.

### Idea 3. A style probe from ~40 references vs zero-shot CLIP prompts
- **Idea:** replace or support hand-written Mithila style prompts with a signal learned from the references:
  (a) mean top-k cosine (current), (b) logistic probe on CLIP features (Mithila vs negatives such as generic clipart,
  other folk arts, cheats), (c) a Tip-Adapter-style cache (k7), (d) a learned prompt vector (k8/k1).
- **Why:** text prompts may not know "Mithila" well (j1, j7); a few-shot probe uses the actual paintings.
- **Closest prior work:** k7 Tip-Adapter, k8 CoOp, k1 Textual Inversion (few-shot CLIP/text adaptation, not
  rewards); d15 Adv-GRPO (reference images as reward positives, larger sets); b11 SPIRAL (discriminator reward);
  d6 HPS (CLIP + head as reward).
- **Novelty check:** `abs:"few-shot" AND abs:"reward model" AND abs:style AND abs:image` (0 hits);
  `abs:"style" AND abs:"reward" AND abs:"reference images" AND abs:"reinforcement"` (2 hits: d15 Adv-GRPO and a
  personalised preference paper). **We found no prior work testing a style reward built from about 40 reference
  paintings against zero-shot CLIP prompts as an RL reward for code generation, in arXiv and a general web search
  on 2026-12-30.** d15 is the nearest; it differs in scale and in using a pixel generator.
- **Risk:** a probe on 40 images overfits and is easy to hack; it may reward copying a reference (g12). Needs a
  held-out set of references that the probe never sees.
- **Cheapest experiment:** leave-one-out over the 40 references: does each signal rank the left-out painting above
  cheats and other folk art? Then compare with artist pairwise picks (RQ3). CPU/laptop scale.

### Idea 4. Reusable motifs (`<defs>`/`<use>`/`<pattern>`) vs raw shapes
- **Idea:** two gate/allowlist arms: (A) raw shapes only (current), (B) also allow `<defs>`, `<use>`, `<pattern>`
  (and maybe `<symbol>`), so a fish or border tile is defined once and repeated.
- **Why:** Mithila borders and fills are built from repeated units; reuse makes long repetitive patterns possible
  within a small token budget and makes the code more editable. The chapter title in i11 points to repetition as a
  style feature (chapter not read).
- **Closest prior work:** none specific found. a3 LLM4SVG and a16 CTRL-S care about structure; c1 rewards compact code.
- **Novelty check:** `abs:SVG AND abs:"reusable"` (9 hits; none on LM policies learning reuse);
  `abs:"vector graphics" AND abs:"pattern" AND abs:"language model" AND abs:"reuse"` (0); web search "LLM generate
  SVG `<use>` `<defs>` `<pattern>` reuse motifs compact code reward" found only code-length rewards. **We found no
  prior work comparing reusable-motif SVG against raw shapes for RL-trained code painting, in arXiv and a general web
  search on 2026-12-30.**
- **Risk:** **safety** — `<use>` and `<pattern>` can reference external resources or explode render cost
  (recursive/nested uses). The gate must allow only internal `#id` references, cap nesting and count, and the
  renderer must have a time/size limit. Changing the gate needs the user's approval and new gate tests; never loosen
  existing checks.
- **Cheapest experiment:** prompt-only: sample 200 SVGs from the base model under each allowlist and compare gate pass
  rate, token length, shape count and CLIP/rule scores. No training.

### Idea 5. Community-in-the-loop evaluation with Mithila artists from Janakpur
- **Idea:** (1) co-design a short rubric with Janakpur Mithila artists (e.g. border, line work, filling, colour,
  motif correctness, "would you call this Mithila?"), (2) blind pairwise comparisons of base / best-of-N / SFT / GRPO
  outputs on held-out subjects, (3) use the ratings to *validate* rewards (not to train on, at first).
- **How it differs from crowd ratings:** raters hold the tradition and can say *why* (d5 Pick-a-Pic and d6 HPS use
  general users); the rubric is defined with them, not for them (j12 thick evaluation, j14 community-informed
  rubrics); disagreements between sub-traditions are data, not noise; raters must give informed consent, be paid
  fairly, and be credited if they wish. 
- **Closest prior work:** j12 Qadri et al. 2025 (South Asian workshops); j14 Johnson et al. 2026 (rubrics with
  communities incl. Kerala); j8 CCUB (evaluators with a personal tie to the culture); j13 (artist–expert dialogues);
  i6 AipanVR (interviews with 10 Aipan designers); i12 Bhandari 2026 (participatory Mithila art in Nepal).
- **Novelty check:** web search "Mithila artists evaluation of AI generated Madhubani images community study"
  returned j14, j12, j13 and an unverified ShodhKosh paper (403; listed under "Could not verify"). arXiv search for
  "mithila" / "madhubani" returned no art papers. **We found no prior work in which Mithila artists evaluated
  AI-generated Mithila images or helped define a reward or rubric for training, in arXiv and a general web search on
  2026-12-30.** The unverified ShodhKosh paper may be close and must be read.
- **Risk:** recruitment and travel cost; small number of raters; power imbalance; risk of extracting knowledge without
  benefit. Results may be negative or critical — that is valid and publishable.
- **Cheapest experiment:** a pilot with 2–3 artists: 20 blind pairs + rubric on paper or a phone form, plus a short
  interview. Measure agreement between artists and between artists and each automatic signal.

### Idea 6. Curriculum over the Mithila grammar (border → outline → motif → fill)
- **Idea:** stage the prompt or reward weights: first reward a valid border, then double outlines, then the motif,
  then filled space and palette.
- **Why:** small models fail early (many gate rejects, near-zero reward variance → no GRPO signal; e6 DAPO's dynamic
  sampling exists for this reason).
- **Closest prior work:** c12 MSRL (text rules first, then visual), f6 VectorGym (curriculum + GRPO), a7 SVGen
  (curriculum + RL), and Paniego's untested easy-to-hard reference idea (B2).
- **Novelty check:** `abs:SVG AND abs:curriculum AND abs:reinforcement` (3 hits: a7, f6, and GVR-Coder, a diagram
  SVG paper). Curricula for SVG RL exist. **We found no prior work ordering an RL curriculum by the composition
  stages of a traditional art form, in arXiv and a general web search on 2026-12-30.** Novelty is small; treat as an
  engineering ablation.
- **Risk:** changing reward weights mid-run breaks the project rule unless the schedule is fixed in advance and used
  for every method; adds a design choice that can be tuned to the test set.
- **Cheapest experiment:** fixed two-stage schedule vs constant weights, 1 seed each, short runs; compare reward
  variance per group and gate pass rate in the first 50 steps.

### Idea 7. Supervised warm-start before GRPO for small models
- **Idea:** before GRPO, SFT on (a) best-of-N picks from the base model, or (b) SVG traced from the training
  references (b5 LIVE), so the 1.5B model starts with valid, filled, bordered SVG.
- **Why:** small models produce many invalid or near-blank SVGs; with all-zero groups GRPO gets no gradient. Paniego
  listed SFT on pool sources as future work (B2).
- **Closest prior work:** e4 DeepSeek-R1 cold start; a8 Reason-SVG, c14 CAD-Coder, c10 TikZilla, c4 GeoSVG-RL all
  use SFT then RL.
- **Novelty check:** SFT→RL is standard (above). **Not a novelty claim.** The only new question is whether tracing 40
  human paintings into SVG for SFT helps or causes copying; `abs:SVG AND abs:"few-shot" AND abs:style` returned
  0 hits on arXiv on 2026-12-30.
- **Risk:** SFT on traced references teaches near-copies (g12); then the reference score rewards copying. Must use
  training references only and run a copy check against them.
- **Cheapest experiment:** SFT on best-of-N picks (no traced references), 1 epoch; compare gate pass rate and reward
  variance at GRPO step 0 vs the base model.

### Idea 8 (ours). Hack audit: proxy-vs-gold curves for a cultural style
- **Idea:** follow Gao et al. (h5): plot training reward (proxy) against the held-out DINOv2 evaluator and artist
  ratings (gold-ish) over steps; label each found hack with the Goodhart taxonomy (h2).
- **Why:** gives a useful result even if GRPO does not beat baselines.
- **Closest prior work:** h5 (synthetic gold RM), d1/d11 (aesthetic over-optimisation), c3 (CLIP hacking in SVG).
- **Novelty check:** we found no proxy-vs-gold over-optimisation study for code-generated paintings of a
  traditional art form, in arXiv and a general web search on 2026-12-30 (same searches as Ideas 1 and 5).
- **Risk:** DINOv2 is still a proxy; human ratings are expensive, so only a few checkpoints can be rated.
- **Cheapest experiment:** save checkpoints every N steps in RQ1 runs; evaluate offline.

### Idea 9 (ours). Conservative reward combination (min / penalty) instead of a weighted sum
- **Idea:** combine CLIP and rule scores with a soft minimum or "rule gate" so a high CLIP score cannot offset a
  missing border.
- **Why:** h6 shows conservative ensembles reduce over-optimisation.
- **Closest prior work:** h6 Coste et al. (ensembles of learned RMs for text).
- **Novelty check:** not searched separately; treat as an ablation, not a claim.
- **Risk:** sparse reward early in training.
- **Cheapest experiment:** offline ranking test as in Idea 1.

### Idea 10 (ours). Copy and diversity guard
- **Idea:** report (and optionally penalise) near-copies of training references (DINOv2/LPIPS nearest neighbour,
  g10, g12) and within-group diversity, since a 40-image reference score invites copying and mode collapse (B2, k6).
- **Closest prior work:** g12 (replication in diffusion), k6 (few-shot collapse).
- **Novelty check:** not a novelty claim; it is a required control.
- **Cheapest experiment:** nearest-neighbour distances for base and trained samples vs held-out references.

### Idea 11 (ours). Prompt language: English vs Nepali / Maithili subject names
- **Idea:** check whether CLIP/SigLIP 2 (g4) subject scores and the policy behave differently when subjects are given
  in Nepali or Maithili (e.g. motif names), as a cultural-competence probe (j11).
- **Novelty check:** not searched in depth; **untested**.
- **Risk:** CLIP is weak in these languages; may just add noise.
- **Cheapest experiment:** offline subject-score test on 20 images with translated prompts (translations checked by a
  speaker).

---

## 4. Threats to validity

1. **Proxy reward.** CLIP ViT-L/14 is not trained on Mithila art; it may prefer realistic or textured images (f7, c3, j1).
2. **Evaluator is still a proxy.** DINOv2 held-out similarity is independent of CLIP but rewards closeness to 40ish
   references, not quality. CSD is not independent (g6).
3. **Tiny, narrow reference set.** ~40 images may be dominated by one sub-style (Bharni vs Kachni vs Godna; Bihar vs
   Nepal; caste lineages, i10–i11). "Mithila style" in results means "this reference set".
4. **Licence and consent.** Images without a clear licence or artist consent cannot be used (project rule); this
   biases the set toward images that are online and licensed.
5. **Rules encode our reading of the grammar.** Some may be wrong (symmetry, i9). Validate with artists first.
6. **Scorer chosen on our own drawings.** The CLIP size and checks were chosen on 14 hand-made drawings (docs/04);
   repeat the checks for Mithila before the first real run.
7. **RL vs sampling confound.** Gains may come from sampling, not learning (e11). Compare with best-of-N at equal
   sample budget.
8. **One or few seeds.** Call it a pilot unless ≥3 seeds agree.
9. **Copying.** High reference scores may mean near-copies (g12, k6).
10. **Rater effects.** Few artists, possible desire to please researchers, order effects. Use blind, randomised
    pairs and report agreement.
11. **Subject leakage.** Held-out subjects and references must never enter training or prompt tuning.
12. **TRL default drift.** Defaults (`beta`, `loss_type`, `scale_rewards`) differ by version (B5); pin and record.
13. **Cultural harm.** Outputs could be mistaken for or sold as artists' work. Label outputs as machine-made and do
    not claim authenticity (project rule: never claim authentic Nepali art).

---

## 5. Recommended paper framing

**Title ideas**
- "Painting Mithila with Code: Small-Model GRPO with Verifiable Folk-Art Grammar Rewards"
- "Can a Small Code Model Learn Mithila? Rule, Reference and CLIP Rewards for RL-Trained SVG Painting"
- "From Watercolour to Mithila: Extending 'Training AI to Paint with Code' to a Nepali Folk Tradition on a University Cluster"

**Framing.** Present the work as an extension of Narreddi and Franz (B1), using Paniego's open settings (B2) as the
engineering baseline, moved to (i) a cultural style with human references, (ii) small models on university compute,
(iii) checkable rewards with an explicit hack audit, and (iv) evaluation by the tradition's own artists.

**One main claim we could defend (shape depends on results):**
"On held-out subjects, [adding Mithila-grammar rules to the CLIP reward / GRPO training] [does / does not] move a
≤7B code model's SVG paintings closer to what Mithila artists judge as Mithila than the base model and best-of-N at
equal sample budget, and we document which reward components the model exploits."
Both a positive and a negative answer are publishable if the baselines, held-out split and hack audit are sound.
Do not claim authenticity, generality to other styles (unless a second style is run), or that the model "learned
Mithila".

**Venues (links opened 2026-12-30 unless marked)**

| Venue | Fit | Status / dates found |
|---|---|---|
| ICCC'27, 18th Int. Conf. on Computational Creativity — <https://easychair.org/cfp/iccc27> | creative AI, evaluation, ethics; special topic "Creative Voice" | Abstract 22 Feb 2027, full paper 1 Mar 2027; San José State University, 21–25 Jun 2027 (EasyChair page). Official site <https://computationalcreativity.net/iccc27/> resolved but not read. |
| C3NLP 2027, 5th Workshop on Cross-Cultural Considerations in NLP @ ACL 2027 — <https://www.aclweb.org/portal/content/5th-workshop-cross-cultural-considerations-nlp> | cultural AI; explicitly lists multimodal cultural expression | Direct submission 25 Apr 2027; Kyoto, 18 or 19 Aug 2027. |
| NeurIPS Creative AI Track — <https://neurips.cc/Conferences/2026/CallForCreativeAI> | creative AI papers/artworks; j13 appeared here in 2024 | 2026 page opened (theme "Agency"); details truncated. Search results (not opened) said 2026 was non-archival, 2–6 pages, deadline extended to 10 Aug 2026. 2027 call not seen; expect a similar mid-year deadline — **check**. |
| CVPR AI for Content Creation (AI4CC) workshop — <https://ai-for-content-creation.github.io/> | generative content creation | 2026 edition at CVPR 2026 (3 Jun 2026, Denver); page shows no deadline. 2027 edition not seen. |
| EvoMUSART (AI in music, sound, art and design) — <https://www.evostar.org/2027/> | art + AI, LNCS | 2027 deadline was 1 Nov 2026 (16 Nov shown too) — **passed**. Next edition likely ~Nov 2027 (inference, not checked). |
| FAccT / AIES | community evaluation, cultural harms (j5, j12, j14 published there per arXiv comments) | Sites not opened; deadlines **not checked**. |

Suggested path: a short pilot paper (methods + offline reward tests + first GRPO results) to C3NLP 2027 or ICCC'27;
the full study with artist evaluation to a later NeurIPS Creative AI track or FAccT/AIES.

---

## 6. Decisions that need the user (project rules)

- Any new reward term (Ideas 1–3, 9) or gate change (Idea 4) must be fixed **before the first real training run**,
  or every baseline must be redone. Ask before changing.
- Artist study: consent, payment and credit.
- HPC GPU type, quota and queue limits on the KU cluster were **not checked** here.
