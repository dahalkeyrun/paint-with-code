# 10. Architecture: what, who, when

Five pictures: the parts, one training step, the order of tasks, the calendar, and a work session.
Task details are in [03-plan.md](03-plan.md). Live status is in [02-progress.md](02-progress.md).

## 1. The parts and where they run

```mermaid
flowchart TB
  subgraph DATA["Data in git"]
    TR["52 train paintings"]
    HO["12 held-out paintings"]
    DOM["Domain file: subjects and prompts"]
  end
  subgraph KAGGLE["Kaggle T4 GPU"]
    MODEL["Qwen2.5-Coder 1.5B + LoRA"]
    GRPO["GRPO training"]
  end
  subgraph CORE["Shared code in src/paintcode, runs on both"]
    GATE["Gate: is the SVG safe and valid?"]
    FLAT["Flat render"]
    CLIP["Scorer: CLIP ViT-L/14"]
    REW["Reward 0 to 1"]
    ZERO["Reward 0"]
    TEX["Oil texture, display only"]
  end
  subgraph LAPTOP["Laptop"]
    RUNS["results/runs"]
    EVAL["Evaluator: DINOv2"]
    APP["Web app"]
    PRE["preflight"]
  end
  PEOPLE["People"]
  GH["GitHub, private"]

  DOM --> MODEL
  MODEL -->|SVG code| GATE
  GATE -->|valid| FLAT
  GATE -->|rejected| ZERO
  FLAT --> CLIP
  TR --> CLIP
  CLIP --> REW
  REW --> GRPO
  ZERO --> GRPO
  GRPO -->|updates LoRA| MODEL
  FLAT --> TEX
  TEX -->|pictures| RUNS
  REW -->|scores| RUNS
  RUNS --> APP
  RUNS --> EVAL
  HO --> EVAL
  EVAL -->|held-out score| RUNS
  APP <-->|blind ratings| PEOPLE
  PRE -->|OK, then push| GH
```

Three walls that must never be crossed:
- Held-out paintings and DINOv2 never reach training.
- The textured picture is never scored.
- SVG that failed the gate is never rendered.

## 2. One GRPO step: what happens after what

```mermaid
sequenceDiagram
  autonumber
  participant T as GRPO trainer
  participant M as Model
  participant G as Gate
  participant R as Renderer
  participant S as CLIP scorer
  participant D as Disk
  T->>M: Paint a sunset over mountains, 8 tries
  M-->>T: 8 SVG replies
  loop each reply
    T->>G: check
    alt rejected
      G-->>T: reward 0 and the reason
    else valid
      G->>R: cleaned SVG
      R->>S: flat picture
      S-->>T: style, subject, reference
      R->>D: textured picture
    end
  end
  T->>D: code, scores and reasons of all 8
  T->>M: make the better tries more likely
  Note over T,D: checkpoint every 10 steps
```

The drawing shows the logic. The code scores the valid pictures of a step together, to save time.

Reward = 0.05 + 0.95 x (0.4 style + 0.4 subject + 0.2 reference) x min(1, coverage / 0.15).

## 3. Order of tasks and decisions

```mermaid
flowchart TD
  T0["T0 Setup"]:::done --> T1["T1 Kaggle access"]:::done
  T1 --> T2["T2 One GPU step"]:::done
  T2 --> T3A["T3 Validity check, 48 samples"]:::now
  T3A --> V{"50% or more valid?"}
  V -->|no, first time| P["Clarify the prompt once"]
  P --> T3A
  V -->|no, second time| ASK["Stop, ask the user"]:::user
  V -->|yes| FZ["User approves the freeze"]:::user
  FZ --> T3B["T3 Baseline, 128 samples"]
  T3B --> T4["T4 User judges 30 pairs"]:::user
  T4 --> A{"Scorer agrees with the user?"}
  A -->|below 55%| ASK
  A -->|55% or more| T5["T5 GRPO, 30 steps"]
  T5 --> T6{"T6 User decides, Thursday night"}:::user
  T6 -->|works| T7A["T7a GRPO, 100 steps"]
  T6 -->|fails, flat or cheating| T7B["T7b Best-of-N + SFT, not RL"]
  T7A --> T8["T8 Evaluation and blind ratings"]
  T7B --> T8
  T8 --> T9["T9 Report and demo"]
  T9 -.->|only with spare days| T10["T10 Second seed, then Mithila"]
  classDef done fill:#cfe8d5,stroke:#2c6146,color:#12211b
  classDef now fill:#f6dfa6,stroke:#9a6b12,color:#2a1c00
  classDef user fill:#d5e0f2,stroke:#23406b,color:#0f1c30
```

Green: done. Yellow: now. Blue: only the user can decide.
Between 55% and 70% agreement, continue but report it as a limit. The exact rules are in the plan.

## 4. Who does what, and when

| When | Task | User | Agent | Kaggle | Output |
|---|---|---|---|---|---|
| Mon 30 Nov | T0, T1 | verified the phone | built code, app, docs | | repository |
| Tue 1 Dec | T2 | | submitted, read the log | 1 GRPO step | 7.2 GB, 140 s |
| Tue 1 - Wed 2 | T3 check | | submit, read rejection reasons | 48 samples | valid rate |
| Wed 2 | T3 baseline | **approve the freeze** | freeze, upload new version, submit | 128 samples | `base-15b` |
| Wed 2 | T4 | **judge 30 pairs** | nothing: must not answer | | agreement % |
| Thu 3 | T5 | look at the pictures | submit, import rollouts, write numbers | 30 steps | `k-30` |
| Thu 3 night | T6 | **decide T7a or T7b** | list the evidence | | decision |
| Fri 4 | T7 | | submit, download, import | GRPO or SFT | `grpo-1` or `sft-1` |
| Sat 5 | T8 | **find 5-10 raters** | best-of-N, evaluate, tables | | results table |
| Sun 6 | T9 | **write claims, submit** | draft sections, demo | | report |
| + 2-3 days | T10 | decide if worth it | second seed, then Mithila | training | optional |

An agent without a browser cannot use Kaggle. Then the user does the clicks in [05-kaggle-guide.md](05-kaggle-guide.md).

```mermaid
gantt
  title Plan, deadline Sunday 6 December 2026
  dateFormat YYYY-MM-DD
  axisFormat %a %d
  section Done
  T0 and T1 Setup and access :done, 2026-11-30, 1d
  T2 One GPU step :done, 2026-12-01, 1d
  section Baseline
  T3 Check and baseline :active, 2026-12-01, 2d
  T4 User judges the scorer :2026-12-02, 1d
  section Training
  T5 GRPO 30 steps and T6 :crit, 2026-12-03, 1d
  T7 Long GRPO or SFT :2026-12-04, 1d
  section Results
  T8 Evaluation and ratings :2026-12-05, 1d
  T9 Report and demo :2026-12-06, 1d
  Extra days if allowed :2026-12-07, 3d
```

## 5. Every work session

```mermaid
flowchart LR
  A["git pull"] --> B["Read AGENTS, progress, plan"]
  B --> C["Do ONE task"]
  C --> D["Check Done-when with real output"]
  D --> E["Update progress log"]
  E --> F["preflight"]
  F -->|STOP| C
  F -->|OK| G["Commit"]
  G --> H{"User asked to push?"}
  H -->|yes| I["Push"]
  H -->|no| J["Stop and report"]
```
