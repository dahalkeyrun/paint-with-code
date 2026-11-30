import pypandoc, os

content = """# Project_idea: Reinforcement-Learning-Based Generative Painting with Code

## 1. Idea

Explore a system in which a coding-capable language model creates paintings by writing executable code rather than generating pixels directly.

The intended research direction is to develop a similar setup for a **low-resource, culturally or artistically specific painting domain**. The chosen domain may involve a particular traditional or regional painting style.

The system should be trained and evaluated using **free or no-cost resources wherever possible**, including free cloud-computing options. The project should begin with a modest, reproducible setup rather than assuming access to expensive GPU infrastructure.

The central research question is:

> Can reinforcement learning teach a coding language model to produce artwork in a specific painting style through visual and aesthetic feedback, using a resource-efficient training setup?

## 2. Reference Project

### Original author and project

- **Author:** Surya Narreddi
- **Project:** *Training AI to Paint with Code*
- **Original X post:** https://x.com/kickingkeys/status/2091570990048276897
- **Technical article / project write-up:** https://huggingface.co/blog/train-to-paint-with-code

The project demonstrates a language model generating JavaScript code that is executed by a painting renderer to create visual artwork. The model improves its outputs through reinforcement-learning-based optimization and feedback from visual evaluation.

## 3. Approach Used in the Reference Work

The broad approach combines code generation, a visual rendering environment, reward evaluation and reinforcement learning.

1. **Prompt and code generation**  
   A coding-capable language model receives a painting instruction and generates executable JavaScript.

2. **Painting environment**  
   The generated code runs in a browser-based graphics environment. The reference work uses JavaScript generative-art tooling, including `p5.brush`, to produce painterly effects.

3. **Rendering**  
   The environment executes the code and produces an image that can be evaluated.

4. **Reward and evaluation**  
   The generated artwork receives feedback from evaluation components. The reference approach combines technical validity checks with visual preference or aesthetic evaluation.

5. **Reinforcement learning**  
   Group Relative Policy Optimization (GRPO) is used to improve the model's code-generation behaviour based on reward feedback.

6. **Iterative improvement**  
   The generation, rendering, evaluation and optimization process repeats.

This is not conventional pixel-by-pixel image generation. The model learns to express visual content through a sequence of drawing instructions encoded as a program.

## 4. High-Level System Structure

```text
Painting prompts and reference images
                 |
                 v
       Coding language model
                 |
       Generates JavaScript
                 |
                 v
       Painting environment
       (JavaScript renderer)
                 |
                 v
          Rendered artwork
                 |
                 v
       Reward / evaluation
       - Code validity
       - Subject similarity
       - Aesthetic preference
                 |
                 v
       Reinforcement learning
              (GRPO)
                 |
                 v
        Updated language model
                 |
                 +------> Repeat
```

### Main components

| Component | Purpose |
|---|---|
| Reference collection | Defines the target painting domain and visual characteristics |
| Coding language model | Converts painting instructions into executable drawing code |
| Painting renderer | Executes drawing code and produces images |
| Evaluation system | Assesses validity, subject representation and visual preference |
| Reward function | Combines evaluation signals into a training reward |
| RL optimization | Updates the model to improve future generated artwork |
| Experiment tracking | Records outputs, rewards, configurations and model comparisons |

## 5. Proposed Adaptation

The proposed work is to investigate a similar approach for a **specific painting tradition or visual-art domain that receives limited representation in existing generative-art research**.

The project should retain the general code-based painting and reinforcement-learning concept while adapting the visual references, rendering capabilities and evaluation criteria to the selected domain.

The target is a resource-efficient, reproducible experiment. Free tools and free cloud-computing tiers should be considered first. Paid GPU infrastructure should not be assumed as a requirement.

The project is intended as an exploration of whether a model can learn domain-specific visual characteristics through reward-based feedback, rather than simply imitate a collection of images.

## 6. Sources and Related Resources

### Primary project

- Surya Narreddi — *Training AI to Paint with Code*  
  https://huggingface.co/blog/train-to-paint-with-code
- Original X demonstration  
  https://x.com/kickingkeys/status/2091570990048276897

### Reproduction and implementation resources

- Hugging Face — Paint with Code collection (models, datasets and environment resources)  
  https://huggingface.co/collections/FineEnvs/paint-with-code
- `p5.brush` — JavaScript brush and generative painting library  
  https://github.com/acamposuribe/p5.brush
- Hugging Face TRL — reinforcement-learning training library  
  https://github.com/huggingface/trl
- OpenEnv — environment framework  
  https://github.com/huggingface/openenv

### Free or accessible experimentation platforms

- Google Colab  
  https://colab.research.google.com/
- Kaggle Notebooks  
  https://www.kaggle.com/code
- Hugging Face  
  https://huggingface.co/

## 7. Scope and Constraints

- Focus on a particular painting domain rather than general-purpose image generation.
- Preserve the central idea of generating artwork through executable drawing code.
- Explore reinforcement learning and aesthetic feedback as the model-improvement mechanism.
- Prefer open-source components and publicly accessible research resources.
- Prioritize free compute options and resource-efficient experiments.
- Treat the original project as a reference architecture, not a requirement to reproduce its exact model, dataset, hardware or training scale.

---

*This document captures the research idea and the reference architecture discussed so far. It intentionally leaves implementation choices and detailed execution planning open for further investigation.*
"""

out = "/mnt/data/research_idea_painting_with_code.md"
pypandoc.convert_text(content, "md", format="md", outputfile=out, extra_args=["--standalone"])
print(out, os.path.getsize(out))
 
