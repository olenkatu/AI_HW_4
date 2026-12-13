---
base_model: google/gemma-3-4b-it
library_name: peft
language:
- uk
tags:
- lora
- math
- tool-use
- ukrainian
---
# gemma3-4b-ukr-math-tool-lora

A LoRA adapter for `google/gemma-3-4b-it` that solves grade-5 math word problems in Ukrainian by **writing a short Python program**. The program is executed separately, and its printed output is the answer. Made for Homework 4 of the UCU Artificial Intelligence 2026 course (Kaggle competition `ukrainian-school-math-slm-hw4-ucu-ai-2026`).

## Training data
- **Source problems:** 1,220 problems from the competition `train.csv` (the 80% training part of a fixed stratified split, seed 42). The 306-problem validation part and the test set were **not** used for training.
- **Synthetic solutions:** for each problem, `Qwen/Qwen3-4B` (non-thinking mode, greedy decoding, max 300 new tokens, used only as a teacher) wrote a Python solution, prompted with rules plus 5 hand-written examples. Each program was executed in a separate process, and a solution was kept only if its printed result matched the reference answer from `train.csv`.
- **Result:** 1,164 of 1,220 solutions passed the filter (teacher accuracy 95.4%). These (problem, code) pairs form the SFT set. No test problems, test answers or external copies of the dataset were used.

## Training setup
- LoRA r=16, alpha=32, dropout 0.05, on all attention and MLP projections of the language model (29.8M trainable parameters, 0.69%).
- 2 epochs, effective batch size 16 (4 x 4 accumulation), 144 optimizer steps, AdamW, lr 2e-4 with warmup and linear decay.
- bf16, gradient checkpointing, loss only on the completion (the code block). About 1.7 hours on a Kaggle T4.

## Results (validation: 306 problems from train.csv, same split for every method)
| Method (google/gemma-3-4b-it) | Accuracy |
|---|---|
| Chain-of-thought | 0.8627 |
| Tool use, hand-written rules and examples in the prompt (v2) | 0.9248 |
| Tool use v2 with chain-of-thought fallback | 0.9379 |
| **This adapter (tool use)** | **0.9837** |
| **This adapter with chain-of-thought fallback of the base model** | **0.9869** |

Kaggle public leaderboard with this adapter: 0.99344.

## Prompt format
The adapter was trained with this prompt as the user turn (Gemma chat template applied):
```
Розв'яжи задачу з математики для 5 класу, написавши коротку програму на Python.
Доступні: Fraction, Decimal, gcd, lcm, math. Усі обчислення виконує програма. Наприкінці виведи відповідь через print(): ціле як 1220, десяткове з крапкою як 17.7, неціле ділення цілих як нескоротний дріб a/b. Відповідай саме на те, що запитано, без одиниць виміру.

Задача: {problem}
```
The model answers with one ```python code block. Run it with `Fraction`, `Decimal`, `gcd`, `lcm` and `math` available, take the last printed line and normalize it to the competition format.

## Usage
```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

tok = AutoTokenizer.from_pretrained("google/gemma-3-4b-it", padding_side="left")
base = AutoModelForCausalLM.from_pretrained("google/gemma-3-4b-it", dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="eager")
model = PeftModel.from_pretrained(base, "olenkatu/gemma3-4b-ukr-math-tool-lora").eval()
```
On a T4 use bfloat16 (Gemma 3 overflows in float16).

## Limitations
- Trained only on the competition's problem types (grade-5 arithmetic, fractions, decimals, divisibility, geometry, percentages, units). Not a general math model.
- The weakest skill on validation was mass units (about 0.64), where the per-skill validation sample is small and noisy.
- The model writes code; run it only in an isolated sandbox.
- The base model is subject to the Gemma terms of use.
