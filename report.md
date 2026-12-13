---
title: Homework 4 -- Ukrainian School Math with Small LLMs
author: Olena Tumak
course: Artificial Intelligence · UCU
date: 2026-12-14
---

## EDA & Set up

The training set has 1,526 grade-5 math problems in Ukrainian, and the test set has 3,561. Each training row has a skill label, an answer, optional solution steps (728 rows), hints, and one or two typical wrong answers. I checked the data for problems before using it, but there were no missing values, no duplicate statements, and no statement appears in both train and test. The skill distribution is almost the same in train and test, and statement lengths are similar too (Figures 1 and 4 in the appendix).

Most answers are integers (89.5%). Decimals make up 8.9% and fractions only 1.6%, but they are concentrated in a few skills such as decimal arithmetic and division by 10, 100, 1000 (Figures 2 and 3). The format rules matter here, because `0.5` is wrong when the reference is `1/2`. I wrote one `normalize()` function that maps any model output to the canonical form (`1220`, `17.7`, `9/10`). It reproduces all 1,526 training answers exactly.

For all comparisons I used one fixed validation split: 80/20, stratified by skill, answer type and presence of steps, seed 42. This gives 1,220 training and 306 validation problems. Validation problems were never used for training, and test rows were used only to produce the final predictions. One caveat: I wrote the tool v2 rules after reading tool v1 errors on the validation split, so the prompting numbers are slightly optimistic.

## Introduction

The task is to make a 4B model solve these problems in Ukrainian. The organisers' baseline with a chain-of-thought (CoT) prompt gives 81.1% (Gemma-3-4B-it) and 84.3% (MamayLM-Gemma-3-4B-IT) on the test set. Both models make small arithmetic slips that a calculator would not make. This pushed me towards tool use: let the model write a short Python program, run it, and read the answer from the output. The model still solves the problem, but it does not do the arithmetic itself.

I worked in three steps: (1) compare prompting strategies for both models on the validation split, (2) fine-tune Gemma on verified tool-use solutions from a teacher model, (3) test the result on Kaggle.

## Method

**Prompting.** Three strategies, all with greedy decoding:

- _CoT_: step-by-step reasoning in Ukrainian, ending with `Відповідь: <число>`.
- _Tool v1_: the model writes one Python block. The prompt has only short rules (use `Fraction` and `Decimal`, print the answer in canonical form).
- _Tool v2_: the same, plus specific rules for the skills where v1 failed (e.g. `a // b` for the quotient, `(n + p // 2) // p * p` for rounding) and five worked examples.

The generated code runs in a separate process with a 5-second timeout, and the last printed line is normalized. If the code gives no result, I fall back to CoT (the "+CoT" rows).

**Fine-tuning.** `Qwen/Qwen3-4B` (non-thinking mode) acted as a teacher only. It wrote a Python solution for each of the 1,220 training problems. I ran every program and kept it only if the output matched the reference answer. The teacher was right on 95.4% of problems, so 1,164 examples remained. Gemma then learned from these with a much shorter prompt than the one used for prompting, so the rules and examples are now in the weights, not in the context.

| Setting              | Value                                                                                     |
| -------------------- | ----------------------------------------------------------------------------------------- |
| LoRA                 | r = 16, alpha = 32, dropout 0.05, all attention and MLP projections of the language model |
| Trainable parameters | 29.8M (0.69%)                                                                             |
| Training             | 2 epochs, effective batch 16, 144 steps, AdamW, lr $2\cdot10^{-4}$, warmup + linear decay |
| Precision            | bf16 with gradient checkpointing (T4, about 1.7 hours)                                    |

The loss is computed only on the completion tokens $c_t$ (the code block), given the prompt $x$:

$$
\mathcal{L}(\theta) = -\frac{1}{\sum_i T_i}\sum_{i}\sum_{t=1}^{T_i}\log p_\theta\big(c_{i,t}\mid x_i, c_{i,<t}\big)
$$

Gemma 3 overflows in float16, so I used bf16 on the T4. I checked that no outputs were empty or garbled.

## Results

Accuracy on the 306 validation problems (same split for every row):

| Method                      | Gemma-3-4B-it | MamayLM-4B  |
| --------------------------- | ------------- | ----------- |
| CoT                         | 0.8627        | **0.9150**  |
| Tool v1                     | 0.8366        | 0.7516      |
| Tool v2                     | 0.9248        | 0.8824      |
| Tool v2 + CoT fallback      | 0.9379        | 0.8856      |
| **LoRA SFT, tool use**      | **0.9837**    | not trained |
| **LoRA SFT + CoT fallback** | **0.9869**    | not trained |

The fine-tuned adapter scored **0.99344** on the Kaggle public leaderboard. The adapter is published at [olenkatu/gemma3-4b-ukr-math-tool-lora](https://huggingface.co/olenkatu/gemma3-4b-ukr-math-tool-lora) with a model card.

**What the errors look like.**

- _CoT fails on column arithmetic._ Gemma is at about 0.33 to 0.42 on multi-digit subtraction, multi-digit addition and decimal subtraction. Typical mistakes are wrong place values (`279 + 424 = 1173`) and misaligned decimals (`21,98 - 3,2 = 18,96`). Tool use fixes these almost completely.
- _Tool v1 fails on convention, not arithmetic._ For "partial quotient of 299 and 10" the model printed `Fraction(299, 10).numerator`, which is 299. For rounding it used floor division, so `37690` became `37600`. The code ran fine and the answer was still wrong. Adding the rules to the prompt (v2) fixed rounding and remainders, and the average went from 0.84 to 0.92.
- _Tool v2 is weaker on some skills where CoT was fine,_ for example multiplication/division equations, percentages, mass units, and reducing fractions (roughly 0.55 to 0.75 on a small number of problems per skill).
- _MamayLM follows the code format worse than Gemma._ It is clearly better with CoT (+5.2 points), but tool v1 left 17 of 306 problems without any answer (Gemma: 3), and its best tool result stays below its own CoT. So the extra Ukrainian training seems to help reasoning in text, but not following a code format.

**After fine-tuning,** almost every skill is at 1.00 on validation. The weakest is mass units (0.64), then average (0.92). The skill sample sizes are small, so these numbers are noisy, but mass units is also the skill where all prompting variants were weak. The fine-tuned model left one validation problem without an answer, and the CoT fallback of the base model recovers it (0.9869). On the test set only 3 of 3,561 rows needed the fallback.

**What did not work.** Tool v1 with generic rules was worse than CoT for both models. For MamayLM, plain CoT stayed the best prompting option. I did not fine-tune MamayLM. The notebook only needs a different `MODEL_ID`, but I have no measured result for it, so I do not claim one.

**Run instructions.** `01_prompting_gemma.ipynb` and `03_prompting_mamaylm.ipynb` reproduce the prompting results, and `02_finetune_gemma.ipynb` builds the teacher data, trains the adapter and writes `submission_ft.csv`. Selected final submissions: **[fill in: file names and Kaggle scores]**.

## Conclusion

> The biggest gain came from moving the arithmetic out of the model. Writing code instead of text lifted Gemma from 0.86 to 0.92 with a hand-tuned prompt, and fine-tuning on 1,164 teacher solutions that were checked against the reference answers lifted it to 0.98 on validation and 0.993 on the public leaderboard. For comparison, the organisers report 97.5% for Qwen3-4B on a 203-problem sample, which is not allowed for submissions; here the answers come from Gemma. The teacher filter is the part I would keep in any similar project: a solution that does not match the answer never reaches training. The main limits are the small validation set (306 problems, so one problem is 0.33 points), the weak mass-units skill, and the fact that I did not test the same recipe on MamayLM.

## Appendix: figures

![Skill distribution in train and test](images/skill_distribution.png)

_Figure 1. Share of problems per skill in train and test._

![Answer types](images/answer_types.png)

_Figure 2. Answer types in the training set._

![Skills with non-integer answers](images/non_integer_skills.png)

_Figure 3. Skills where the answer is not always an integer._

![Statement length](images/statement_length.png)

_Figure 4. Statement length in train and test._

![Gemma CoT by skill](images/gemma_cot_by_skill.png)

_Figure 5. Gemma-3-4B-it with CoT: accuracy per skill on validation._

![Gemma, all strategies](images/gemma_all_strategies_by_skill.png)

_Figure 6. Gemma-3-4B-it: CoT, tool v1 and tool v2 per skill._

![MamayLM, all strategies](images/mamaylm_all_strategies_by_skill.png)

_Figure 7. MamayLM-4B: CoT, tool v1, tool v2 and tool v2 + CoT per skill._

![LoRA training loss](images/training_loss.png)

_Figure 8. LoRA SFT training loss (values logged every 10 steps)._
