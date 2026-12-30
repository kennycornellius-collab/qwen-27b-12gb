# Do the Qwen 27B patches work on other models?

[Back to the README](README.md) · [Main report](REPORT.md)

29 to 30 December 2026, RTX 3060 12 GB, Ryzen 5 5600, 16 GB RAM. All planned tests are finished.

## 1. Short answers

- **The streaming patch is not tied to Qwen 27B.** On Gemma 4 12B Q8, turning it on gave +38% (21.1 to 29.2 t/s) with identical text. On the 27B it gave +35 to 38%.
- **It only matters when a model does not fit in VRAM.** For models that fit, it has nothing to do.
- **The drafting head patch works on the smaller Qwen3.5 models:** +11 to 18% on top of drafting when they fit. It does not support Llama or Gemma.
- **Drafting gives a large part of the speedup.** It is built into llama.cpp and is not one of our patches.
- **BF16 is not better than Q4 in practice.** Coding scores were about equal on the 4B (138 vs. 139) and the 9B (142 vs. 143), while BF16 was far slower and about three times the size.
- **Gemma 4 12B did as well as the 27B Turbo Mix on HumanEval** (159 vs. 158 of 164). On harder questions, Gemma Q8 was better at contest programming (73 vs. 63 of 100) and level on multiple choice (103 vs. 104 of 140). See section 6.

## 2. Speed

Tokens per second, mean over 5 prompt types x 2 seeds x up to 120 tokens at temperature 0.9.

### Models that fit in VRAM

| Model | File | Standard llama.cpp | + drafting | + head patch | Total |
|---|---|---|---|---|---|
| Qwen3.5 4B Q4 | 3.0 GB | 88.7 | 122.8 | **144.3** | 1.6x |
| Qwen3.5 4B BF16 | 8.7 GB | 38.0 | 56.8 | **66.5** | 1.8x |
| Qwen3.5 9B Q4 | 6.1 GB | 56.2 | 80.9 | **93.4** | 1.7x |
| Qwen3.5 9B Q8 | 9.8 GB | 37.9 | 60.7 | **67.6** | 1.8x |
| Llama 3.1 8B Q4 | 4.9 GB | 66.1 | **119.5** | not supported | 1.8x |
| Gemma 4 12B Q4 | 7.4 GB | 39.9 | **65.9** | not supported | 1.7x |

Drafted tokens per pass: 3 for Qwen, 7 for Llama (DFlash drafter), 4 for Gemma (its own MTP drafter).

### Models that do not fit

| Setup | Gemma 4 12B Q8 (12.7 GB) | Qwen3.5 9B BF16 (18.4 GB) |
|---|---|---|
| Standard llama.cpp, automatic split | 11.1 | 6.3 |
| Drafting + plain streaming | 21.1 | 9.6 |
| **+ overlapped streaming patch** | **29.2 (+38%)** | **11.4 (+19%)** |
| + head patch | not supported | 11.9 |
| Tuned: less streamed, 4 drafted tokens | **38.3** | not tuned |
| Total | **3.5x** | **1.9x** |

Streamed per pass: 1,972 MiB for Gemma (1,434 when tuned) and 4,992 MiB for the 9B. The patch helps the 9B less, probably because 5 GB per pass takes far longer to copy than the GPU needs to compute, so the GPU still waits.

For comparison, the 27B Turbo Mix ran at 47.2 t/s on the same five prompts.

## 3. Quality

### HumanEval (164 Python problems, temperature 0)

| Model | Solved | Score |
|---|---|---|
| Gemma 4 12B Q8, streaming patch + drafting | 159 | 97.0% |
| Qwen3.8 27B Turbo Mix (earlier test) | 158 | 96.3% |
| Gemma 4 12B Q4, with drafting | 156 | 95.1% |
| Qwen3.5 9B Q8 | 146 | 89.0% |
| Qwen3.5 9B Q4 | 143 | 87.2% |
| Qwen3.5 9B BF16, patched + drafting | 142 | 86.6% |
| Qwen3.5 4B Q4 | 139 | 84.8% |
| Qwen3.5 4B BF16 | 138 | 84.1% |
| Qwen3.5 4B Q4, patched + drafting | 137 | 83.5% |
| Llama 3.1 8B Q4 | 110 | 67.1% |

Differences of a few problems are noise: the precision levels of each model (4B, 9B, Gemma) cannot be told apart here. Llama's may be up to 2 too low, because two of its answers use NumPy, which the test sandbox blocks.

### Closeness to BF16

| Model | KL divergence | Same top word |
|---|---|---|
| Qwen3.5 4B Q4 | 0.0230 | 94.6% |
| Qwen3.5 9B Q4 | 0.0261 | 95.3% |
| Qwen3.5 9B Q8 | 0.0069 | 98.6% |

These "Q4" files are mixed formats averaging about 5.5 bits per weight. The 27B Turbo Mix averages about 3.8.

## 4. Do the patches change the output?

- **No difference found.** At temperature 0 with equal settings, each patch on vs. off gave identical text on all 3 prompts: head patch on the 4B Q4, 4B BF16, 9B Q4, 9B Q8 and 9B BF16; streaming patch on Gemma Q8 and the 9B BF16.
- Changing the number of drafted tokens, or turning drafting on, sometimes changes the text. That happens without the patches too. The likely cause is rounding differences flipping near-tied words.

## 5. What this means

- Within Qwen, a bigger model at low precision beat smaller ones at high precision: the 27B at about 3.8 bits solved 20 more problems than the 4B at 16 bits and 16 more than the 9B at 16 bits. These are different generations (3.8 and 3.5), so size is not the only difference.
- Which model it is matters more than precision: Gemma 12B Q4 solved 10 more HumanEval problems than the 9B Q8.
- Q4 is already close to BF16, so better quantization has the most to gain at 2 to 3 bits.

## 6. Harder test: Gemma 12B Q8 vs. 27B Turbo Mix

100 contest programming problems from January to April 2025 (LiveCodeBench) and 140 multiple-choice questions, 10 from each of 14 subjects (MMLU-Pro). Both models got the same questions at temperature 0 with thinking off. The questions themselves are not in this repo, because they belong to their authors and publishing the answers could leak them into training data. The question IDs are in `results/harder_scores.json`, and `scripts/harder_make.py` rebuilds the same set from the original datasets.

| Questions | Gemma 12B Q8 | 27B Turbo Mix | Only Gemma right | Only the 27B right |
|---|---|---|---|---|
| **Programming, total** | **73 / 100** | **63 / 100** | 13 | 3 |
| - easy | 30 / 30 | 29 / 30 | | |
| - medium | 39 / 52 | 31 / 52 | | |
| - hard | 4 / 18 | 3 / 18 | | |
| **Multiple choice** | **103 / 140** | **104 / 140** | 12 | 13 |

- **Programming: Gemma was better.** A gap this lopsided would come up by chance about 2 times in 100 if the models were equal (exact sign test).
- **Multiple choice: a tie.**
- **All 240 together: 176 vs. 167.** That gap is within chance (about 1 in 5).

**Cut-off answers.** Answers were limited to 4,096 tokens for programming and 2,048 for multiple choice. On programming, the limit hit both about equally (19 Gemma, 20 Qwen). On multiple choice it hit the 27B far more (26 vs. 5), so those questions were rerun for both models with 4,096 tokens, and the table uses the rerun. Before it, multiple choice was 102 vs. 99. Even then, 2 Gemma and 10 Qwen answers were cut off.

**What this does not show**
- Thinking was off. With thinking on, the order could change.
- Only the Turbo Mix (about 3.8 bits) was tested, not the 27B at higher precision. So this cannot say whether the 27B lost points to compression or was behind to begin with. Running the 27B Q6_K on the same questions would help answer that.
- The 27B is an "abliterated" version (refusals removed), which may also have cost it some ability. Gemma was the standard version.
- The problems are from early 2025, so either model may have seen some in training.
- The test covers short single questions, not long chats, large code bases or tool use.

**Speed for one user:** the 27B Turbo Mix ran at 47.2 t/s and Gemma Q8 at 38.3 t/s on the five speed prompts.

## 7. Method and limits

- "Standard" is the official llama.cpp build 13758 with automatic settings, except an 8,192-token context. It keeps conversation memory in 16 bits; the other setups use 8 bits.
- Only settings were retuned per model: amount streamed and drafted tokens. No custom mix was built for any of these models.
- All speeds in the tables were measured with the browser and animated wallpaper closed. An earlier run with them open was up to 5% slower on most setups; the drafted Llama was 3% faster.
- Standard speeds for the two models that do not fit used 40 tokens per answer instead of 120.
- HumanEval ran 8 problems at once, except both Gemma runs (4 at once), the patched 4B run and the earlier 27B test (1 at a time).
- The 9B BF16 HumanEval run was interrupted twice (low RAM, then a 300-second limit in the test script) and resumed; finished answers were kept.
- Single runs vary by several percent, so small differences are not reliable.
- Raw data: `results/xmodel.jsonl`, `results/klx.jsonl`, `results/humaneval_x_*`, `results/humaneval_scores_x.json`, `results/harder_*`. Scripts: `scripts/harder.py`, `scripts/harder_make.py`, `scripts/xmodel.py`, `scripts/klx.py`, `scripts/humaneval_x.py`.
- The harder test ran 4 questions at once on Gemma and 1 at a time on the 27B. A bug in the grader (it hid Python's built-in `pow`) had wrongly failed two of the 27B's programs; it was fixed and everything was scored twice with identical results.
