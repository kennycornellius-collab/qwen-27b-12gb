# Making Qwen3.8 27B faster on a 12 GB RTX 3060

29 December 2026. Covers all three rounds of work. Round 3 added format timing, the Turbo Mix and a coding test (HumanEval).

**Contents:** 1 Results · 2 How to use it · 3 How it works · 4 Speed measurements · 5 Quality measurements · 6 How the Fast Mix was built · 7 What did not work · 8 Limits · 9 Corrections · 10 Method

## 1. Results

There are now two custom blends of quants of the same model:

- **Turbo Mix:** the fastest, 1.5 to 2.4 times as fast as the original Q3 in Ollama.
- **Fast Mix:** 1.4 to 2.3 times as fast as that Q3, and slightly closer to the Q6 version of the model.

Both make far less error than the Q3, and both scored within two problems of the full Q4 on the coding test.

### Speed through the launchers, in tokens per second (t/s)

| Task | Q3 in Ollama | Q3 now | Full Q4, standard llama.cpp | Full Q4 now | Fast Mix | **Turbo Mix** |
|---|---|---|---|---|---|---|
| Writing code | 21.9 | 39.8 | 4.7 | 36.5 | 50.7 | **53.2** |
| Writing a story | 21.9 | 29.0 | 4.7 | 20.5 | 30.6 | **37.4** |
| Explaining something | about 22 | 31.9 | about 4.7 | 24.4 | 37.3 | **45.2** |
| Answering after a 5,471-token prompt | about 22 | 30.6 | about 4.7 | 21.0 | 29.9 | **33.9** |
| All 164 HumanEval coding problems | not measured | 53.5 | not measured | 48.3 | 69.5 | **79.7** |

### Speed-up over the starting point

| Task | Q3 now vs. Q3 in Ollama | Full Q4 now vs. standard llama.cpp | Fast Mix vs. Q3 in Ollama | Turbo Mix vs. Q3 in Ollama |
|---|---|---|---|---|
| Writing code | 1.8x | 7.8x | 2.3x | **2.4x** |
| Writing a story | 1.3x | 4.4x | 1.4x | **1.7x** |
| Explaining something | about 1.5x | about 5.2x | about 1.7x | **about 2.1x** |
| After a long prompt | about 1.4x | about 4.5x | about 1.4x | **about 1.5x** |

### The four launchers side by side

| | Q3 | Full Q4 | Fast Mix | **Turbo Mix** |
|---|---|---|---|---|
| HumanEval problems solved (of 164) | 154 (93.9%) | **159 (97.0%)** | 157 (95.7%) | 158 (96.3%) |
| Error vs. Q6 (KL divergence, lower is better) | 0.101 | **0.021** | 0.037 | 0.042 |
| Same top word as Q6 | 88.1% | **94.4%** | 92.9% | 92.4% |
| File size | 10.4 GB | 14.3 GB | 13.1 GB | 13.1 GB |
| Average bits per weight (approx.) | 3.1 | 4.2 | 3.8 | 3.8 |
| Weights sent from RAM on every pass | 0 | 2,284 MiB | 1,184 MiB | 1,206 MiB |
| Total VRAM in use while running | 10,774 MiB | 11,950 MiB | 11,954 MiB | 11,926 MiB |
| Prompt reading speed | 567 t/s | 575 t/s | 580 t/s | 586 t/s |

The two mixes are **not true Q4s**: they sit between the Q3 and the Q4 in size.

## 2. How to use it

| Launcher | Use it for |
|---|---|
| `Start Turbo.bat` | Most speed |
| `Start Fast.bat` | A little closer to the Q6, slightly slower |
| `Start Q4.bat` | Closest to the Q6, slowest |
| `Start Q3.bat` | Leaving about 1.2 GB more VRAM free for other apps |

- Connect apps to `http://127.0.0.1:8080` (OpenAI-style: `http://127.0.0.1:8080/v1`).
- Options: `--think` (thinking on), `--ctx N` (context length, default 8192), `--port N`, `--margin MiB` (leave extra VRAM free).
- The launcher checks how much VRAM is free and streams more of the model when there is less room.
- These speeds only apply through the launchers. Models in Ollama still run at their old speed.

## 3. How it works

### Drafting: several tokens per pass
Normally each pass through the model produces one token. Here a small built-in helper (the MTP head) guesses the next 4 or 5 tokens, and the big model checks them all in one pass. Across five prompt types this gives about 3 tokens per pass. Wrong guesses are thrown away.

### Streaming: running a model bigger than the VRAM
The part of the model that does not fit stays in RAM and is sent to the GPU on every pass. Standard llama.cpp stops the GPU during each copy. My patch sends the next piece while the GPU is still working on the current one.

### The free streaming limit
Because sending and computing overlap, a moderate amount of streaming costs no measurable time. This round found where that stops:

| Streamed per pass | Model | Time per pass | Speed |
|---|---|---|---|
| 1,180 MiB | **Fast Mix** | 75.2 ms | **40.9 t/s** |
| 1,530 MiB | Medium mix | 82.9 ms | 36.7 t/s |
| 1,830 MiB | Light mix | 91.7 ms | 33.4 t/s |
| 2,230 MiB | Full Q4 | 109.8 ms | 28.3 t/s |

*All with 5 drafted tokens.* The GSQ quant, which streams only 100-300 MiB, also takes 75-77 ms (with 4 drafted tokens). So about 75 ms was the GPU's own working time for these formats, and the first 1.2 GB is effectively free. Beyond that, each extra GB costs roughly 33 ms per pass.

### Cheaper drafting head
The helper used to score all 248,320 possible tokens for every guess. It now scores only the first 98,304, which covered 98.8-100% of the text I sampled. The big model still checks every guess against the full list, so this changes speed and not correctness. It cut a pass from about 122 to 116 ms.

### Some small formats are slow to decode
The Q3 is smaller than the Fast Mix and streams nothing, yet took longer per pass (80 vs. 75 ms). To find out why, I timed one 5,120 x 17,408 matrix in each format, checking 6 tokens at once as the mixes do:

| Format | Size | Time | Weights processed |
|---|---|---|---|
| IQ2_XXS | 21.9 MiB | 278 us | 83 GB/s |
| IQ2_XS | 24.6 MiB | 281 us | 92 GB/s |
| IQ2_S | 27.2 MiB | 293 us | 98 GB/s |
| Q2_K | 27.9 MiB | 279 us | 105 GB/s |
| IQ3_XXS | 32.5 MiB | 284 us | 120 GB/s |
| IQ3_S | 36.5 MiB | 204 us | 188 GB/s |
| **Q3_K** | 36.5 MiB | **145 us** | 264 GB/s |
| IQ4_XS | 45.2 MiB | 158 us | 300 GB/s |
| Q4_K | 47.8 MiB | 160 us | 312 GB/s |
| Q5_K | 58.4 MiB | 194 us | 315 GB/s |
| Q6_K | 69.7 MiB | 254 us | 288 GB/s |

IQ3_XXS and the 2-bit formats are the smallest but the slowest. llama.cpp has a fast GPU routine for checking a few tokens at once, and it does not cover those formats. The Q3 uses them for more than half of its weights.

Estimated decode time per pass, from these timings:

| Model | 5 tokens at once | 6 tokens at once |
|---|---|---|
| Q3 | 63.9 ms | 71.0 ms |
| GSQ IQ3_S | 59.4 ms | 62.1 ms |
| Fast Mix | 55.7 ms | 54.0 ms |
| Full Q4 | 54.0 ms | 52.4 ms |
| **Turbo Mix** | - | **44.1 ms** |

## 4. Speed measurements

### Final comparison: five prompt types, 2 runs each

| Setup | Code | Story | Explain | Chat | Edit code | **Overall** | Tokens per pass | ms per pass |
|---|---|---|---|---|---|---|---|---|
| Q3, round 1 setup (DFlash2 drafter) | 38.5 | 28.6 | 30.7 | 32.9 | **68.2** | 36.1 | 2.97 | 82.3 |
| Q3, new setup | 44.1 | 28.8 | 32.8 | 37.8 | 54.6 | 37.7 | 3.02 | 80.2 |
| GSQ IQ3_S | 45.7 | 30.1 | 33.1 | 36.9 | 60.0 | 38.8 | 2.92 | 75.3 |
| **Fast Mix** | 44.3 | 29.8 | 39.3 | 38.1 | 69.7 | **40.9** | 3.08 | 75.2 |
| Fast Mix, repeated in round 3 | 44.1 | 29.7 | 39.0 | 37.7 | 69.1 | 40.6 | 3.08 | 75.7 |
| **Turbo Mix** | 54.7 | 35.4 | 43.3 | 42.2 | 79.2 | **47.2** | 3.17 | 67.1 |
| Medium mix | 41.3 | 28.9 | 33.3 | 31.5 | 64.6 | 36.7 | 3.05 | 82.9 |
| Light mix | 40.2 | 23.0 | 31.2 | 30.5 | 59.9 | 33.4 | 3.06 | 91.7 |
| Full Q4, round 1 engine | 26.1 | 18.4 | 21.3 | 22.5 | 36.6 | 23.7 | 2.90 | 122.5 |
| Full Q4, new engine | 33.1 | 20.3 | 26.0 | 25.5 | 50.3 | 28.3 | 3.10 | 109.8 |

Turbo is 16% faster overall than the Fast Mix. Shorter passes account for about 13 points of that; the rest is more tokens per pass, which may be chance.

The new engine and settings made the full Q4 19% faster overall. The new Q3 setup is 4% faster overall, but slower at editing code.

### Launcher runs: three seeds each

| Launcher | Code | Story | Explanation |
|---|---|---|---|
| Turbo Mix | 44.6 / 60.6 / 54.5 | 37.0 / 37.0 / 38.3 | 47.4 / 41.8 / 46.3 |
| Fast Mix | 54.3 / 51.9 / 45.8 | 33.9 / 29.3 / 28.6 | 37.8 / 34.6 / 39.4 |
| Full Q4 | 36.7 / 36.9 / 35.9 | 21.4 / 19.6 / 20.5 | 23.4 / 25.6 / 24.2 |
| Q3 | 38.5 / 40.1 / 40.7 | 28.7 / 26.6 / 31.6 | 30.5 / 29.9 / 35.1 |

A repeat of the Fast Mix in round 3 gave 50.0 / 30.1 / 36.7 on average, within 2% of the first run.

All four also recalled a password hidden in the 5,471-token prompt, and answered a follow-up while re-reading only 19 tokens.

### How the full Q4 got here

Different tests on code / prose / summary prompts, so read this as a trend. Rows 1-6 are single runs at temperature 0; row 7 is a single run at 0.9.

| Step | Code | Prose | Summary |
|---|---|---|---|
| 1. Standard llama.cpp, automatic GPU/CPU split | 4.7 | 4.7 | 4.8 |
| 2. + DFlash2 drafting, overflow on the CPU | 7.9 | 4.3 | 8.7 |
| 3. Overflow streamed to the GPU instead | 19.2 | 10.8 | 21.4 |
| 4. + Overlapped streaming patch | 27.0 | 15.7 | 30.6 |
| 5. + Memory tuning, 2,900 MiB streamed | 31.5 | 18.4 | 35.4 |
| 6. Built-in drafter, smaller head, 2,178 MiB streamed | 33.2 | 21.6 | 36.6 |
| 7. Same at temperature 0.9, 2,230 MiB streamed | 30.6 | 20.8 | 30.7 |

In a direct on/off test, the overlapped streaming patch alone gave +38% / +35% / +37% with identical output.

### With 800 MiB less free VRAM

| Task | Fast Mix, normal | Fast Mix, 800 MiB less | Turbo Mix, normal | Turbo Mix, 800 MiB less |
|---|---|---|---|---|
| Code | 50.7 | 39.3 | 53.2 | 38.1 |
| Story | 30.6 | 23.8 | 37.4 | 26.8 |
| Explanation | 37.3 | 28.9 | 45.2 | 32.5 |
| After a long prompt | 29.9 | 23.8 | 33.9 | 25.3 |

## 5. Quality measurements

### Coding test: HumanEval

HumanEval has 164 short Python problems. Each model wrote one answer per problem (temperature 0, thinking off), and the answers were run against the official hidden tests.

| Model | Solved | Score | Speed | Time spent generating |
|---|---|---|---|---|
| Full Q4 | **159** | **97.0%** | 48.3 t/s | 13.7 min |
| Turbo Mix | 158 | 96.3% | **79.7 t/s** | **7.7 min** |
| Fast Mix | 157 | 95.7% | 69.5 t/s | 9.2 min |
| Q3 | 154 | 93.9% | 53.5 t/s | 13.1 min |

**These scores are too close to rank the models.** One answer per problem gives a margin of roughly 2 problems either way, and the Q4, Turbo and Fast Mix are 1 problem apart. Even the Q3's 5-problem gap to the Q4 could be chance (6 problems only the Q4 solved, 1 only the Q3 solved; p = 0.13).

Problems missed by at least one model (x = failed):

| Problem | Q3 | Fast Mix | Turbo Mix | Full Q4 |
|---|---|---|---|---|
| 32 | | x | | |
| 40 | | x | | |
| 83 | x | | x | |
| 101 | | x | x | x |
| 115 | x | | | |
| 127 | x | x | | x |
| 129 | x | | | |
| 132 | x | x | x | x |
| 134 | x | | x | x |
| 140 | x | | | |
| 145 | x | x | x | x |
| 147 | x | | | |
| 160 | x | x | x | |

- The Q3 was the only model to ramble past the 2,048-token limit, on problems 129, 132 and 147.
- I checked the scorer both ways: it passed all 164 official solutions and rejected 164 deliberately wrong ones.
- HumanEval is old and public, so the model may have seen the problems in training. It compares these versions fairly, but the scores overstate real coding skill.

### Closeness to the Q6

Each model read the same text, and its predictions were compared with those of the Q6 version.

| Model | File | KL divergence | Worst 1% of tokens (KL above) | Same top word | Perplexity | Perplexity vs. Q6 |
|---|---|---|---|---|---|---|
| Q6 (reference) | 22.4 GB | 0 | 0 | 100% | 4.474 | - |
| Full Q4 | 14.3 GB | 0.0209 ± 0.0006 | 0.229 | 94.4% | 4.532 | +1.3% |
| Light mix | 13.8 GB | 0.0271 ± 0.0008 | 0.263 | 93.7% | 4.561 | +1.9% |
| Medium mix | 13.5 GB | 0.0315 ± 0.0012 | 0.310 | 93.2% | 4.582 | +2.4% |
| **Fast Mix** | 13.1 GB | **0.0372 ± 0.0014** | 0.380 | **92.9%** | 4.598 | +2.8% |
| Turbo Mix | 13.1 GB | 0.0420 ± 0.0015 | 0.423 | 92.4% | 4.601 | +2.8% |
| GSQ IQ3_S | 12.1 GB | 0.0559 ± 0.0017 | 0.653 | 91.5% | 4.656 | +4.1% |
| Q3 | 10.4 GB | 0.1010 ± 0.0028 | 1.080 | 88.1% | 4.876 | +9.0% |

- **KL divergence** measures how far a model's predicted probabilities are from the Q6's. Lower is better.
- **Perplexity** measures how surprised the model is by real text. Lower is better.
- The Fast Mix has 63% less error than the Q3 and 33% less than the GSQ, but 78% more than the full Q4.
- The Turbo Mix has 13% more error than the Fast Mix, and 58% less than the Q3.

## 6. How the mixes were built

### Fast Mix

The full Q4 (UD-IQ4_XS) and the GSQ (GSQ-RCO IQ3_S) are quants of the same model with matching layouts (866 tensors each), so individual tensors can be swapped between them.

1. I measured the rounding error of 402 tensors in both files against the Q6.
2. I ranked each possible swap by error added per MiB saved.
3. I swapped the cheapest ones until the overflow fitted the free streaming limit: **233 tensors, saving 1,101 MiB**.

Average relative error of the main formats in the two files:

| Format | In the Q4 file | In the GSQ file |
|---|---|---|
| Q5_K | 0.0020 | - |
| Q4_K | 0.0058 | 0.0060 |
| IQ4_XS | 0.0071 | 0.0066 |
| IQ3_S | 0.0221 | 0.0207 |
| IQ3_XXS | 0.0391 | 0.0350 |

IQ4_XS is almost as accurate as Q4_K while being smaller, so those swaps cost little. In 66 of the 402 tensors, the GSQ version was no larger and also more accurate.

I also tried weighting each tensor by how carefully the GSQ recipe treated it. For the same size, that gave a worse KL divergence (0.041 vs. 0.037), so I dropped it.

### Turbo Mix

1. I made new Q3_K, IQ4_XS and Q4_K versions of every tensor from the Q6, using an importance matrix calibrated on text that is not in the quality test.
2. I scored 401 tensors in all five sources (these three, the Q4 and the GSQ) on three things: error, size and decode time.
3. An optimizer picked the best version of each tensor for a total size equal to the Fast Mix.

The result uses only two formats for the large tensors: 238 in IQ4_XS and 163 in Q3_K. Both decode quickly.

The original idea was to use small formats for streamed tensors and fast ones for tensors in VRAM. That split turned out not to matter: the GPU decodes every tensor on every pass wherever it is stored, so speed counts for all of them, and only the total size decides how much is streamed.

Two other versions of the same idea:

| Version | Speed | KL divergence | Decision |
|---|---|---|---|
| **Optimized on plain error (Turbo Mix)** | **47.2 t/s** | **0.042** | Kept |
| Optimized on importance-weighted error | 43.2 t/s | 0.043 | Dropped |
| Fast Mix's bit levels, only faster formats | 42.2 t/s | 0.039 | Dropped: 4% faster is within noise |

**Lower error per tensor did not mean a better model.** The Turbo Mix has less total tensor error than the Fast Mix, yet its predictions are slightly further from the Q6. The likely reason is that the original quants spend more bits on sensitive layers, which my score does not capture.

## 7. What did not work

| Idea | Measured result | Decision |
|---|---|---|
| Backup branch (also check the drafter's second guess) on the full Q4 | 28.3 to 29.0 t/s: 8% more tokens per pass, 5% more time | Within noise; off |
| Backup branch on the Fast Mix | 40.9 to 38.8 t/s | Slower; off |
| Backup branch on the GSQ | 38.2 to 34.5 t/s | Slower; off |
| CPU computes 183 / 412 / 624 MiB of the overflow | 122 ms per pass became 133 / 143 / 150 ms | Dropped |
| N-gram drafting (reusing earlier text) on the GSQ | 38.2 to 34.1 t/s; code editing 59.2 to 34.5 | Dropped |
| 5 drafted tokens instead of 4 | Fast Mix 40.1 to 40.9; full Q4 27.2 to 28.3; GSQ 38.2 to 37.3 | 5 for the Fast Mix and Q4, 4 for the Q3 |
| 6 drafted tokens | No consistent gain in single runs on the Q4 | Not used |
| Compressing weights, unpacking on the GPU | About 2.5% smaller on the 3 tensors sampled | Not built |

**Not tried:** retraining the drafting head, writing a fast GPU routine for the slow formats, and lowering the temperature for code.

## 8. Limits

- **Over-filled VRAM ruins the speed.** Windows moves VRAM to RAM without an error. One over-full test dropped to 7-9 t/s, and prompt reading fell from about 550 to 96 t/s. If you see that, close apps or raise `--margin`.
- **Speed depends on the text.** Code drafts well; creative writing gains least.
- **The quality tests are narrow.** They cover closeness to the Q6 on encyclopedia text, C code and technical docs, plus short Python problems. They do not test maths, general reasoning or long conversations.
- **Conversation memory is stored in 8 bits** to save VRAM, which can change wording slightly.
- **The patches are tied to one llama.cpp version** (b13758) and must be rebuilt to update it.

## 9. Corrections

- The first report said the Q3 was limited by the card's memory speed. That was wrong: it uses about 210 of the card's 360 GB/s.
- The previous version of this report gave the cost beyond the free limit as about 40 ms per GB. The measurements above give about 33 ms.
- It also described the quality test as about 16,000 tokens. The models read 16,384 tokens, but the tool scores only the second half of each block, about 8,200.

## 10. Method

- **PC:** RTX 3060 12 GB (PCIe 4.0 x16), Ryzen 5 5600, 16 GB DDR4-3600, Windows 11. The desktop itself used about 313 MiB of VRAM.
- **Section 1 speeds:** mean of 3 runs of 150 tokens at temperature 0.9 through the launchers. Long-prompt figures are single runs at temperature 0.
- **Starting speeds:** single runs per prompt at temperature 0. Without drafting, speed hardly changes with the text (21.6-22.0 and 4.7-4.8 t/s). "About" marks tasks where the starting speed was not measured.
- **Section 4 comparison:** 5 prompts x 2 seeds x up to 120 tokens at temperature 0.9.
- **HumanEval:** through the launchers, 1 answer per problem, up to 2,048 tokens. Each answer ran in its own process with a 20-second limit and with file, network and process access blocked.
- **Format timing:** median of 25 runs on 6 matrices per format, using the same GPU library as the launchers.
- **Noise:** individual runs vary by about 10%, so differences of a few percent are not reliable.
- **Quality:** `llama-perplexity` KL divergence, 16 blocks of 1,024 tokens, against the Q6_K.
- **Output check:** for the full Q4 at temperature 0, the round 1 engine, the new engine, and the new engine with the cheaper drafting head gave identical text on all 3 prompts.
- **Raw data:** `results/eval.jsonl`, `results/runs.jsonl`, `results/tensor_err.json`, `results/tensor_err2.json`, `results/fmt_time.csv`, `results/kl_divergence.txt` and `results/humaneval_*`.
