# Qwen3.8 27B on a 12 GB graphics card

Run a 27B model that does **not** fit in 12 GB of VRAM at 34-53 tokens per second, on one RTX 3060. Standard llama.cpp runs the Q4 at 4.7.

It combines a patch for llama.cpp, two custom quant mixes, and launchers with tuned settings.

> Made with the help of [Claude Code](https://claude.com/claude-code), which wrote the code, ran the benchmarks and wrote the report.

## Results

Tokens per second on an RTX 3060 12 GB, 8k context:

| Task | Q3 in Ollama | Q4, standard llama.cpp | Q3 | Q4 | Fast Mix | **Turbo Mix** |
|---|---|---|---|---|---|---|
| Writing code | 21.9 | 4.7 | 39.8 | 36.5 | 50.7 | **53.2** |
| Writing a story | 21.9 | 4.7 | 29.0 | 20.5 | 30.6 | **37.4** |
| Explaining something | about 22 | about 4.7 | 31.9 | 24.4 | 37.3 | **45.2** |
| After a 5,471-token prompt | about 22 | about 4.7 | 30.6 | 21.0 | 29.9 | **33.9** |

The last four columns use this repo, with almost nothing else using the card (about 310 MiB). Other apps slow it down: with about 1 GB in use, the Turbo Mix gave 40 / 28 / 34 on the first three tasks.

Quality of the same files:

| | Q3 | Q4 | Fast Mix | Turbo Mix |
|---|---|---|---|---|
| File size | 10.4 GB | 14.3 GB | 13.1 GB | 13.1 GB |
| Error vs. the Q6 (KL divergence, lower is better) | 0.101 | **0.021** | 0.037 | 0.042 |
| HumanEval, solved of 164 | 154 | **159** | 157 | 158 |

The HumanEval scores are too close to rank the models: one run each, and even the gap between Q3 and Q4 could be chance (p = 0.13). The mixes sit between a Q3 and a Q4 in size; they are not true Q4s.

All 27B measurements, including what did not work, are in [REPORT.md](REPORT.md).

## Does it work on other models?

Partly. The patches were tested unchanged on Qwen3.5 4B and 9B, Llama 3.1 8B and Gemma 4 12B. Only the settings were retuned.

| Part | Other models |
|---|---|
| Overlapped streaming | **Yes, when the model does not fit in VRAM:** +38% on Gemma 4 12B Q8, +19% on Qwen3.5 9B BF16 |
| Cheaper drafting head | **Only the Qwen3.5 family:** +11-18% on the models that fit. No Llama or Gemma support |
| Mixing quants by decode time | Not tested on another model |

Tokens per second for the two models that do not fit:

| Setup | Gemma 4 12B Q8 (12.7 GB) | Qwen3.5 9B BF16 (18.4 GB) |
|---|---|---|
| Standard llama.cpp | 11.1 | 6.3 |
| Drafting + plain streaming (no patch) | 21.1 | 9.6 |
| **+ overlapped streaming patch** | **29.2** | **11.4** |
| Best setup | **38.3** | **11.9** |

**Is the 27B Turbo Mix better than Gemma 4 12B Q8?** Not on these tests, though it is faster (47.2 vs. 38.3 t/s). Gemma solved more contest programming problems (73 vs. 63 of 100), and they tied on multiple choice (103 vs. 104 of 140) and HumanEval (159 vs. 158 of 164). Thinking was off, and the 27B here is both heavily compressed and abliterated, so this says little about the original Qwen3.8 27B.

Details: [REPORT_OTHER_MODELS.md](REPORT_OTHER_MODELS.md). To try your own model, add it to the list in `scripts/xmodel.py`.

## How it works

1. **Overlapped streaming.** Weights that do not fit stay in RAM and are sent to the GPU on every pass. Standard llama.cpp stops the GPU during each copy; the patch sends the next piece while the GPU is still computing. This alone gave about +35%. The first 1.2 GB per pass is effectively free, and each GB beyond that costs about 33 ms.
2. **Drafting.** The model's built-in MTP head guesses 4-5 tokens and the full model checks them in one pass, for about 3 tokens per pass. The patch also makes each guess cheaper by scoring only the 98,304 most common tokens.
3. **Mixing quants by decode time.** Small formats are not always fast: IQ3_XXS takes 284 us for a matrix that Q3_K does in 145 us, because llama.cpp has no fast routine for it when checking a few tokens at once. The Turbo Mix picks a format for every tensor by error, size **and** measured decode time.

| Where | What |
|---|---|
| `patches/all-changes.patch` | Every change to llama.cpp |
| `ggml/src/ggml-backend.cpp` in the patch | Overlapped streaming (`GGML_SCHED_STREAM_SLOTS`) |
| `src/models/qwen35.cpp` in the patch | Cheaper drafting head (`LLAMA_MTP_HEAD_K`) |
| `common/speculative.cpp` and others in the patch | Backup-branch drafting (`LLAMA_SPEC_FORK`): works, but did not pay off, so it is off |
| `scripts/mixq.py`, `scripts/optmix.py` | Build the Fast Mix and the Turbo Mix |
| `tools/fmt_time.cpp`, `results/fmt_time.csv` | GPU time of each quant format |
| `results/` | Raw benchmark data and all test answers |

## Setup

You need Windows, a 12 GB NVIDIA card, 16 GB of RAM, Python 3.10 or newer, and [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) with "Desktop development with C++".

### 1. Build the engine

Run `setup.bat`. It downloads llama.cpp b13758 (about 700 MB), applies the patch and builds it. You do not need the CUDA toolkit.

### 2. Get a model

The models are not in this repo. These are "abliterated" versions: **their refusals have been removed**. Check the [model page](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF) for its licence.

Run the commands from the repo folder in Command Prompt, after `set REPO=huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF`.

**Q3** (10.4 GB, simplest, one download):

```bat
venv\Scripts\hf download %REPO% Huihui-Qwen3.8-27B-abliterated-GSQ-RCO-IQ3_XXS-mtp.gguf --local-dir models
```

**Q4** (14.4 GB download, then its drafting head is shrunk):

```bat
venv\Scripts\hf download %REPO% Huihui-Qwen3.8-27B-abliterated-UD-IQ4_XS.gguf --local-dir models
venv\Scripts\python scripts\requant_mtp.py models\Huihui-Qwen3.8-27B-abliterated-UD-IQ4_XS.gguf models\Huihui-Q4-mtpq4.gguf q4_k
```

**Fast Mix** (do the Q4 first, then 12.1 GB more):

```bat
venv\Scripts\hf download %REPO% Huihui-Qwen3.8-27B-abliterated-GSQ-RCO-IQ3_S-mtp.gguf --local-dir models
venv\Scripts\python scripts\requant_mtp.py models\Huihui-Qwen3.8-27B-abliterated-GSQ-RCO-IQ3_S-mtp.gguf models\Huihui-GSQ-IQ3S-mtpq4.gguf q4_k
venv\Scripts\python scripts\mixq.py raw 1100 models\Qwen3.8-27B-Fast-Mix.gguf
```

**Turbo Mix** (do the Q4 first, then 22.4 GB more; needs about 62 GB free in total). Run this part in Git Bash:

```bash
venv/Scripts/hf download huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF Huihui-Qwen3.8-27B-abliterated-Q6_K.gguf --local-dir models
for t in Q3_K IQ4_XS; do bash scripts/make_quant.sh $t; done
venv/Scripts/python scripts/optmix.py 11735 2e-4 raw models/Qwen3.8-27B-Turbo-Mix.gguf
```

Afterwards you can delete `models/src-*.gguf` and the downloads you no longer need.

### 3. Start it

Double-click `Start Turbo.bat`, `Start Fast.bat`, `Start Q4.bat` or `Start Q3.bat`, then connect an app to `http://127.0.0.1:8080/v1` (OpenAI-style).

| Option | Meaning |
|---|---|
| `--think` | Turn thinking on |
| `--ctx N` | Context length (default 8192) |
| `--port N` | Port (default 8080) |
| `--margin MiB` | Leave more VRAM free |

**Suddenly very slow?** The VRAM is over-full: Windows moves it to RAM without an error. Close other apps or add `--margin 300`.

## Limits

- Tested on one PC (RTX 3060 12 GB, PCIe 4.0 x16, Ryzen 5 5600, 16 GB RAM).
- The launchers are only for the 27B, and their streaming amounts are tuned for 12 GB cards. The launcher adapts to other apps using VRAM, not to other card sizes.
- The patch only fits llama.cpp b13758.
- Speed depends on the text: code drafts well, creative writing gains least.

## Notes for the curious

- To rerun HumanEval, put [HumanEval.jsonl.gz](https://github.com/openai/human-eval/tree/master/data) in `data\`, then run `scripts\humaneval_gen.py turbo` and `scripts\humaneval_run.py turbo`. The second one executes code written by the model. It blocks file, network and process access, but it is not a real sandbox.

## Credits

[llama.cpp](https://github.com/ggml-org/llama.cpp) by the ggml authors (MIT, licence in `patches/`), Qwen for the model, [huihui-ai](https://huggingface.co/huihui-ai) for the quants the mixes are built from, OpenAI for HumanEval, and the authors of LiveCodeBench and MMLU-Pro. The code here is under the [MIT licence](LICENSE).
