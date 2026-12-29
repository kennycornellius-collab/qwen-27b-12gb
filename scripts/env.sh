# shared settings for tuning runs
cd "$(dirname "${BASH_SOURCE[0]}")/.."; PY=venv/Scripts/python; Q4M=models/Huihui-Qwen3.8-27B-abliterated-UD-IQ4_XS.gguf; Q3M=models/Huihui-Qwen3.8-27B-abliterated-GSQ-RCO-IQ3_XXS-mtp.gguf; Q4S=models/Huihui-Q4-mtpq4.gguf
export GGML_OP_OFFLOAD_MIN_BATCH=1 GGML_SCHED_STREAM_SLOTS=2 PYTHONIOENCODING=utf-8
T="-c 8192 -fa on -ctk q8_0 -ctv q8_0 -ngl 99 -fit off -lm none -b 512 -ub 256"
ot(){ $PY scripts/offload_even.py $Q4M $1 2>/dev/null; }
b(){ n=$1; shift; $PY scripts/bench.py $n ${BUILD:-dev} "$@"; }
