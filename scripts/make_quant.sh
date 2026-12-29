# make_quant.sh TYPE : the whole Q6_K requantized to one TYPE with the importance matrix (source material for optmix.py)
cd "$(dirname "${BASH_SOURCE[0]}")/.."; mkdir -p logs
bin/cu13/llama-quantize.exe --allow-requantize --pure --imatrix results/imatrix.gguf --token-embedding-type $1 --output-tensor-type $1 models/Huihui-Qwen3.8-27B-abliterated-Q6_K.gguf models/src-$1.gguf $1 12 > logs/quant_$1.log 2>&1; echo "$1 rc $?"; tail -2 logs/quant_$1.log | cut -c1-160
