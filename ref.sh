#!/usr/bin/env bash
#SBATCH --job-name=vllm-dp-server
#SBATCH --account=ACD114087
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=logs/vllm-dp-%j.out
#SBATCH --error=logs/vllm-dp-%j.err

set -euo pipefail

mkdir -p logs

module purge
module load cuda/12.6

cd "$HOME/vllm"
source .venv/bin/activate

export HF_HOME="$HOME/.cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export TOKENIZERS_PARALLELISM=false

MODEL="${MODEL:-google/gemma-3-12b-it}"
PORT="${PORT:-8000}"

# DP = 幾張 GPU 就開幾個 replica
DP_SIZE="${DP_SIZE:-$(nvidia-smi -L | wc -l)}"
TP_SIZE="${TP_SIZE:-1}"

echo "==== Job info ===="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "MODEL=${MODEL}"
echo "PORT=${PORT}"
echo "DP_SIZE=${DP_SIZE}"
echo "TP_SIZE=${TP_SIZE}"

echo "==== GPU info ===="
nvidia-smi

echo "==== Start vLLM DP server ===="
vllm serve "$MODEL" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --data-parallel-size "$DP_SIZE" \
  --tensor-parallel-size "$TP_SIZE" \
  --api-server-count "${API_SERVER_COUNT:-2}" \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --max-num-seqs "${MAX_NUM_SEQS:-256}" \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-8192}"