#!/usr/bin/env bash
# One GPU job. With two or more GPUs the last one runs the judge and the others train.
#   sbatch hpc/job.sh validate                      check the rewards first
#   sbatch hpc/job.sh train ARM SEED [STEPS]        ARM: judge, rules or both
#   sbatch hpc/job.sh sample RUN METHOD [ADAPTER]   paint every subject and score it
# Without Slurm:  bash hpc/job.sh train rules 0 10
#SBATCH --job-name=mithila
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=hpc-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export HF_HOME="${HF_HOME:-$PWD/.hf}" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
MODEL="${MODEL:-Qwen/Qwen3.5-35B-A3B}"
JUDGE="${JUDGE:-Qwen/Qwen3-VL-8B-Instruct}"
PORT="${PORT:-$((8100 + ${SLURM_JOB_ID:-0} % 800))}"
URL="http://127.0.0.1:$PORT/v1"
MODE="${1:?validate, train or sample}"; shift
PY=.venv-train/bin/python

IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)}"
if [ "$MODE" = train ] && [ "${1:-}" = rules ]; then
  JUDGE_GPU=none                                              # no judge: every GPU trains
elif [ "${#GPUS[@]}" -gt 1 ]; then
  JUDGE_GPU="${GPUS[-1]}"; unset 'GPUS[-1]'; JUDGE_MEMORY="${JUDGE_MEMORY:-0.85}"
else
  JUDGE_GPU="${GPUS[0]}"; JUDGE_MEMORY="${JUDGE_MEMORY:-0.17}"   # shares one GPU: about 24 GB of an H200
fi
export CUDA_VISIBLE_DEVICES="$(IFS=,; echo "${GPUS[*]}")"

start_judge() {
  CUDA_VISIBLE_DEVICES="$JUDGE_GPU" .venv-judge/bin/vllm serve "$JUDGE" --port "$PORT" --host 127.0.0.1 \
    --gpu-memory-utilization "$JUDGE_MEMORY" --max-model-len 8192 --limit-mm-per-prompt '{"image": 2}' > "judge-$PORT.log" 2>&1 &
  JUDGE_PID=$!
  trap 'kill $JUDGE_PID 2>/dev/null || true' EXIT
  for _ in $(seq 180); do
    curl -sf "$URL/models" > /dev/null && return
    kill -0 "$JUDGE_PID" 2>/dev/null || { tail -n 30 "judge-$PORT.log"; exit 1; }
    sleep 5
  done
  echo "the judge did not start in 15 minutes"; exit 1
}

case "$MODE" in
  validate) start_judge; $PY scripts/validate_mithila.py --clip --device cuda --judge-url "$URL" --judge-model "$JUDGE" ;;
  train)
    ARM="${1:?arm}"; SEED="${2:?seed}"; STEPS="${3:-110}"
    [ "$ARM" = rules ] || start_judge
    RUN="${RUN:-mithila-$ARM-s$SEED-${STEPS}st}"
    RESUME=(); ls -d "outputs/$RUN"/checkpoint-* > /dev/null 2>&1 && RESUME=(--resume)
    $PY training/train_grpo.py --run "$RUN" --domain mithila --arm "$ARM" --seed "$SEED" --steps "$STEPS" \
      --model "$MODEL" --max-completion-length "${MAX_TOKENS:-8192}" --temperature 1.0 --top-k 20 \
      --judge-url "$URL" --judge-model "$JUDGE" "${RESUME[@]}" ${EXTRA:-} ;;
  sample)
    RUN="${1:?run}"; METHOD="${2:?base or grpo}"; ADAPTER="${3:-}"
    start_judge
    $PY scripts/generate.py --run "$RUN" --method "$METHOD" --domain mithila --arm both --model "$MODEL" \
      --per-subject "${PER_SUBJECT:-32}" --max-new-tokens "${MAX_TOKENS:-8192}" --temperature 1.0 --top-k 20 \
      --judge-url "$URL" --judge-model "$JUDGE" ${ADAPTER:+--adapter "$ADAPTER"} ${EXTRA:-} ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
