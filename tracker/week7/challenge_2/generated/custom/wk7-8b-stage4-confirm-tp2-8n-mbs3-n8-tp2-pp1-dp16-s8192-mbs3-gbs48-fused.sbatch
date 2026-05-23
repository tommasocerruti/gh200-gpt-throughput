#!/bin/bash
#SBATCH --account=lsaie-ss26
#SBATCH --time=00:14:57
#SBATCH --job-name=wk7-8b-stage4-confirm-tp2-8n-mbs3-n8-tp2-pp1-dp16-s8192-mbs3-gbs48-fused
#SBATCH --output=logs/%x-%j.log
#SBATCH --error=logs/%x-%j.log
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=288
#SBATCH --mem=460000
#SBATCH --no-requeue

set -euo pipefail

echo "START TIME: $(date)"
echo "RUN_ID: wk7-8b-stage4-confirm-tp2-8n-mbs3-n8-tp2-pp1-dp16-s8192-mbs3-gbs48-fused"
echo "RUN_VARIANT: stage4-confirm-tp2-8n-mbs3"
echo "RUN_NNODES: 8"
echo "RUN_WORLD_SIZE: 32"
echo "RUN_TP: 2"
echo "RUN_PP: 1"
echo "RUN_DP: 16"
echo "RUN_MBS: 3"
echo "RUN_GBS: 48"
echo "RUN_SEQ: 8192"
echo "RUN_BACKEND: fused"
echo "RUN_PIPELINE_MICROBATCHES: 1"

WORKDIR=/users/course_00206/lsaie-ss26-gipfelsturm-tommaso/gipfelsturm
MEGATRON_LM_DIR=$WORKDIR/Megatron-LM
DATA_PREFIX=/capstor/store/cscs/swissai/infra01/datasets/nvidia/Nemotron-ClimbMix/climbmix_small_megatron/climbmix_small
DATASET_CACHE_DIR=/iopsstor/scratch/cscs/$USER/gipfelsturm/cache
RUN_SCRATCH_DIR=/iopsstor/scratch/cscs/$USER/gipfelsturm/week7/wk7-8b-stage4-confirm-tp2-8n-mbs3-n8-tp2-pp1-dp16-s8192-mbs3-gbs48-fused
TENSORBOARD_DIR=$RUN_SCRATCH_DIR/tensorboard
WANDB_SAVE_DIR=$RUN_SCRATCH_DIR/wandb
WANDB_PROJECT=${WANDB_PROJECT:-gipfelsturm-week7}
WANDB_ENTITY=${WANDB_ENTITY:-}
WANDB_EXP_NAME=${WANDB_EXP_NAME:-wk7-8b-stage4-confirm-tp2-8n-mbs3-n8-tp2-pp1-dp16-s8192-mbs3-gbs48-fused-${SLURM_JOB_ID:-nojob}}

NNODES=8
WORLD_SIZE=32
TP=2
PP=1
DP=16
MBS=3
GBS=48
SEQ=8192
BACKEND=fused
TRAIN_ITERS=150
PIPELINE_MICROBATCHES=1

mkdir -p logs "$RUN_SCRATCH_DIR" "$TENSORBOARD_DIR" "$DATASET_CACHE_DIR"

cd "$MEGATRON_LM_DIR"
flock "$MEGATRON_LM_DIR/.git-lock" bash -c "cd \"$MEGATRON_LM_DIR\" && if git apply --check \"$WORKDIR\"/patches/*.patch; then git apply \"$WORKDIR\"/patches/*.patch; elif git apply --reverse --check \"$WORKDIR\"/patches/*.patch; then echo 'Megatron patches already applied'; else echo 'Megatron patches could not be applied cleanly'; git status --short; exit 1; fi"
export PYTHONPATH=$MEGATRON_LM_DIR${PYTHONPATH:+:$PYTHONPATH}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_DEVICE_MAX_CONNECTIONS=1
export TORCH_NCCL_AVOID_RECORD_STREAMS=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TRITON_CACHE_DIR=/iopsstor/scratch/cscs/$USER/gipfelsturm/.triton_cache
export TORCHINDUCTOR_CACHE_DIR=/iopsstor/scratch/cscs/$USER/gipfelsturm/.inductor_cache
export OMP_NUM_THREADS=$((SLURM_CPUS_PER_TASK/4))
MASTER_ADDR=$(scontrol show hostnames "$SLURM_NODELIST" | head -n 1)
MASTER_PORT=${MASTER_PORT:-25678}

TRANSFORMER_ENGINE_ARGS=(
    --transformer-impl transformer_engine
    --main-grads-dtype bf16
    --use-precision-aware-optimizer
)

MODEL_ARGS=(
    --num-layers 32
    --hidden-size 4096
    --ffn-hidden-size 14336
    --num-attention-heads 32
    --group-query-attention
    --num-query-groups 8
    --max-position-embeddings $SEQ
    --position-embedding-type rope
    --normalization RMSNorm
    --swiglu
    --untie-embeddings-and-output-weights
    --seq-length $SEQ
)

TRAINING_ARGS=(
    --micro-batch-size $MBS
    --global-batch-size $GBS
    --train-iters $TRAIN_ITERS
    --log-interval 1
    --eval-interval $TRAIN_ITERS
    --eval-iters 0
    --cross-entropy-loss-fusion
    --disable-bias-linear
    --optimizer adam
    --dataloader-type single
    --no-check-for-nan-in-loss-and-grad
    --manual-gc
    --manual-gc-interval $TRAIN_ITERS
)

REGULARIZATION_ARGS=(
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --weight-decay 0.1
    --clip-grad 1.0
    --adam-beta1 0.9
    --adam-beta2 0.95
)

LEARNING_RATE_ARGS=(
    --lr 3e-4
    --lr-decay-style constant
    --lr-warmup-iters 10
)

INITIALIZATION_ARGS=(
    --seed 42
    --init-method-std 0.02
)

MIXED_PRECISION_ARGS=(
    --bf16
)

DISTRIBUTED_ARGS=(
    --tensor-model-parallel-size $TP
    --pipeline-model-parallel-size $PP
    --use-distributed-optimizer
    --overlap-grad-reduce
    --overlap-param-gather
)

if (( TP > 1 )); then
    DISTRIBUTED_ARGS+=(
        --sequence-parallel
    )
fi

ATTENTION_ARGS=(
    --attention-backend $BACKEND
)

LOGGING_ARGS=(
    --log-throughput
    --log-progress
    --log-timers-to-tensorboard
    --log-memory-to-tensorboard
    --log-world-size-to-tensorboard
    --tensorboard-dir "$TENSORBOARD_DIR"
)

WANDB_ARGS=()
if [[ -n "${WANDB_API_KEY:-}" ]]; then
    mkdir -p "$WANDB_SAVE_DIR"
    if [[ "${WANDB_MODE:-}" == "disabled" ]]; then
        unset WANDB_MODE
    fi
    export WANDB_MODE=${WANDB_MODE:-online}
    echo "[$(date)] WANDB enabled: project=$WANDB_PROJECT exp=$WANDB_EXP_NAME"
    WANDB_ARGS+=(
        --wandb-save-dir "$WANDB_SAVE_DIR"
        --wandb-project "$WANDB_PROJECT"
        --wandb-exp-name "$WANDB_EXP_NAME"
    )
    if [[ -n "$WANDB_ENTITY" ]]; then
        WANDB_ARGS+=(--wandb-entity "$WANDB_ENTITY")
    fi
else
    export WANDB_MODE=disabled
    echo "[$(date)] WANDB disabled: WANDB_API_KEY is not set."
fi

TOKENIZER_ARGS=(
    --tokenizer-type GPT2BPETokenizer
    --vocab-file "$WORKDIR/data/gpt2-vocab.json"
    --merge-file "$WORKDIR/data/gpt2-merges.txt"
)

DATA_ARGS=(
    --data-path "$DATA_PREFIX"
    --data-cache-path "$DATASET_CACHE_DIR"
    --split 99,1,0
    --num-workers 4
)

TORCHRUN_ARGS=(
    --nproc-per-node 4
    --nnodes $NNODES
    --rdzv_endpoint $MASTER_ADDR:$MASTER_PORT
    --rdzv_backend c10d
    --max_restarts 0
    --tee 3
)

TRAINING_CMD="torchrun ${TORCHRUN_ARGS[@]} $MEGATRON_LM_DIR/pretrain_gpt.py \
    ${TRANSFORMER_ENGINE_ARGS[@]} \
    ${MODEL_ARGS[@]} \
    ${TRAINING_ARGS[@]} \
    ${REGULARIZATION_ARGS[@]} \
    ${LEARNING_RATE_ARGS[@]} \
    ${INITIALIZATION_ARGS[@]} \
    ${MIXED_PRECISION_ARGS[@]} \
    ${DISTRIBUTED_ARGS[@]} \
    ${ATTENTION_ARGS[@]} \
    ${LOGGING_ARGS[@]} \
    ${WANDB_ARGS[@]} \
    ${TOKENIZER_ARGS[@]} \
    ${DATA_ARGS[@]}"

echo "CMD: $TRAINING_CMD"
srun -lu --mpi=pmix --network=disable_rdzv_get --environment=alps3 --cpus-per-task $SLURM_CPUS_PER_TASK --wait 60 bash -c "numactl --membind=0-3 $TRAINING_CMD"

echo "END TIME: $(date)"
