#!/bin/bash
#SBATCH --account=lsaie-ss26
#SBATCH --time=00:45:00
#SBATCH --job-name=wk5-8b-s12288-mbs1-prof-flash
#SBATCH --output=logs/%x-%j.log
#SBATCH --error=logs/%x-%j.log
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=288
#SBATCH --mem=460000
#SBATCH --no-requeue

set -euo pipefail

echo "START TIME: $(date)"

WORKDIR=/users/course_00206/lsaie-ss26-gipfelsturm-tommaso/gipfelsturm
MEGATRON_LM_DIR=$WORKDIR/Megatron-LM
DATA_PREFIX=/capstor/store/cscs/swissai/infra01/datasets/nvidia/Nemotron-ClimbMix/climbmix_small_megatron/climbmix_small
DATASET_CACHE_DIR=/iopsstor/scratch/cscs/$USER/gipfelsturm/cache
RUN_SCRATCH_DIR=/iopsstor/scratch/cscs/$USER/gipfelsturm/week5/wk5-8b-s12288-mbs1-prof-flash
TENSORBOARD_DIR=$RUN_SCRATCH_DIR/tensorboard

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
export OMP_NUM_THREADS=$((SLURM_CPUS_PER_TASK/SLURM_GPUS_PER_NODE))
MASTER_ADDR=$(hostname)
MASTER_PORT=25678

TRANSFORMER_ENGINE_ARGS=(
    --transformer-impl transformer_engine
)

if true; then
    TRANSFORMER_ENGINE_ARGS+=(
        --main-grads-dtype bf16
        --use-precision-aware-optimizer
    )
fi

MODEL_ARGS=(
    --num-layers 32
    --hidden-size 4096
    --ffn-hidden-size 14336
    --num-attention-heads 32
    --group-query-attention
    --num-query-groups 8
    --max-position-embeddings 12288
    --position-embedding-type rope
    --normalization RMSNorm
    --swiglu
    --untie-embeddings-and-output-weights
    --seq-length 12288
)

TRAINING_ARGS=(
    --micro-batch-size 1
    --global-batch-size 1
    --train-iters 50
    --log-interval 1
    --eval-interval 50
    --eval-iters 0
    --cross-entropy-loss-fusion
    --disable-bias-linear
    --optimizer adam
    --dataloader-type single
    --no-check-for-nan-in-loss-and-grad
    --manual-gc
    --manual-gc-interval 50
)

RECOMPUTE_ARGS=()
if false; then
    RECOMPUTE_ARGS+=(
        --recompute-granularity selective
        --recompute-activations
        --recompute-modules core_attn
    )
fi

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
    --tensor-model-parallel-size 4
    --pipeline-model-parallel-size 1
    --sequence-parallel
)

if true; then
    DISTRIBUTED_ARGS+=(
        --use-distributed-optimizer
    )
fi

if true; then
    DISTRIBUTED_ARGS+=(
        --overlap-grad-reduce
        --overlap-param-gather
    )
fi

ATTENTION_ARGS=(
    --attention-backend flash
)

LOGGING_ARGS=(
    --log-throughput
    --log-progress
    --tensorboard-dir "$TENSORBOARD_DIR"
)

TOKENIZER_ARGS=(
    --tokenizer-type GPT2BPETokenizer
    --vocab-file "$WORKDIR/data/gpt2-vocab.json"
    --merge-file "$WORKDIR/data/gpt2-merges.txt"
)

DATA_ARGS=(
    --data-path "$DATA_PREFIX"
    --data-cache-path "$DATASET_CACHE_DIR"
    --split 99,1,0
    --num-workers 1
)

PROFILER_ARGS=(
    --profile
    --use-pytorch-profiler
    --profile-step-start 10
    --profile-step-end 12
    --profile-ranks 0
)

TORCHRUN_ARGS=(
    --nproc-per-node $SLURM_GPUS_PER_NODE
    --nnodes $SLURM_NNODES
    --rdzv_endpoint $MASTER_ADDR:$MASTER_PORT
    --rdzv_backend c10d
    --max_restarts 0
    --tee 3
)

TRAINING_CMD="torchrun ${TORCHRUN_ARGS[@]} $MEGATRON_LM_DIR/pretrain_gpt.py \
    ${TRANSFORMER_ENGINE_ARGS[@]} \
    ${MODEL_ARGS[@]} \
    ${TRAINING_ARGS[@]} \
    ${RECOMPUTE_ARGS[@]} \
    ${REGULARIZATION_ARGS[@]} \
    ${LEARNING_RATE_ARGS[@]} \
    ${INITIALIZATION_ARGS[@]} \
    ${MIXED_PRECISION_ARGS[@]} \
    ${DISTRIBUTED_ARGS[@]} \
    ${ATTENTION_ARGS[@]} \
    ${LOGGING_ARGS[@]} \
    ${TOKENIZER_ARGS[@]} \
    ${DATA_ARGS[@]} \
    ${PROFILER_ARGS[@]}"

export WANDB_MODE=disabled

echo "CMD: $TRAINING_CMD"
srun -lu --mpi=pmix --network=disable_rdzv_get --environment=alps3 --cpus-per-task $SLURM_CPUS_PER_TASK --wait 60 bash -c "numactl --membind=0-3 $TRAINING_CMD"

echo "END TIME: $(date)"
