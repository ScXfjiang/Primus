#!/usr/bin/env bash
set -euo pipefail

# One-command Llama-3.1 405B FP8 pretrain on MI355X (ROCm) via Primus + TorchTitan.
# Mirrors the maxtext-slurm run_llama3_1_405b.sh ergonomics for the SMCI355/DLC cluster.
#
# Usage:
#   ./run_llama3_1_405b.sh                       # 8 nodes, steps=3, FP8, mock data
#   STEPS=3 BATCH=3 ./run_llama3_1_405b.sh
#   ROCPROF=1 ./run_llama3_1_405b.sh             # + rocprofv3 GPU trace + per-kernel CSVs
#   NODELIST=nodeA,nodeB,... ./run_llama3_1_405b.sh   # pin a specific node set
#   EXCLUDE=nodeX,nodeY ./run_llama3_1_405b.sh        # add nodes to the skip list
#
# After a ROCPROF=1 run, aggregate kernel statistics across all nodes/ranks:
#   python3 tools/rocprof_kernel_stats.py output/rocprof --shorten --top 30
#
# Notes for this cluster (see git log / chat history):
#   - Image: PUBLIC rocm/primus:v26.2. The private ...ainic77 image fails 64-GPU
#     405B with "ncclInternalError: Internal check failed".
#   - The ionic NIC ABI mismatch (host kernel verbs ABI vs container rdma-core) is
#     fixed by the surgical libionic provider mount in examples/run_local_pretrain.sh.
#   - Some nodes deny docker.sock or carry mismatched/old libionic; see EXCLUDE below.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# -------------------- job / cluster --------------------
PARTITION="${PARTITION:-Compute-DCPT}"
NODES="${NODES:-8}"
STEPS="${STEPS:-3}"
BATCH="${BATCH:-3}"          # per-GPU (local) batch size
GBS="${GBS:-192}"            # global batch size
export MASTER_PORT="${MASTER_PORT:-23456}"
export CPUS_PER_TASK="${CPUS_PER_TASK:-96}"
export NNODES="$NODES"
export SLURM_PARTITION="$PARTITION"

# -------------------- raw data + logs -> shared /perf_apps (not the small NFS home) --------------------
# The home NFS is small (~100G); rocprofv3 traces + logs are large, so write them to
# the big shared /perf_apps (74T, visible on all nodes), maxtext-style. The Primus
# exp dir (output/amd, config dumps) stays in-repo since it is tiny.
RUN_TAG="${RUN_TAG:-llama3.1-405b-$(date +%Y%m%d_%H%M%S)}"
PERF_WORKSPACE="${PERF_WORKSPACE:-/perf_apps/xuefjian_primus}"
export RUN_DIR="${RUN_DIR:-$PERF_WORKSPACE/$RUN_TAG}"
mkdir -p "$RUN_DIR" 2>/dev/null || true
chmod 777 "$PERF_WORKSPACE" "$RUN_DIR" 2>/dev/null || true   # container runs as root->nobody on NFS
export LOG_DIR="$RUN_DIR"               # slurm launch log (host-side, run_slurm_pretrain.sh)
export TRAIN_LOG="$RUN_DIR/train.log"   # in-container training log (run_pretrain.sh)
echo "RUN_DIR (logs + raw data on /perf_apps): $RUN_DIR"

# Node selection. NODELIST pins an explicit set; otherwise EXCLUDE the known-bad
# DLC nodes: docker.sock permission denied (n05-21,n05-29,n02-33) and
# mismatched/old libionic provider (n01-25,n01-29). If a run dies on a node with
# "permission denied ... docker.sock" or a HIP illegal-access after step 1, add
# that node to EXCLUDE.
export SLURM_NODELIST="${NODELIST:-}"
if [[ -n "$SLURM_NODELIST" ]]; then
    export SLURM_EXCLUDE=""
else
    export SLURM_EXCLUDE="${EXCLUDE:-smci355-ccs-aus-n05-21,smci355-ccs-aus-n05-29,smci355-ccs-aus-n02-33,smci355-ccs-aus-n01-25,smci355-ccs-aus-n01-29}"
fi

# -------------------- image --------------------
export DOCKER_IMAGE="${DOCKER_IMAGE:-docker.io/rocm/primus:v26.2}"
export CLEAN_DOCKER_CONTAINER=1
export SKIP_TRAIN=0
export GPU_MAX_HW_QUEUES=2

# -------------------- tokenizer assets (token-free) --------------------
# prepare.py needs the gated meta-llama tokenizer. Reuse the public pre-downloaded
# copy so no HF_TOKEN is required (with the tokenizer present, the download is
# skipped). Set HF_TOKEN to a real token to download instead.
export HF_TOKEN="${HF_TOKEN:-skip}"
export DATA_PATH="${DATA_PATH:-$SCRIPT_DIR/data}"
PUBLIC_ASSETS="${PUBLIC_ASSETS:-/apps/tas/0_public/data/torchtitan/Llama-3.1-405B}"
mkdir -p "$DATA_PATH/torchtitan"
if [[ ! -f "$DATA_PATH/torchtitan/Llama-3.1-405B/tokenizer.json" ]]; then
    if [[ -d "$PUBLIC_ASSETS" ]]; then
        echo "Copying tokenizer assets from $PUBLIC_ASSETS ..."
        cp -rL "$PUBLIC_ASSETS" "$DATA_PATH/torchtitan/Llama-3.1-405B"
        chmod -R a+rwX "$DATA_PATH/torchtitan/Llama-3.1-405B" 2>/dev/null || true
    else
        echo "WARNING: tokenizer assets not at $PUBLIC_ASSETS; set HF_TOKEN to a real token." >&2
    fi
fi

# -------------------- ionic NCCL / AINIC recipe --------------------
export USING_AINIC=1
export NCCL_IB_HCA="ionic_0,ionic_1,ionic_2,ionic_3,ionic_4,ionic_5,ionic_6,ionic_7"
export NCCL_SOCKET_IFNAME="fenic" GLOO_SOCKET_IFNAME="fenic"
export NCCL_IB_RETRY_CNT=20 NCCL_IB_TIMEOUT=300 NCCL_IB_TC=104 NCCL_IB_FIFO_TC=192
export NCCL_IB_GID_INDEX=1 NET_OPTIONAL_RECV_COMPLETION=1 NCCL_IB_USE_INLINE=1
export RCCL_GDR_FLUSH_GPU_MEM_NO_RELAXED_ORDERING=0 NCCL_GDR_FLUSH_DISABLE=1
export NCCL_IGNORE_CPU_AFFINITY=1 NCCL_CROSS_NIC=0 NCCL_MAX_P2P_CHANNELS=56
export NCCL_DMABUF_ENABLE=0 NCCL_IB_QPS_PER_CONNECTION=1 NCCL_CHECKS_DISABLE=1 NCCL_PXN_DISABLE=0
export ANP_HOME_DIR="/workspace/amd-anp" RCCL_HOME_DIR="/workspace/rccl" MPI_HOME_DIR="/opt/ompi"

# -------------------- AMD GPU / TE knobs --------------------
export HSA_NO_SCRATCH_RECLAIM=1 NVTE_CK_USES_BWD_V3=1 PRIMUS_TURBO_ATTN_V3_ATOMIC_FP32=0

# -------------------- optional rocprofv3 profiling (ROCPROF=1) --------------------
# Lean per-domain set keeps the .pftrace under the 1GB perfetto buffer while
# retaining all GPU kernels (GEMM + attention + RCCL ncclDevKernel). Keep STEPS
# small (trace size scales ~linearly with steps).
if [[ "${ROCPROF:-0}" == "1" ]]; then
    export ROCPROF_TRACE=1
    export ROCPROF_TRACES="${ROCPROF_TRACES:-kernel,rccl,marker}"
    export ROCPROF_OUTDIR="${ROCPROF_OUTDIR:-$RUN_DIR/rocprof}"
    # rocprofv3 writes a `.rocprofv3` scratch dir in its CWD (= this repo root).
    # The container runs as root, squashed to `nobody` on the NFS home, so the repo
    # root must be world-writable for that scratch (output/ is already writable).
    # Without this, the trace buffer callback fails with "Permission denied: .rocprofv3".
    chmod a+w "$SCRIPT_DIR" 2>/dev/null || true
    echo "rocprofv3 ENABLED: traces=$ROCPROF_TRACES outdir=$ROCPROF_OUTDIR"
fi

# -------------------- experiment --------------------
export EXP="examples/torchtitan/configs/MI355X/llama3.1_405B-FP8-pretrain.yaml"

echo "=== Llama3.1-405B FP8 | nodes=$NNODES steps=$STEPS lbs=$BATCH gbs=$GBS | image=$DOCKER_IMAGE ==="
if [[ -n "$SLURM_NODELIST" ]]; then echo "NODELIST=$SLURM_NODELIST"; else echo "EXCLUDE=$SLURM_EXCLUDE"; fi

exec bash ./examples/run_slurm_pretrain.sh \
    --training.steps "$STEPS" \
    --training.local_batch_size "$BATCH" \
    --training.global_batch_size "$GBS" \
    --training.mock_data True \
    "$@"
