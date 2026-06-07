# Llama-3.1-405B 8-Node FP8 Training Run (Primus + TorchTitan) — Report

> **TL;DR** — 8-node / **64x MI355X** Llama-3.1-405B **FP8** pretraining on the Primus
> framework (TorchTitan backend), 3 steps, reproduced end-to-end and profiled with
> rocprofv3. Run **COMPLETED cleanly (exit 0 on all 8 nodes)**. Steady-state
> **~636 tokens/s/device, ~1669 TFLOP/s/device (~33% MFU), ~39 s/step**. RDMA ran over
> the AMD Pensando "ionic" NICs via a **surgical libionic provider mount** — without it,
> 64-GPU NCCL init fails with `ncclInternalError: Internal check failed` (the same ionic
> ABI mismatch documented for MaxText). One-click launcher: [`run_llama3_1_405b.sh`](run_llama3_1_405b.sh).

Branch: `llama3_experiment_dlc`. Cluster: SMCI355 / DLC (partition `Compute-DCPT`).
Runs: SLURM job **16107** (clean, 2026-06-07) and **16114** (rocprofv3-profiled).

---

## 1. Hardware & software

| Component | Version / spec |
|-----------|----------------|
| GPUs | 8 nodes x 8 = **64x AMD Instinct MI355X** (gfx950 / CDNA4) |
| Interconnect | AMD Pensando "ionic" NICs, RoCE/RDMA; intra-node XGMI |
| RCCL | **2.27.7** (stock in the image; no PR #2063 rebuild — Primus did not need it) |
| NCCL net plugin | `librccl-anp.so` (ANP, ships in the image) |
| Framework | **Primus** + **TorchTitan** backend (submodule `5fb7cc2e`), PyTorch |
| Image | **`docker.io/rocm/primus:v26.2`** (PUBLIC). The private `...ainic77` image fails 64-GPU 405B with `ncclInternalError`. |
| Kernels | aiter FMHA (gfx950), Tensile FP8 GEMM, Triton fusions |

## 2. Model configuration (Llama-3.1-405B)

| Parameter | Value |
|-----------|-------|
| Sequence length | 8192 |
| Precision | **FP8** (Tensile F8 GEMM), BF16 attention |
| FSDP FP8 all-gather | `enable_fsdp_float8_all_gather: true`, `precompute_float8_dynamic_scale_for_fsdp: true` |
| Activation recompute | per-op SAC (`per_op_sac_force_recompute_mm_shapes_by_fqns`) |
| Config | [`examples/torchtitan/configs/MI355X/llama3.1_405B-FP8-pretrain.yaml`](examples/torchtitan/configs/MI355X/llama3.1_405B-FP8-pretrain.yaml) |

## 3. Parallelism & batch

- **64-way pure FSDP** (ZeRO-3 style), no tensor parallelism. Log: `Building 1-D device mesh with ['dp_shard'], [64]`.
- `local_batch_size = 3` (per GPU) -> **global batch = 192** (64 x 3); `gradient_accumulation_steps = 1`.
- Tokens/step = 192 x 8192 = **1,572,864**.
- Per-GPU memory: model shard 23.65 GiB; peak ~278 GiB (96.9% of HBM).

## 4. How it was run

One command (the launcher encapsulates the whole proven recipe):

```bash
cd /home/xuefjian/repos/Primus

# Clean 3-step run on 8 known-good nodes (FP8, synthetic/mock data):
NODELIST="smci355-ccs-aus-n02-25,smci355-ccs-aus-n03-33,smci355-ccs-aus-n04-21,\
smci355-ccs-aus-n04-25,smci355-ccs-aus-n04-29,smci355-ccs-aus-n04-33,\
smci355-ccs-aus-n05-33,smci355-ccs-aus-n06-25" \
  ./run_llama3_1_405b.sh

# Or let it auto-exclude the known-bad nodes and pick any 8 idle:
./run_llama3_1_405b.sh

# With rocprofv3 GPU trace + per-kernel CSVs:
ROCPROF=1 NODELIST="..." ./run_llama3_1_405b.sh

# Aggregate kernel statistics afterwards:
python3 tools/rocprof_kernel_stats.py output/rocprof --shorten --top 30
```

Knobs (env vars): `STEPS` (default 3), `BATCH` (3), `GBS` (192), `NODELIST` / `EXCLUDE`,
`ROCPROF` (0/1), `DOCKER_IMAGE`, `HF_TOKEN` (default `skip`, token-free via public assets).

**Launch chain:** `run_llama3_1_405b.sh` -> `examples/run_slurm_pretrain.sh` (SLURM `srun`,
8 nodes) -> `examples/run_local_pretrain.sh` (Docker + **surgical ionic mount**) ->
`examples/run_pretrain.sh` (env + `torchrun` [+ optional `rocprofv3`]) ->
`primus/cli/main.py` -> TorchTitan.

The gated meta-llama tokenizer is reused token-free from the cluster's public copy
`/apps/tas/0_public/data/torchtitan/Llama-3.1-405B` (copied into `data/torchtitan/`), so no
real `HF_TOKEN` and no download are required (`mock_data=True` supplies synthetic batches).

## 5. Network configuration (the key part)

The ionic NICs need an ABI-matching userspace provider. The container's rdma-core
`ionic` provider expects kernel verbs ABI 4..4, while the host kernel exposes ABI 1
(`libibverbs: Driver ionic does not support the kernel ABI of 1 (supports 4 to 4)`). Without
a fix, NCCL `Connect` fails at 64-GPU scale with `ncclInternalError: Internal check failed`.

**Fix — surgical libionic provider mount** (added to `examples/run_local_pretrain.sh`,
mirrors maxtext-slurm): bind-mount ONLY the host's real `libionic-rdmav*.so` over the
container's path + mount `/etc/libibverbs.d`. This touches a single file (glibc-safe), unlike
a broad `/usr/lib/x86_64-linux-gnu` mount which clobbers glibc (host 2.35 < image 2.39).

```
[IONIC] surgical provider swap: host /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187
        -> container /usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so
```

ionic NCCL / AINIC environment (set by `run_llama3_1_405b.sh`):

| Setting | Value | Purpose |
|---------|-------|---------|
| `NCCL_IB_HCA` | `ionic_0..ionic_7` | the 8 ionic RDMA NICs |
| `NCCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME` | `fenic` | OOB / bootstrap interface |
| `NCCL_IB_QPS_PER_CONNECTION` | **1** | ionic QP table is small; >1 overflows at 8-node scale |
| `NCCL_IB_GID_INDEX` | 1 | RoCE GID |
| `NCCL_IB_TC` / `NCCL_IB_FIFO_TC` | 104 / 192 | traffic class |
| `NCCL_IB_TIMEOUT` / `NCCL_IB_RETRY_CNT` | 300 / 20 | robust IB timeouts |
| `NCCL_GDR_FLUSH_DISABLE` | 1 | GDR tuning for ionic |
| `NCCL_CROSS_NIC` / `NCCL_DMABUF_ENABLE` | 0 / 0 | ionic-specific |
| `NCCL_MAX_P2P_CHANNELS` | 56 | |
| `NCCL_NET_PLUGIN` | `librccl-anp.so` | AMD ANP plugin (in image) |

Verified healthy: NCCL connected across all 64 GPUs, no socket fallback, no `ncclInternalError`.

## 6. Results — performance (clean run, job 16107)

| Step | Step time | Tokens/s/device | TFLOP/s/device | Loss | Note |
|------|-----------|-----------------|----------------|------|------|
| 1 | — | 204 | 536 | 12.24 | compile + warmup |
| 2 | ~39 s | 639 | 1677 | 48.86 | steady |
| 3 | ~39 s | 633 | 1661 | 9.70 | steady |

- **Steady-state (steps 2-3): ~636 tokens/s/device, ~1669 TFLOP/s/device, ~39 s/step.**
- **MFU ~33%** (TFLOP/s / ~5 PFLOP/s MI355X dense-FP8 peak — same basis as the MaxText
  report's 32.5%). **Note:** TorchTitan's printed `mfu` (~532%) uses a wrong default peak;
  use **TFLOP/s/device** for comparison. Primus 405B FP8 (~1669) is on par with MaxText/JAX (~1626).
- Global throughput: ~636 x 64 ≈ **~40,700 tokens/s** (1,572,864 tokens / ~39 s).
- **Loss is not meaningful here** — `mock_data=True` feeds synthetic batches (this is a
  throughput / plumbing reproduction, not a convergence run).
- Status: **COMPLETED, exit 0** on all 8 nodes. Profiling overhead negligible for steady
  steps (profiled job 16114 step 2 = 644 tps / 1689 TFLOP/s, matches the non-profiled 639/1677).

## 7. Profiling (rocprofv3)

Enabled with `ROCPROF=1`; the wrapper lives in `examples/run_pretrain.sh` (mirrors
maxtext-slurm `_train.sh`): lean per-domain set `kernel,rccl,marker` keeps each `.pftrace`
under the 1 GB perfetto buffer while retaining all GPU kernels.

```
rocprofv3 --output-format pftrace csv --output-directory output/rocprof/%hostname%/%pid% \
          --kernel-trace --rccl-trace --marker-trace -- torchrun ... primus/cli/main.py ...
```

Because TorchTitan uses **8 worker processes per node (1 per GPU)** (vs MaxText/JAX's 1
process/node), rocprofv3 produces **8 traces per node (1 GPU each, ~555 MB)**, not 1
combined trace. Artifacts under `output/rocprof/`:

```
<host>/<pid>/<host>/<pid>_results.pftrace     # GPU timeline, per rank -> https://ui.perfetto.dev
<host>/<pid>/<host>/<pid>_kernel_trace.csv    # per-kernel records (64 = 8 nodes x 8 ranks)
kernel_stats.csv                               # aggregated kernel statistics
```

**Compute/comm overlap** is visible within a single rank's trace: compute runs on HIP
stream 0 (GEMM + attention + fusions), RCCL on separate streams (`ncclDevKernel`); open one
`.pftrace` and check whether RCCL slices overlap compute (hidden) or are exposed.

## 8. Kernel breakdown (cluster-wide, 64 ranks, 3 steps)

| Category | Share | Detail |
|----------|-------|--------|
| **RCCL** (`ncclDevKernel`) | ~52% | inflated by the first-step init barrier (one instance up to 43 s) |
| **FP8 GEMM** (`Cijk_*` Tensile) | ~32% | F8BS 17.1% + F8B8BS 15.0% (MT256x256x128) |
| **Attention** (`aiter::fmha_*`) | ~4% | bwd + fwd (hd128, causal, BF16) |
| copy / Triton fusions (RMSNorm, scaled_mm, silu, FP8 abs/max) | ~12% | |

Totals: 117 unique kernels, ~1.96M dispatches. **Caveat:** the RCCL share is overlap-blind
(sum of kernel durations) and heavily inflated by the slow profiled step-1 startup barriers.
For a steady-state breakdown, filter `kernel_trace.csv` to the step 2-3 time window; the
MaxText steady-state reference is ~58% GEMM / ~21% RCCL / ~10% attention.

## 9. Cluster gotchas encountered (node selection matters)

| Issue | Symptom | Mitigation |
|-------|---------|------------|
| ionic NIC ABI mismatch | `ncclInternalError` at 64-GPU NCCL Connect | surgical libionic mount (built into `run_local_pretrain.sh`) |
| docker.sock permission denied | task exits 1 at container launch (e.g. `n05-21`, `n05-29`, `n02-33`) | `EXCLUDE`/`NODELIST` to skip them |
| mismatched/old libionic on some nodes | step-1 OK then `HIP error: illegal memory access` (FSDP reduce-scatter) on `n01-25`, `n01-29` | exclude old-libionic nodes; use uniform `1.1.54.0-187` nodes |
| NFS root_squash on `$HOME` | container (root->nobody) can't write the mounted repo | `output/`, `data/`, `third_party/` world-writable; `ROCPROF=1` also needs the repo root writable for the `.rocprofv3` scratch |

The launcher's default `EXCLUDE` already skips the known-bad DLC nodes.

## 10. Files added / changed for this reproduction

| File | Change |
|------|--------|
| [`run_llama3_1_405b.sh`](run_llama3_1_405b.sh) | NEW — one-click launcher (recipe + `ROCPROF`/node knobs) |
| [`tools/rocprof_kernel_stats.py`](tools/rocprof_kernel_stats.py) | NEW — kernel-stats aggregator (from maxtext-slurm) |
| `examples/run_pretrain.sh` | added the `rocprofv3` wrapper (`ROCPROF_TRACE=1`) |
| `examples/run_local_pretrain.sh` | added the surgical ionic provider mount + `ROCPROF_*` env passthrough |
| `examples/run_slurm_pretrain.sh` | added `SLURM_EXCLUDE` node-exclusion support |
| `third_party/torchtitan` | submodule initialized (`5fb7cc2e`) |

Related: maxtext-slurm [`LLAMA31_405B_RUN_REPORT.md`](../maxtext-slurm/LLAMA31_405B_RUN_REPORT.md),
[`ROCPROF_TRACE_REPORT.md`](../maxtext-slurm/ROCPROF_TRACE_REPORT.md) (same cluster, JAX/MaxText side).
