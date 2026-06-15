# Llama-3.1-405B 8-Node FP8 Training Run (Primus + TorchTitan) — Report

> **TL;DR** — 8-node / **64x MI355X** Llama-3.1-405B **FP8** pretraining on Primus
> (TorchTitan backend), reproduced end-to-end and profiled. Run **COMPLETED cleanly (exit 0
> on all 8 nodes)**. Steady-state **~632 tokens/s/device, ~1660 TFLOP/s/device (~33% MFU),
> ~39 s/step**. RDMA runs over the AMD Pensando "ionic" NICs via a **surgical libionic
> provider mount**. **Profiling is done with PyTorch/TorchTitan's built-in `torch.profiler`
> (NOT rocprofv3)** — see §7, which is the focus of this report: it captures **all 64 GPUs**
> cleanly, whereas rocprofv3 fatally crashes at this scale. One-click launcher:
> [`run_llama3_1_405b.sh`](run_llama3_1_405b.sh).

Cluster: SMCI355 / DLC (partition `Compute-DCPT`).
Canonical run: SLURM job **16631** (torch.profiler, 2026-06-15, 10 steps).

---

## 1. Hardware & software

| Component | Version / spec |
|-----------|----------------|
| GPUs | 8 nodes x 8 = **64x AMD Instinct MI355X** (gfx950 / CDNA4) |
| Interconnect | AMD Pensando "ionic" NICs, RoCE/RDMA; intra-node XGMI |
| RCCL | **2.27.7** (stock in the image) |
| NCCL net plugin | `librccl-anp.so` (ANP, ships in the image) |
| Framework | **Primus** + **TorchTitan** backend (submodule `5fb7cc2e`), PyTorch |
| Image | **`docker.io/rocm/primus:v26.2`** (PUBLIC) |
| Profiler | **PyTorch `torch.profiler`** via TorchTitan (roctracer 4.1 backend) |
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
- Per-GPU memory: peak ~278 GiB (96.9% of HBM).
- **405B requires all 64 GPUs** (64-way FSDP); it does not fit on fewer nodes.

## 4. How it was run

```bash
cd /home/xuefjian/repos/Primus

# Plain run (no profiling), 8 known-good nodes, FP8, synthetic/mock data:
NODELIST="<8 nodes>" ./run_llama3_1_405b.sh

# PROFILED run (torch.profiler -> per-rank Chrome traces); see SS7:
STEPS=10 PERF_WORKSPACE=/perf_apps/xuefjian/<out> NODELIST="<8 nodes>" \
  ./run_llama3_1_405b.sh \
    --profiling.enable_profiling True \
    --profiling.profile_freq 6 --profiling.profiler_warmup 3 --profiling.profiler_active 1 \
    --profiling.save_traces_folder /perf_apps/xuefjian/<out>/profile_traces
```

Knobs: `STEPS`, `BATCH` (3), `GBS` (192), `NODELIST`/`EXCLUDE`, `DOCKER_IMAGE`, `SLURM_TIME`.
The launcher forwards extra `--...` args straight to TorchTitan (so `--profiling.*` needs **no
code change**). The gated meta-llama tokenizer is reused token-free from the cluster's public
copy (`mock_data=True` supplies synthetic batches; no `HF_TOKEN`, no download).

**Launch chain:** `run_llama3_1_405b.sh` -> `examples/run_slurm_pretrain.sh` (SLURM `srun`,
8 nodes) -> `examples/run_local_pretrain.sh` (Docker + **surgical ionic mount**) ->
`examples/run_pretrain.sh` (env + `torchrun`) -> `primus/cli/main.py` -> TorchTitan.

## 5. Network configuration (required for 64-GPU RDMA)

The ionic NICs need an ABI-matching userspace provider. The container's rdma-core `ionic`
provider expects kernel verbs ABI 4..4, while the host kernel exposes ABI 1. Without a fix,
NCCL `Connect` fails at 64-GPU scale with `ncclInternalError: Internal check failed`.

**Fix — surgical libionic provider mount** (in `examples/run_local_pretrain.sh`): bind-mount
ONLY the host's real `libionic-rdmav*.so` over the container's path + mount `/etc/libibverbs.d`.
This touches a single file (glibc-safe), unlike a broad `/usr/lib/x86_64-linux-gnu` mount which
clobbers glibc.

```
[IONIC] surgical provider swap: host /usr/lib/x86_64-linux-gnu/libionic.so.1.1.54.0-187
        -> container /usr/lib/x86_64-linux-gnu/libibverbs/libionic-rdmav34.so
```

ionic NCCL / AINIC env (set by `run_llama3_1_405b.sh`): `NCCL_IB_HCA=ionic_0..7`,
`NCCL_SOCKET_IFNAME/GLOO_SOCKET_IFNAME=fenic`, `NCCL_IB_QPS_PER_CONNECTION=1`,
`NCCL_IB_GID_INDEX=1`, `NCCL_IB_TC/FIFO_TC=104/192`, `NCCL_GDR_FLUSH_DISABLE=1`,
`NCCL_CROSS_NIC/DMABUF_ENABLE=0`, `NCCL_NET_PLUGIN=librccl-anp.so`.

## 6. Results — performance (job 16631, 2026-06-15)

Per-step (torch.profiler active only at step 6; steps 2-5 and 8-10 are clean):

| Step | Tokens/s/device | TFLOP/s/device | Note |
|------|-----------------|----------------|------|
| 1 | 207 | 544 | compile + warmup (excluded) |
| 2-5 | 631 / 637 / 636 / 631 | ~1660 | steady |
| 6 | 627 | 1645 | profiler **active** (minor overhead) |
| 7 | 588 | 1543 | profiler teardown |
| 8-10 | 626 / 633 / 631 | ~1655 | steady |

- **Steady-state (clean steps): ~632 tokens/s/device, ~1660 TFLOP/s/device, ~39 s/step.**
- **MFU ~33%** (TFLOP/s / ~5 PFLOP/s MI355X dense-FP8 peak). **Ignore** TorchTitan's printed
  `mfu` (wrong default peak); use **TFLOP/s/device**.
- Global throughput ~632 x 64 ≈ **~40,400 tokens/s**.
- **Profiling overhead is local to the active step** (step 6 = 627 vs ~632 steady) — steady
  throughput is unaffected.
- `mock_data=True` -> loss is not meaningful (throughput/plumbing reproduction).
- Status: **COMPLETED, exit 0** on all 8 nodes.

---

## 7. Profiling — how to generate Primus profiling data (the important part)

**Use PyTorch/TorchTitan's built-in `torch.profiler`. Do NOT use rocprofv3 for Primus at
64-GPU scale** — it crashes (see §7.3).

### 7.1 Method (recommended)

TorchTitan has a native `torch.profiler` integration ([`torchtitan/tools/profiling.py`](third_party/torchtitan/torchtitan/tools/profiling.py)).
Enable it via CLI overrides forwarded by the launcher (no code change):

```bash
STEPS=10 PERF_WORKSPACE=/perf_apps/xuefjian/<out> NODELIST="<8 nodes>" \
  ./run_llama3_1_405b.sh \
    --profiling.enable_profiling True \
    --profiling.profile_freq 6 \
    --profiling.profiler_warmup 3 \
    --profiling.profiler_active 1 \
    --profiling.save_traces_folder /perf_apps/xuefjian/<out>/profile_traces
```

- **Schedule:** torch.profiler runs `wait = profile_freq - (warmup + active)`, then `warmup`,
  then `active` steps. With `profile_freq=6, warmup=3, active=1` it captures **step 6** (a
  steady step; Primus step 1 is the compile/warmup step). `STEPS` must be `>= profile_freq`;
  use `STEPS=10` to also get clean steady steps before and after the profiled one.
- **Output path:** `save_traces_folder` is `os.path.join(base, folder)` — pass an **absolute
  `/perf_apps/...` path** to route traces straight to the big share (avoids filling `$HOME`).
- **Output layout (per-rank Chrome trace JSON):**
  ```
  <save_traces_folder>/iteration_6/<host>_<pid>/rank<N>_trace.json
  ```

### 7.2 Why this works (and what you get)

`torch.profiler` runs **inside each training process and finalizes per-process independently**,
so it scales cleanly to all 64 ranks. Verified on job 16631:

- **64 / 64 rank traces written, complete and uniform** (~110 MB each, 6.9 GB total), exit 0,
  no crash, no manual cleanup.
- Each trace is a Chrome Trace Event JSON (rank 0: ~398k events) containing **GPU kernel
  events** (`cat=kernel`, e.g. `ncclDevKernel_*`, Tensile `Cijk_*`, aiter `fmha_*`),
  `gpu_memcpy`, host `cpu_op` / `cuda_runtime`, **CPU->GPU launch flows** (`ac2g`), and op
  **input shapes** (`record_shapes`).
- **Consumable two ways:**
  - **TraceLens** (`pip install git+https://github.com/AMD-AGI/TraceLens.git`):
    `TraceLens_generate_perf_report_pytorch --profile_json_path rank0_trace.json` -> GPU
    timeline breakdown (compute / exposed-comm / idle), per-op + per-shape tables, roofline.
  - **Perfetto UI** (https://ui.perfetto.dev): drag-drop a `rankN_trace.json` (gzip first if
    >100 MB) to see the GPU kernel timeline per stream, with CPU->kernel flows.

### 7.3 Why NOT rocprofv3 (the failure, with evidence)

Wrapping `torchrun` in `rocprofv3` (the old `ROCPROF=1` path) **fatally crashes at 64-GPU
scale**. A controlled experiment (job 16619, finalize left running, monitored 30 min) showed:

```
F ... metadata.cpp:751] Information of the agent with handle: 32106 is not present
   <stack trace>  ->  rocprofv3 caught signal 6 (SIGABRT)
```

- rocprofv3 finishes the run, starts serializing per-GPU traces, then hits a **fatal
  "agent handle not present"** assertion and calls `abort()` (SIGABRT). Its crash handler then
  re-catches signal 6 and **busy-spins** (processes stuck at ~112% CPU in `futex_wait`).
- **Output is partial and waiting does not help:** counts froze at **1 pftrace + 9 non-empty
  CSVs** and did not move over a 26-minute watch. The per-rank `kernel_trace.csv` are
  **all-or-nothing** — most are **empty** (the ranks whose finalize didn't complete); only the
  ranks serialized before the abort have data. Different runs freeze at different counts
  (1 / 10 / 14) due to the race.
- **Root cause:** Primus runs **64 processes per job (1 per GPU)**, and every process sets
  `HIP_VISIBLE_DEVICES=0..7` (sees all 8 node GPUs), so each of the 64 rocprofv3 sessions
  enumerates all 8 agents -> agent-handle/metadata bookkeeping conflicts during serialization
  -> fatal. **MaxText is immune** (1 process/node -> 8 clean sessions). rocprofv3 here is
  **rocm-7.2.0**.
- If rocprofv3 is ever required for Primus, the only reliable workarounds are: profile **one
  rank per node**, restrict each session to **its own GPU**, or use a **patched/newer
  rocprofiler-sdk**. torch.profiler (§7.1) avoids the whole problem and is the recommended path.

---

## 8. Kernel breakdown

Generate it from the torch.profiler traces with TraceLens (per §7.2), which gives the GPU
timeline (compute / exposed-comm / idle), per-category kernel time (GEMM / RCCL / attention /
fusions), per-shape detail, and roofline TFLOP/s. Steady-state shape on MI355X is FP8-GEMM +
RCCL dominated. Because Primus overlaps FSDP collectives behind compute, its summed RCCL time
is large but mostly **hidden** (not on the critical path) — confirm this on a rank's timeline
(GEMM/attention on the compute stream, `ncclDevKernel` on separate streams).

## 9. Cluster gotchas

| Issue | Symptom | Mitigation |
|-------|---------|------------|
| **rocprofv3 fatal crash** | `metadata.cpp:751 agent handle not present` -> SIGABRT; only ~1-14/64 traces survive | **Use torch.profiler** (§7), not `ROCPROF=1` |
| ionic NIC ABI mismatch | `ncclInternalError` at 64-GPU NCCL Connect | surgical libionic mount (built into `run_local_pretrain.sh`) |
| docker.sock permission denied | task exits 1 at container launch (e.g. `n05-21`, `n05-29`, `n02-33`) | `EXCLUDE`/`NODELIST` to skip them |
| mismatched/old libionic | step-1 OK then `HIP error: illegal memory access` on `n01-25`, `n01-29` | use uniform `1.1.54.0-187` nodes |
| NFS root_squash on `$HOME` | container (root->nobody) can't write the mounted repo | `output/`, `data/`, `third_party/` world-writable; route profiler traces to `/perf_apps` |

## 10. Files / knobs for this reproduction

| File | Role |
|------|------|
| [`run_llama3_1_405b.sh`](run_llama3_1_405b.sh) | one-click launcher (recipe + node knobs); forwards `--profiling.*` to TorchTitan |
| [`examples/run_local_pretrain.sh`](examples/run_local_pretrain.sh) | surgical ionic provider mount |
| [`examples/run_slurm_pretrain.sh`](examples/run_slurm_pretrain.sh) | `SLURM_EXCLUDE` / `SLURM_TIME` support |
| [`third_party/torchtitan/torchtitan/tools/profiling.py`](third_party/torchtitan/torchtitan/tools/profiling.py) | TorchTitan's `torch.profiler` integration (the profiling path used here) |

**Note:** the older `rocprofv3` wrapper (`ROCPROF=1` in `examples/run_pretrain.sh`) and the
`tools/rocprof_kernel_stats.py` aggregator are **deprecated for Primus** because of the §7.3
crash; they remain only for reference. Use the `torch.profiler` path in §7.

Related: maxtext-slurm [`LLAMA31_405B_RUN_REPORT.md`](../maxtext-slurm/LLAMA31_405B_RUN_REPORT.md)
(JAX/MaxText side, which **does** use rocprofv3 successfully — 1 process/node, no crash).
