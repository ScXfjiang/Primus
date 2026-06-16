# Llama-3.1-405B 8-Node FP8 Training Run (Primus + TorchTitan) — Throughput Baseline

> **TL;DR** — 8-node / **64x MI355X** Llama-3.1-405B **FP8** pretraining on Primus (TorchTitan
> backend), run **without any profiler** to establish a clean throughput baseline for later
> tuning. Run **COMPLETED cleanly (exit 0 on all 8 nodes)**, 10 steps. **Steady-state ~673
> tokens/s/device, ~1768 TFLOP/s/device (~33% MFU), ~37 s/step**. RDMA over the AMD Pensando
> "ionic" NICs via the surgical libionic mount + `NCCL_IB_QPS_PER_CONNECTION=1` (ionic recipe).
> **Profiling (torch.profiler) is intentionally NOT run here — it is a separate follow-up task**
> (and at this batch needs a memory fix; see §7).

Cluster: SMCI355 / DLC (partition `Compute-DCPT`). Canonical run: 2026-06-16, 10 steps, no profiler (srun, exit 0 on all 8 nodes).
Run dir: `/perf_apps/xuefjian/llama405b_20260616_133330/primus/`.

**Nodes (8, explicitly pinned, shared with the MaxText baseline run):**
`smci355-ccs-aus-n01-33, n02-21, n03-33, n04-21, n04-25, n04-29, n04-33, n05-33`

---

## 1. Hardware & software

| Component | Version / spec |
|-----------|----------------|
| GPUs | 8 nodes x 8 = **64x AMD Instinct MI355X** (gfx950 / CDNA4) |
| Interconnect | AMD Pensando "ionic" NICs, RoCE/RDMA; intra-node XGMI |
| RCCL | **2.27.7** (stock in the image) |
| NCCL net plugin | `librccl-anp.so` (ANP, ships in the image) |
| Framework | **Primus** + **TorchTitan** backend, PyTorch **2.10.0a0+git449b176** |
| Image | **`docker.io/rocm/primus:v26.2`** (PUBLIC) |
| Profiler | **none** (this is a throughput baseline; torch.profiler is a later task) |
| Kernels | aiter FMHA v3 (gfx950), Tensile FP8 GEMM, Triton fusions |

## 2. Model configuration (Llama-3.1-405B)

| Parameter | Value |
|-----------|-------|
| Sequence length | 8192 |
| Precision | **FP8** (Tensile F8 GEMM), BF16 attention |
| FSDP FP8 all-gather | `enable_fsdp_float8_all_gather: true` (Float8Linear) |
| Activation recompute | per-op SAC |
| Config | [`examples/torchtitan/configs/MI355X/llama3.1_405B-FP8-pretrain.yaml`](examples/torchtitan/configs/MI355X/llama3.1_405B-FP8-pretrain.yaml) |

## 3. Parallelism & batch

- **64-way pure FSDP** (ZeRO-3 style), no tensor parallelism. Log: `Building 1-D device mesh with ['dp_shard'], [64]`.
- `local_batch_size = 3` (per GPU) -> **global batch = 192** (64 x 3); `gradient_accumulation_steps = 1`.
- Tokens/step = 192 x 8192 = **1,572,864**.
- Per-GPU memory: peak ~280 GiB (**~97.4% of HBM**) — see §7 on why profiling does not fit here.
- **405B requires all 64 GPUs** (64-way FSDP); it does not fit on fewer nodes.

## 4. How it was run

```bash
cd /home/xuefjian/repos/Primus

RUN_DIR=/perf_apps/xuefjian/llama405b_20260616_133330/primus \
STEPS=10 BATCH=3 \
NODELIST="smci355-ccs-aus-n01-33,smci355-ccs-aus-n02-21,smci355-ccs-aus-n03-33,smci355-ccs-aus-n04-21,smci355-ccs-aus-n04-25,smci355-ccs-aus-n04-29,smci355-ccs-aus-n04-33,smci355-ccs-aus-n05-33" \
  ./run_llama3_1_405b.sh
```

No `--profiling.*` flags are passed (`enable_profiling` defaults to False). `mock_data=True`
supplies synthetic batches (token-free; no `HF_TOKEN`, no download).

**Launch chain:** `run_llama3_1_405b.sh` -> `examples/run_slurm_pretrain.sh` (SLURM `srun`,
8 nodes, blocking) -> `examples/run_local_pretrain.sh` (Docker + **surgical ionic mount**) ->
`examples/run_pretrain.sh` (env + `torchrun`) -> `primus/cli/main.py` -> TorchTitan.

ionic NCCL / AINIC env (set by `run_llama3_1_405b.sh`): `NCCL_IB_HCA=ionic_0..7`,
`NCCL_SOCKET_IFNAME/GLOO_SOCKET_IFNAME=fenic`, **`NCCL_IB_QPS_PER_CONNECTION=1`**,
`NCCL_IB_GID_INDEX=1`, `NCCL_IB_TC/FIFO_TC=104/192`, `NCCL_GDR_FLUSH_DISABLE=1`,
`NCCL_CROSS_NIC/DMABUF_ENABLE=0`. The surgical libionic mount fixes the ionic ABI mismatch
that otherwise fails 64-GPU NCCL Connect with `ncclInternalError`.

## 5. Results — performance (no profiler)

| Step | Tokens/s/device | TFLOP/s/device | HBM | Note |
|------|-----------------|----------------|-----|------|
| 1 | 209 | 548.9 | 89.14% | compile + warmup (excluded) |
| 2 | 666 | 1748.0 | 95.93% | steady |
| 3 | 654 | 1718.3 | 96.87% | steady |
| 4 | 663 | 1739.7 | 96.36% | steady |
| 5 | 663 | 1739.7 | 97.35% | steady |
| 6 | 672 | 1765.0 | 96.04% | steady |
| 7 | 680 | 1784.2 | 97.35% | steady |
| 8 | 685 | 1797.9 | 95.94% | steady |
| 9 | 686 | 1800.8 | 97.39% | steady |
| 10 | 692 | 1816.0 | 95.94% | steady |

- **Steady-state (steps 2-10): ~673 tokens/s/device, ~1768 TFLOP/s/device, ~37 s/step.**
- **MFU ~33%** (TFLOP/s / ~5 PFLOP/s MI355X dense-FP8 peak). **Ignore** TorchTitan's printed
  `mfu` (wrong default peak, prints >100%); use **TFLOP/s/device**.
- Global throughput ~673 x 64 ≈ **~43,000 tokens/s**.
- `mock_data=True` -> loss is not meaningful (throughput/plumbing reproduction; it oscillates).
- Status: **COMPLETED, exit 0** on all 8 nodes.

## 6. Consistency check (clean baseline)

- This run reproduces (and slightly exceeds) the historical Primus good-node numbers
  (**~666 tokens/s/device, ~1660 TFLOP/s/device**) within variance -> established as the
  **throughput baseline** for subsequent tuning.
- Same 8 nodes as the MaxText baseline run, back-to-back.

## 7. Profiling — deferred to a follow-up task (with a memory caveat)

Profiling was intentionally **not** run here. Note for the follow-up task: enabling
`torch.profiler` at `local_batch_size=3` **OOMs** at 64-GPU scale. This baseline already sits at
**~97% HBM** in steady state; kineto trace buffers accumulate on top and tip it over with a
`HIP out of memory` during the FSDP all-gather (observed on a prior attempt: crash at step 4
after profiling iterations 2-3 back-to-back). When profiling is needed, mitigate first, e.g.:

- set `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True` (reclaims the large reserved-but-unallocated fragment), and/or
- lower `BATCH=2` to free HBM headroom for the profiler, and/or
- profile a single iteration only (raise `profile_freq` so only one capture cycle fires).

torch.profiler scales cleanly to all 64 ranks (per-process finalize); rocprofv3 is **not** usable
for Primus at 64-GPU scale (fatal `metadata.cpp:751 agent handle not present` -> SIGABRT). Use
`--profiling.enable_profiling True --profiling.save_traces_folder <abs /perf_apps path>` once the
memory mitigation above is in place.

## 8. Cluster gotchas

| Issue | Symptom | Mitigation |
|-------|---------|------------|
| torch.profiler OOM at batch=3 | `HIP out of memory` ~step 4 (HBM already ~97%) | `expandable_segments`, `BATCH=2`, or single-iteration profiling (§7) |
| ionic NIC ABI mismatch | `ncclInternalError` at 64-GPU NCCL Connect | surgical libionic mount (built into `run_local_pretrain.sh`) |
| docker.sock permission denied | task exits 1 at container launch (e.g. `n05-21`, `n05-29`, `n02-33`) | `EXCLUDE`/`NODELIST` to skip them |
| mismatched/old libionic | step-1 OK then `HIP error: illegal memory access` on `n01-25`, `n01-29` | use uniform `1.1.54.0-187` nodes |
| NFS root_squash on `$HOME` | container (root->nobody) can't write the mounted repo | route logs/data to `/perf_apps` |

Related: maxtext-slurm [`LLAMA31_405B_RUN_REPORT.md`](../maxtext-slurm/LLAMA31_405B_RUN_REPORT.md) (JAX/MaxText side, same 8 nodes, same baseline run).
