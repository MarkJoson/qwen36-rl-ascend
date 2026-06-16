# qwen36-rl-ascend

Reinforcement-learning (GRPO) training for **Qwen3 / Qwen3.6-MoE** on **Huawei Ascend 910B NPU**, built on a NPU-ported [THUDM/slime](https://github.com/THUDM/slime) with an **in-memory HCCL weight-sync** rollout↔train loop (no disk round-trips) and an optimized **4+4 disaggregated** pipeline. Verified on Qwen3-8B: reward converges (≈7%→45% on dapo-math), training-phase **MFU ≈ 20%**, and train/inference log-prob **consistency r = 0.992**.

This repo is the **orchestration layer** (engine, loop, launchers, tools). It depends on two forks and several pinned upstreams.

## Companion repos / version pins
| Component | Repo / version | Notes |
|---|---|---|
| slime (RL framework, NPU port) | **MarkJoson/slime** (base `THUDM/slime@a1dddef`) | NPU device port, `nccl→hccl` weight sync, external vLLM rollout-engine injection, train/infer consistency dump |
| Megatron-LM | **MarkJoson/Megatron-LM** (`core_v0.12.1`) | 1-file torch-2.10 DCP patch (`filesystem_async.py`: trailing `SerializationFormat.TORCH_SAVE`) |
| MindSpeed | `0.12.1` (`mindspeed.megatron_adaptor`) | the NVIDIA-Megatron→NPU bridge; needs Megatron `core_v0.12.1` |
| vLLM | `0.20.2` (built from sdist, `VLLM_TARGET_DEVICE=empty --no-deps`) | pypi wheel hard-pins torch 2.11; empty-build uses box torch 2.10 |
| vllm-ascend | `0.20.2rc1` | ACL graph mode + PyHccl |
| ray / mbridge / torch_npu / CANN | `2.55` / `0.15.1` / `2.10` / `9.0.0` | — |

## Architecture
- **Disaggregated 4+4** (8× 910B3): vLLM rollout **TP=4 + ACL graph** on NPU 0–3 ∥ Megatron train **TP=2·DP=2** on NPU 4–7; `generate(step+1)` overlaps `train(step)` (fully async).
- **In-memory HCCL weight-sync (NO disk)**: after each train step, trainer rank-0 broadcasts the full HF-converted weights over an HCCL collective into the vLLM workers (verl-style). `vllm_hccl_engine.py` = the `VLLMEngine` Ray actor (a `worker_extension_cls` joins the trainer's stateless HCCL group via `collective_rpc`) + `HCCLWeightUpdater`.
- slime's `--update-weight-transport nccl` trainer side is reused unchanged (TP all-gather → Megatron→HF convert → broadcast); only rank-0 joins the group ⇒ a 2-rank {trainer, vLLM-workers} topology.

## Quickstart (paths assume the dev box `/data/.../home/slime-rl`; adjust `$W`)
```bash
# 1. env (rollout venv: vllm 0.20.2 + vllm-ascend; trainer: megatron core_v0.12.1 + mindspeed + slime)
bash env/build_vllm.sh && bash env/install_vllm_deps.sh && bash env/install_trainer.sh
# 2. convert HF -> Megatron torch_dist (run on a free NPU)
bash env/convert_qwen3_8b.sh
# 3a. closed-loop RL (4+4, in-memory HCCL, bs256, async)         -> reward convergence
bash rl/run_qwen3_8b_npu_rl_hccl.sh          # RL_NUM_ROLLOUT=200 default
# 3b. training-phase MFU (decoupled rollout, filled sequences)   -> ~20%
bash rl/run_qwen3_8b_npu_mfu.sh
# 3c. train/inference consistency check                          -> Pearson r, scatter, TIS ratio
bash consistency/run_consistency_check.sh && python3 consistency/analyze_consistency.py consistency_dump.pt
```

## Layout
- `rl/` — `vllm_hccl_engine.py` (HCCL weight-sync engine + graph mode + logprob-capture), `rl_loop_hccl.py` (async GRPO loop + rollout fn + reward), `run_qwen3_8b_npu_rl_hccl.sh` (4+4 launcher), `run_qwen3_8b_npu_mfu.sh` + `synth_rollout_data.py` (MFU), `gen_rollout_data.py`.
- `consistency/` — `run_consistency_check.sh` + `analyze_consistency.py` (TIS-ratio / correlation / scatter).
- `env/` — vLLM build + deps, trainer install, HF→mcore convert, vLLM serve.
- `tests/` — `hccl_pg_test.py` (cross-proc HCCL bcast), `end_to_end_xfer_test.py` (1.2GB transfer into live vLLM), `vllm_ext_smoke.py` (TP/graph throughput).
- `archive/` — superseded disk-based loop / debug-train launchers (reference only).
- `docs/` — port assessment + weight-sync design.

## Key Ascend gotchas (baked into the launchers)
- **TP>1 vLLM needs `VLLM_WORKER_MULTIPROC_METHOD=spawn`** (fork breaks `set_num_threads`/OpenMP). A `LLM()` in a script must be under `if __name__=="__main__"`.
- **Graph mode** = `compilation_config={"cudagraph_mode":"FULL_DECODE_ONLY"}` (ACL graph, ~7.4× decode), but needs `TORCHDYNAMO_DISABLE=0`.
- **Env splits (infer vs train)**: `TASK_QUEUE_ENABLE` and `TORCHDYNAMO_DISABLE` are `1`/`0` for training (precision/eager) but the `VLLMEngine` force-overrides them for the inference process+workers.
- `ray stop` does **not** reap vLLM `EngineCore` subprocs → the launcher `pkill`s them (else NPU HBM leaks across relaunches).
- deepscaler reward needs `</think>` in the response; with thinking-off Qwen3 use the lenient `Answer:`/`\boxed` reward in `rl_loop_hccl.py`.
