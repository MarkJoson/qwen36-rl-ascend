# SLIME ↔ vLLM-Ascend weight-sync design (modeled on verl)

Per the user's directive: weight-sync transport references **verl's** handling (verl already supports Ascend+vLLM). Source-grounded from `_ref/verl` (HEAD `ed89419`) + the SLIME v0.3.0 clone.

## How verl syncs weights (the mechanism to copy)

Both verl topologies produce the **same payload** — a generator of `(hf_param_name, torch.Tensor)` — and differ only in transport. The vLLM-side install call is always **`model.load_weights(iterator)`** (standard vLLM API; not a special inplace API, not rebuild-from-ckpt).

- **Megatron→HF reshard**: verl delegates to **mbridge** (`bridge.export_hf_weights(module)`, `verl/workers/engine/megatron/transformer_impl.py:737`) — it does the TP/EP/PP gather + per-tensor name/shape conversion + MoE un-fuse. *SLIME instead hand-writes this* (`megatron_to_hf/qwen3_5.py`) — so SLIME does NOT need mbridge for the payload.
- **Colocated transport** (`collective_rpc("update_weights_from_ipc")`): ZMQ control + device-IPC handle (`reduce_tensor`) or `/dev/shm` fallback; receiver worker-extension runs `model.load_weights` then `process_weights_after_loading`. NPU IPC needs HDK≥25.3rc1 + CANN≥8.3 (box CANN 9.0 clears it) else SHM. (`vllm_rollout/vllm_rollout.py:169-200`, `utils.py:229-343`.)
- **Disaggregated transport**: a `checkpoint_engine` registry with an **`hccl`** backend (`checkpoint_engine/hccl_checkpoint_engine.py`) = HCCL all_gather+broadcast over a *stateless* process group spanning `{trainer rank0} ∪ {all rollout NPUs}` (`broadcast`:85, recv:306-368).
- **Ascend specifics**: `verl/plugin/platform/platform_npu.py` → `device_name="npu"`, `visible_devices_envvar="ASCEND_RT_VISIBLE_DEVICES"`, **`communication_backend="hccl"`**; **sleep level forced to 1** (vLLM-Ascend has no level-2: `third_party/vllm/__init__.py:42`); env `NCCL_CUMEM_ENABLE=0`, `VLLM_ASCEND_AUTO_DETECT_QUANTIZATION=0`.

## What SLIME already has (reuse verbatim)
- `slime/backends/megatron_utils/megatron_to_hf/qwen3_5.py` — Megatron→HF for **this exact model**: GDN params (`linear_attn.in_proj_qkv/z/a/b`, `A_log`, `conv1d.weight`, `dt_bias`, `norm`, `out_proj` @170-191) + 256-expert MoE grouped (`gate_up_proj`/`down_proj` @73-76) & per-expert (@79-92), shared expert (@94-110), MTP (@6-31).
- TP/EP gather: `update_weight/common.py:15-50` (`all_gather_param`), `update_weight_from_distributed.py:152-243`.
- Three transports: `UpdateWeightFromTensor` (CUDA-IPC, **don't port first**), `UpdateWeightFromDistributed` (NCCL→**HCCL**), `UpdateWeightFromDisk` (HF ckpt reload). Engine selection: `actor.py:140-167`.

## What SLIME lacks → the port
- **No vLLM backend** — `ray/rollout.py:19,126` hard-wires `RolloutRayActor = ray.remote(SGLangEngine)`.

### New files
1. `slime/backends/vllm_utils/__init__.py`
2. `slime/backends/vllm_utils/arguments.py` — `--rollout-backend {sglang,vllm}`; vllm tp/ep/pp/dp from `rollout_num_gpus_per_engine`.
3. `slime/backends/vllm_utils/vllm_engine.py` — `class VLLMEngine(RayActor)` mirroring `SGLangEngine` (`sglang_engine.py:101`). Launch vLLM-Ascend OpenAI server subprocess (`vllm serve ... --tensor-parallel-size N --enable-expert-parallel --enforce-eager --enable-sleep-mode`). Implement the **contract SLIME calls** (so RolloutManager/actor are unchanged): `pause_generation/continue_generation/flush_cache`; `release_memory_occupation/resume_memory_occupation(tags)` → `engine.sleep(level=1)/wake_up(tags)`; `update_weights_from_disk(model_path, weight_version)`; (later) `init_weights_update_group/destroy_weights_update_group/update_weights_from_distributed`; `get/set_weight_version`, `health_generate`, `get_url`, `shutdown`. Reference signatures: `sglang_engine.py:264-543`.
4. `slime/backends/vllm_utils/worker_extension.py` — only if using the `collective_rpc` install path: port verl `vLLMColocateWorkerExtension.update_weights_from_ipc`/`_update_weights` (`utils.py:229-343`) + `patch_vllm_moe_model_weight_loader` (`utils.py:222`, `patch.py:77-143`).
5. Wire `ray/rollout.py:126`: `RolloutRayActor = ray.remote(VLLMEngine if args.rollout_backend=="vllm" else SGLangEngine)`.

### Transport rollout (recommended order)
1. **Phase 1 — `disk`** (~1-2 days, low risk). Reuse `UpdateWeightFromDisk` (writes HF via `save_hf_model_to_path` using the existing qwen3_5 converter). Only new code: `VLLMEngine.update_weights_from_disk`. **Device-agnostic, no IPC/HCCL group.** Each engine reloads the full HF ckpt and re-shards internally → sidesteps TP/EP-mismatch entirely.
2. **Phase 2 — HCCL broadcast** (~3-5 days, medium risk). Reuse SLIME's `UpdateWeightFromDistributed` sender (already does TP/EP gather + `convert_to_hf` + `dist.broadcast`); add `VLLMEngine.init_weights_update_group(backend="hccl")` + receiver mirroring verl `hccl_checkpoint_engine.py:306-368`. Add `"hccl"` to `--update-weight-transport` choices (`arguments.py:154`); change `backend="nccl"`→`"hccl"` (`update_weight_from_distributed.py:311,316`).
3. **Avoid CUDA-IPC tensor path** on NPU initially (sglang `MultiprocessingSerializer`/`FlattenedTensorBucket`).

## Gotchas
1. **vLLM-Ascend reload endpoint**: SLIME's `update_weights_from_disk` is an SGLang HTTP route; vLLM-Ascend's equivalent may be `collective_rpc("load_weights_from_path")` against a worker extension, not an HTTP route. Verify the exact surface.
2. **Sleep level 1 only** on NPU; with EP>1 + level 1, verl warns of HBM overflow — budget the 64 GB.
3. **MoE 256-expert layout**: vLLM fuses experts into `w13_weight`/`w2_weight` lacking a `weight_loader` unless `patch_vllm_moe_model_weight_loader` is applied (re-apply before every sync). Confirm vLLM-Ascend Qwen3.5 expects grouped vs per-expert names — mismatch = silent wrong weights. verl special-cases class `Qwen3_5MoeForCausalLM` (`utils.py:125`).
4. **GDN linear-attn params (highest per-param risk)**: vLLM-Ascend's GatedDeltaNet may name/shape `A_log`/`conv1d`/`dt_bias`/`in_proj_*` differently than HF. **Diff a fresh vLLM-Ascend HF load vs our converter output key-by-key before trusting sync.** The disk path runs `process_weights_after_loading` for free.
5. **TP/EP independence**: disk path sidesteps; broadcast path needs `engine_gpu_counts` correct and world_size = Σ engine gpus + 1.
6. **HCCL hang guards**: `NCCL_CUMEM_ENABLE=0`, (CANN≥8.5) `HCCL_INTRA_ROCE_ENABLE=1`.

## Version/install note
vLLM-Ascend **0.18.0** (the release with first-party Qwen3.6-35B-A3B GDN+MoE) pins **torch==2.9.0 / torch-npu==2.9.0 / triton-ascend==3.2.0**, while the box's training stack is **torch_npu 2.10 / triton-ascend 3.2.1**. Because the rollout engine is a **separate process** (disk transport fully decouples it), run it in an **isolated venv** (its own torch_npu 2.9), OR use a newer vLLM-Ascend that targets torch_npu 2.10 if it also supports the model. The trainer keeps torch_npu 2.10 + Megatron/MindSpeed. (Verify torch_npu 2.9 ABI vs the box's CANN 9.0 empirically.)
