# SLIME RL on Ascend NPU for Qwen3.6-35B-A3B — Environment Research & Port Assessment
llll
**Date**: 2026-06-15
**Target**: Stand up a [SLIME](https://github.com/THUDM/slime) reinforcement-learning training environment for **Qwen3.6-35B-A3B (MoE)** on **Ascend 910B3 NPU**, reusing the validated MindSpeed-MM FSDP SFT environment under `~/Research/sft-env`.
**Status**: Investigation complete. This is a research + porting plan, not yet an implementation.
**Method**: 6-agent code investigation over the SLIME clone + MindSpeed-MM + the SFT overlay, plus live `ssh npu` probing and web verification of NPU inference-engine support.

---

## 0. TL;DR

- **Feasible, but "risky" (multi-step), not a config flip.** The make-or-break question — *can an NPU engine serve this model for RL rollout with a SLIME-drivable weight-update path?* — resolves **yes via vLLM-Ascend + disk weight-transport**, but several unproven integrations stack up.
- **SLIME already ships an Ascend port** (`slime/docker/npu_patch/*.patch`) **and the exact model** (`scripts/models/qwen3.5-35B-A3B.sh`, `slime_plugins/models/qwen3_5.py`, `tests/test_qwen3.6_35B_A3B_pd_mooncake.py`) — but that port targets **slime v0.2.2 / CANN 8.5 / torch_npu 2.8**, and our clone is **v0.3.0** on a **CANN 9.0 / torch_npu 2.10** box. `git apply --check docker/npu_patch/slime.patch` **fails on all 11 files**. The port must be **re-derived for v0.3.0**, not re-applied.
- **The hardware is ready**: `npu` = single **8× 910B3 (64 GB)** k8s pod, 192 vCPU, **2 TB RAM**, CANN 9.0.0, torch_npu 2.10 verified working. `npu2` is down. Internet + pip mirrors are open (`vllm-ascend` 0.18.0 and `ray` 2.55.1 installable).
- **Both training-backend options are viable but each has one hard part** — this is the central decision (see §5).
- **Recommended approach: de-risk in backend-agnostic phases first** (rollout + weight-sync on the *non-GDN* Qwen3-30B-A3B), then commit the trainer backend. The recommended primary rollout path is **vLLM-Ascend external engine + `--update-weight-transport disk`**.

---

## 0.6 Decision & updates (2026-06-15, post-investigation)

- **Training backend = Megatron-native (Option A)** — user decision. Stay on SLIME mainline; reuse its RL actor + `qwen3_5` Megatron spec. (FSDP-reuse kept only as a documented fallback.)
- **Skip multimodal** — text-only RL (vision tower dormant).
- **Weight-sync = modeled on verl's Ascend+vLLM handling** (user directive). verl uses a stream of `(hf_name, tensor)` → vLLM `model.load_weights`, via `collective_rpc` (colocated IPC/SHM) or an **`hccl` checkpoint-engine broadcast** (disaggregated). SLIME already hand-writes the Megatron→HF qwen3_5 converter, so it needs only a new **`VLLMEngine`** rollout actor + a transport. **Start with `disk` transport (low risk), then HCCL broadcast.** Full file-by-file design in **`docs/weight-sync-design.md`**.
- **Rollout engine version**: use **vLLM-Ascend `0.20.2rc1`** — it pins **torch_npu 2.10.0 / triton-ascend 3.2.1 = the box's exact stack** (the 0.18.0 GA pins torch_npu 2.9.0, which would clash). Run the engine in an **isolated venv** (`~/slime-rl/venv`, `--system-site-packages`) separate from the SFT/training venv. Earlier "needs CANN 8.5/torch_npu 2.8" was stale.

---

## 1. Verified environment (live `ssh npu`, 2026-06-15)

### 1.1 Hardware
| | |
|---|---|
| Host `npu` | k8s pod `ascend-k8s-...`, aarch64 Kunpeng, **192 vCPU**, **~2 TB RAM** |
| Accelerators | **8× Ascend 910B3**, 64 GB HBM each (`/dev/davinci0-7`), all Health OK, npu-smi 24.1.rc2 |
| CANN / driver | **CANN 9.0.0**, driver 24.1.rc2 |
| After `source set_env.sh` | `torch.npu.is_available()=True`, `device_count()=8` ✅ |
| Host `npu2` (:8766) | **DOWN** (connection refused) — plan for a **single 8-card node** |
| Storage | overlay 3.5 T (~900 G free); shared `/data` ("dpc" distributed FS — `filelock` unreliable, keep caches on local `/tmp`) |

> The earlier "connection reset / torch_npu import failure" was simply the fresh pod's CANN env not being sourced. NPU is fully functional.

### 1.2 Software (venv `~/qwen36-sft-env`, verified via `pip list`)
- Python 3.11.15; **torch 2.10.0+cpu + torch_npu 2.10.0**; **triton 3.5.0 + triton-ascend 3.2.1**; **transformers 5.10.0.dev0** (nightly, HF commit `94246e68`).
- `mindspeed` 0.12.1 (editable `/data/.../MindSpeed-gitcode`), `mindspeed-mm` 0.1 (editable `/data/.../MindSpeed-MM`). + accelerate, einops, torchvision, torchdata.
- **NOT installed (the gap):** vllm/vllm-ascend, sglang, **ray**, verl, megatron-core, mindie, flashinfer, flash-attn, deepep. The entire RL/rollout stack must be installed.
- Network: Tsinghua + Aliyun pip mirrors + pypi reachable → **`vllm-ascend` up to 0.18.0**, **`ray` up to 2.55.1** are pip-installable.

### 1.3 Assets already on the box
| Asset | Path / note |
|---|---|
| **Qwen3.6-35B-A3B (HF)** | `/data/.../models/Qwen/Qwen3.6-35B-A3B` — 26 safetensors shards + config.json |
| **Qwen3.6-35B-A3B-dcp** | torch-DCP (`release/__N_0.distcp` + `latest_checkpointed_iteration.txt`) — **FSDP2 checkpoint, already converted** (by MindSpeed-MM `Qwen35Converter.hf_to_dcp`) |
| **Qwen3-30B-A3B** (FP8/AWQ/bnb) | standard softmax-attn MoE — **non-GDN bootstrap/sanity model for rollout** |
| **GDN AscendC kernels (prebuilt)** | `~/qwen36-test/fla-npu-fla_npu_linux-aarch64.run`; sources `~/flash-linear-attention-npu`, `~/fla_npu_vendor` |
| Docker layered build | `~/rllm-env` (dev-base → dev-framework → dev-sft) |
| MoE test/launch toolkit | `~/qwen36-test/` (mn configs, `launch_2node.sh`, `hccl2node.py`, mfu sweeps) |
| MindSpeed-MM git HEAD | `cd345479` (master) — note the FSDP MindSpeed HEAD is *"fp8_reuse_quantized_weight for VeRL ref model"* → real VeRL RL plumbing exists in MindSpeed |

---

## 2. The model is more exotic than the SFT notes implied

From the **live `config.json`** (`Qwen3_5MoeForConditionalGeneration`, `model_type: qwen3_5_moe`):

- **Multimodal** (has `vision_config`, `image/video_token_id`) — but RL is assumed **text-only** (vision tower dormant). *Confirm if multimodal RL is intended.*
- **Hybrid attention**: `layer_types` = 3× `linear_attention` : 1× `full_attention`, repeating over **40 layers** → 30 GDN-linear + 10 softmax layers (`full_attention_interval=4`). This is the **Qwen3-Next-style** hybrid, **not** pure GDN.
- **MoE**: 256 experts, top-8 routed + **1 shared** (sigmoid-gated), `moe_intermediate_size=512`, hidden 2048, ~3B active/token. 3D-packed expert tensors, grouped-GEMM.
- **MTP head** (`mtp_num_hidden_layers=1`), mrope, `router_aux_loss_coef=0.001`, vocab 248320, max_pos 262144.
- **GDN ("linear_attention")** = recurrent/SSM-style linear attention (`linear_key/value_head_dim`, `linear_conv_kernel_dim=4`, `mamba_ssm_dtype=float32`). This is the part no stock RL/inference stack has for NPU; the box's prebuilt AscendC kernels solve it for **training**.

**RL-relevant consequences**: large-vocab (248320) logits → chunked-loss needed; `clip_grad=0.0` in the SFT configs must be **re-enabled for PPO/GRPO**; the MoE router aux-loss must be reconciled with the RL objective; GDN recurrent state must be handled correctly during autoregressive generation (the inference engine's job).

---

## 3. SLIME architecture (clone = **v0.3.0**, HEAD `a1dddef`, 2026-06-15)

```
train.py / train_async.py
  └─ Ray placement groups (slime/ray/placement_group.py)
       ├─ RayTrainGroup  → MegatronTrainRayActor  ← ONLY training backend in v0.3.0
       │     (compute_log_prob, GRPO/PPO loss, MoE router replay, update_weights→engine)
       └─ RolloutManager → SGLangEngine (Ray actor)  ← ONLY rollout engine
             (sglang HTTP server + sglang-router; weight-update HTTP endpoints)
  Weight sync trainer→rollout: CUDA-IPC (colocate) | NCCL broadcast (disagg) | DISK
```

Key code facts (verified):
- **Training backend = Megatron only.** `--train-backend choices=['megatron']` (`arguments.py:1504`); `actor_group.py:88` hard-wires `actor_impl = MegatronTrainRayActor`. **The FSDP backend that existed in v0.2.2 was removed.** Megatron model built via mbridge / `--spec slime_plugins.models.qwen3_5`, TransformerEngine layer spec, `dist.init_process_group(backend='nccl')`.
- **Rollout engine = SGLang only.** No vLLM anywhere (`grep vllm slime/` = 0 hits). `rollout.py:126 ray.remote(SGLangEngine)`, top-level `import sglang.srt.constants`. Generation logic *is* pluggable via `--rollout-function-path`; external servers via `--rollout-external` — **but both still assume an SGLang-shaped `/server_info` HTTP surface.**
- **Weight-sync transports** (`slime/backends/megatron_utils/update_weight/`):
  - **Colocate → CUDA-IPC** (`torch.cuda.ipc_collect`, `MultiprocessingSerializer`) — **no NPU equivalent, does not port.**
  - **Disaggregated → NCCL broadcast** (`backend='nccl'`) — needs HCCL re-port; the v0.2.2 patch hunks no longer match v0.3.0.
  - **Disk** (`UpdateWeightFromDisk` → `save_hf_model_to_path` → `engine.update_weights_from_disk`) — syncs only via a **GLOO** group, **no CUDA/NCCL/HCCL coupling**. ✅ **The one vendor-neutral transport.**
- **Ray is device-agnostic** — only the resource label (`{GPU:1}`→`{NPU:1}`) and accelerator-id accessor change. `RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES` already present.
- **SLIME already targets this exact model on the Megatron side**: `scripts/models/qwen3.5-35B-A3B.sh` (40 layers, 256 experts, topk 8, shared-expert gate, gated attention, `--qwen-gdn-backend {fla,flashqla}`), `slime_plugins/models/qwen3_5.py` (GatedDeltaNet spec), `megatron_to_hf/qwen3_5.py` (emits correct HF GDN + 256-expert param names), and a `tests/test_qwen3.6_35B_A3B_pd_mooncake.py`.

---

## 4. The CUDA→Ascend coupling inventory (what must be ported)

| Coupling | Where | Severity | Ascend path |
|---|---|---|---|
| NCCL backend | `train_actor.py:61`, `initialize.py:37`, `update_weight_from_distributed.py:311`; default `'nccl'` | **blocker** | `--distributed-backend hccl`; Megatron collectives route via MindSpeed `megatron_adaptor`→HCCL |
| SGLang (CUDA build) + CUDA-IPC serializer | `rollout.py:15`, `sglang_engine.py`, `megatron_utils/sglang.py` | **blocker** | sglang-npu (`sgl-kernel-npu` AscendAttnBackend) **or** vLLM-Ascend; prefer **disk** weight path |
| TransformerEngine (FP8/fused) | `model_provider.py` (`get_gpt_layer_with_transformer_engine_spec`) | high | MindSpeed `megatron_adaptor.repatch()` maps TE→torch_npu fused ops; keep bf16/`--no-fp8` |
| flash-attn / **FlashQLA GDN kernel** | `qwen_gdn_backend.py` (flashqla asserts CUDA SM90) | high | `--qwen-gdn-backend fla` → triton-ascend; **add an `ascendc` backend** bridging to the box's `fla_npu` op |
| `torch.cuda.*` (set_device, ipc_collect, get_device_properties.uuid) | 21 files, esp. `train_actor.py:59`, `update_weight_from_tensor.py:174` | high | `torch.npu.*`; `is_npu()` branches (npu_patch adds them, but only for v0.2.2 files) |
| deep_ep (MoE alltoall) | `megatron_utils/__init__.py` (try/except) | medium | `sgl-kernel-npu` deep_ep build, else MindSpeed alltoall dispatcher |
| torch_memory_saver (offload sleep/wake) | `actor_group.py:62` (LD_PRELOAD `*cu12*.so`) | high | NPU aarch64 wheel; gates `--colocate+--offload`. With 2 TB RAM, offload is attractive but defer until basic loop is green |
| pynvml / nvidia-smi NUMA | `train_actor.py:77` (try/except) | low | degrades gracefully; optionally npu-smi |

**The official `npu_patch` does ~80% of these `is_npu()` branches** — but for the v0.2.2 file layout. Re-deriving it for v0.3.0 is the bulk of the "trainer port" work (§7, Phase 3).

---

## 5. The central decision: training backend (Megatron-native vs FSDP-reuse)

Both are viable; **each has exactly one hard part**, and they sit on opposite sides of the stack.

### Option A — **Megatron-native** (stay on SLIME mainline)
**Reuse**: SLIME's entire RL machinery as-designed — the 672-line `MegatronTrainRayActor` (compute_log_prob, GRPO/PPO loss, ref/old-actor switching, MoE router replay), weight-sync, the `qwen3_5` Megatron spec, the 35B model-args script, even a test for this exact model.
**Build**: the **NPU Megatron stack for this model** — install Megatron-Core + Megatron-Bridge + mbridge on NPU; add an **`ascendc` GDN backend** to `qwen_gdn_backend.py` (bridge to the box's working `fla_npu` op — *"days, not weeks"*); build the **HF→Megatron** weight loader for GDN+256-expert MoE (slime has the *reverse* `megatron_to_hf/qwen3_5.py` as a reference; the forward is unbuilt). **256-expert MoE Megatron training on NPU is entirely unvalidated.** Box has **zero** Megatron installed today.
**Risk profile**: LOW integration risk, **HIGH NPU-kernel/training risk** (unbuilt+unvalidated NPU Megatron GDN+MoE).

### Option B — **FSDP-reuse** (wrap the validated MindSpeed-MM trainer)
**Reuse**: the **already-working** MindSpeed-MM FSDP2 stack for *this exact model* — `modeling_qwen3_5_moe.py` (GDN eager/triton/**ascendc** + 256-expert grouped-GEMM), `ops/gdn`, EP+FSDP2 sharding, DCP get/set_model_state_dict, the on-box DCP checkpoint. The hardest NPU part is **solved and validated** (27B SFT end-to-end; MoE configs "已跑通").
**Build**: a **new SLIME FSDP backend** — re-introduce the `FSDPTrainRayActor` seam (`actor_group.py:88`, deleted in v0.3.0) and implement, against MindSpeed-MM's trainer, the RL contract SLIME's Megatron actor has but the SFT trainer lacks: `compute_log_prob`, **RL loss** (GRPO/PPO clip + KL-to-ref, replacing SFT CE), external-rollout-batch ingestion, in-memory/disk `update_weights` to the engine, sleep/wake offload.
**Risk profile**: LOW NPU-kernel risk (validated), **MEDIUM-HIGH integration risk** (substantial new Python RL actor, and diverges from SLIME mainline → maintenance tax).

### Recommendation
**Defer the irreversible commitment.** Phases 0–2 (§7) are **backend-agnostic** and must happen either way. Make the call at Phase 3 with more information. If forced to pre-commit:
- For **fastest correct first loop** and lowest *kernel* risk → **Option B (FSDP-reuse)**: it builds on the one thing already proven to run this model on NPU.
- For **least divergence from SLIME upstream** and reuse of slime's mature RL actor → **Option A (Megatron)**, accepting the NPU-Megatron-MoE bring-up risk.

> The deciding unknown is *how hard NPU Megatron GDN+MoE turns out to be*. The `ascendc` GDN backend addition is small; the HF→Megatron MoE converter + first validated MoE Megatron step on NPU is the real unknown. If you (the user) have knowledge of MindSpeed-LLM's Megatron GDN+MoE maturity, that should drive the choice.

---

## 6. Rollout engine: **vLLM-Ascend via disk weight-transport** (primary)

| Engine | GDN on NPU | Weight-update API for RL | Verdict |
|---|---|---|---|
| **vLLM-Ascend 0.18** | ✅ **first-party** Qwen3.6-35B-A3B (GDN+MoE) — dedicated tutorial, `fused_recurrent_gated_delta_rule` op | sleep/wake L2 + `collective_rpc reload_weights`; **not a SLIME backend** (needs adapter or the `vime` fork) | **Primary** |
| SGLang-Ascend | ⚠️ launches only with **manual source patches** (issue #10503); not a "verified" GDN backend; NPU-RL weight-sync is roadmap-stage | natively wired into SLIME (the only stock path) | Secondary (low integration / high engine risk) |
| Huawei MindIE | ❓ unverified, likely none | ❌ no per-step weight API | **Drop for RL** |
| MindSpeed-MM FSDP `.generate()` | ✅ same validated GDN code; weight-sync = no-op (co-located) | trivial (trainer == generator) | **Bootstrap/correctness fallback** (slow, no paged-KV) |

**Why disk transport**: SLIME's fast transports (CUDA-IPC colocate; NCCL broadcast) don't port to NPU. `--update-weight-mode full --update-weight-transport disk` writes a full HF checkpoint to shared FS and asks the engine to hot-reload — **no NCCL/IPC/HCCL group**, vendor-neutral, reuses SLIME's `qwen3_5` HF converter. Cost: ~70 GB bf16 per sync (acceptable for bring-up; optimize to delta later).

**Biggest single risk (per adversarial verify): the RL weight-sync across the NPU train↔rollout boundary** — bigger than GDN inference itself (vLLM-Ascend already serves the GDN model). Disk transport is the mitigation that makes the project tractable; the residual work is making vLLM-Ascend answer SLIME's SGLang-shaped `/server_info` + `update_weights_from_disk` discovery (a thin shim, or adopt `vime`).

---

## 7. Recommended phased plan (de-risk order)

> Phases 0–2 are **backend-agnostic** and isolate each unknown. Don't build the trainer port until rollout+sync are proven.

**Phase 0 — Reconcile versions & scaffold (local + read-only on box).**
- Decide **slime v0.3.0 (re-derive port) vs v0.2.2 (matches the existing patch)**. Recommend **v0.3.0** (box HW is fixed/proven; v0.2.2 is older mainline). Confirm what, if anything, slime-related is intended on the box.
- Create the `slime-rl-env/` overlay skeleton (§8).

**Phase 1 — Prove the NPU rollout loop on the *non-GDN* model (decouple "engine works" from "GDN works").**
- `pip install ray==2.55.x vllm-ascend==0.18.0` (verify the wheel builds against **CANN 9.0 / torch_npu 2.10** — real version-skew risk; the published builds target CANN 8.2–8.5 / torch_npu 2.8).
- Serve **Qwen3-30B-A3B** (FP8/AWQ, already on box) on vLLM-Ascend `--device npu`; drive a trivial generate. ✅ proves NPU inference + Ray.

**Phase 2 — Prove GDN inference + disk weight-sync.**
- Serve **Qwen3.6-35B-A3B** (HF shards) on vLLM-Ascend; sanity-check generation vs MindSpeed-MM `.generate()`.
- Stand up SLIME (Ray-only, no trainer yet) and prove `--update-weight-transport disk` against the engine (write HF ckpt → engine reload). Build the vLLM `/server_info` shim if needed.

**Phase 3 — Trainer port (the §5 decision bites here).**
- **Option A**: install Megatron+Bridge+MindSpeed on NPU, re-derive `npu_patch` for v0.3.0, add the `ascendc` GDN backend, build HF→Megatron MoE loader, validate a few MoE training steps.
- **Option B**: re-open the `FSDPTrainRayActor` seam, wrap MindSpeed-MM's trainer, add RL loss/logprob/weight-export.

**Phase 4 — First end-to-end GRPO step** on 35B-A3B (8 cards, EP/TP per config), then correctness (loss/KL sane), then throughput (offload with 2 TB RAM, delta weight-sync, packing).

**Phase 5 — Productionize**: smoke harness, `configs/`, docs, lock the Dockerfile.

---

## 8. Proposed `slime-rl-env/` layout (mirrors `mindspeed_sft_env/`)

```
slime-rl-env/
├── README.md                  # inventory + pinned-sources table + "things that will bite you"
├── SLIME_ASCEND_PORT_ASSESSMENT.md   # ← this file
├── slime/                     # the v0.3.0 checkout (already here; keep .git for exact pins)
├── patches/                   # slime/sglang/megatron/megatron-bridge/mindspeed .patch,
│                              #   RE-VERSIONED for CANN 9.0 / torch_npu 2.10 (from slime/docker/npu_patch/)
├── slime_npu/                 # editable Ascend overlay pkg: the `ascendc` GDN backend bridging
│                              #   qwen_gdn_backend.py → box fla_npu op; rollout/weight-sync glue; qwen3_6 shim
├── rollout_engine/            # vLLM-Ascend (primary) + SGLang/sgl-kernel-npu (secondary) install + pinned wheels
├── docker/                    # Dockerfile (FROM dev-base), entrypoint.sh, requirements.lock.txt, pkgs/, .ssh/
├── configs/
│   ├── megatron/              # GRPO/PPO arg blocks from slime/scripts/{models,run-}qwen3.5-35B-A3B*.sh
│   └── fsdp/                  # if Option B: mn/ YAMLs adapted for RL
├── launch/                    # run_8c.sh, run_2node.sh, trainer_wrap.sh (per-rank TRITON_CACHE), ray_bringup.sh
├── smoke/                     # Ray + 1 engine + minimal GRPO step on the non-GDN 30B model
├── scripts/                   # setup_new_node.sh, bootstrap_venv.sh, apply_patches.sh
├── docs/                      # build-notes.md, slime-rl-tutorial.md, npu-port-notes.md
└── requirements-uv.txt / requirements.lock.txt
```

**Env contract to carry from SFT** (verified): `TASK_QUEUE_ENABLE=0` (mandatory AscendC-GDN NaN fix), per-rank `TRITON_CACHE_DIR=/tmp/tc/rank$RANK`, `LD_LIBRARY_PATH=.../opp/vendors/fla_npu_transformer/op_api/lib`, HF caches on `/tmp`, `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`, HCCL timeouts; install via `uv venv --system-site-packages` + everything `--no-deps` (so transitive resolves can't shadow torch 2.10/torch_npu); `transformers @ 94246e68`; triton-ascend per-machine (never in shared venv); `ASCEND_RT_VISIBLE_DEVICES` + `RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1` for Ray-on-NPU.

---

## 9. Reusable MindSpeed-MM assets (from `~/Research/sft-env`)

| Asset | Reuse for SLIME |
|---|---|
| `mindspeed_mm/fsdp/models/qwen3_5_moe/modeling_qwen3_5_moe.py` | **The only NPU-working Qwen3.5 forward** (GDN + 256-expert MoE). Policy model for Option B; reference for Option A. **(blocker-criticality)** |
| `mindspeed_mm/fsdp/ops/gdn/` + prebuilt `fla_npu` | GDN AscendC/triton kernels — model-defining; both backends need them. |
| `checkpoint/vlm_model/converters/qwen3_5.py` (`Qwen35Converter`) | NPU-validated **HF↔DCP** for this model (produced the on-box `-dcp`). Init/export + reference for the HF tensor layout the engine expects. |
| `checkpoint/common/{hf_to_dcp,merge_dcp_to_hf}.py` + `convert_cli.py` | Memory-bounded (one-shard) streaming converters; `update_safetensors_files` for partial/delta weight export each RL step. |
| `mindspeed_mm/fsdp/{distributed/expert_parallel, optimizer, checkpoint/dcp_checkpointer}.py` | EP+FSDP2 for 256 experts; `get_model_state_dict` = the weight-extraction primitive for an FSDP actor's `update_weights`. |
| `verl_plugin/verl_npu/plugin.py` | **Pattern library** (not importable): TensorDict NPU-sync fix, `npu_grouped_matmul` MoE autograd, vLLM sleep-level, deterministic HCCL env. (Targets verl+vLLM+softmax-MoE, **zero GDN** — patterns only.) |
| `mindspeed_sft_env/` (docker, patches, launch, mn, smoke, docs, FORK.md) | **The overlay template** this whole `slime-rl-env` mirrors. |

---

## 10. Open risks / things to confirm

1. **vLLM-Ascend 0.18 build vs CANN 9.0 / torch_npu 2.10** — published builds target older CANN/torch_npu; verify the wheel installs/serves on the box (Phase 1). *Largest single install unknown.*
2. **slime v0.3.0 vs v0.2.2** — the shipped `npu_patch` doesn't apply to v0.3.0; FSDP backend is gone. Pick a version before writing port code.
3. **Megatron-NPU GDN+MoE (Option A)** — HF→Megatron MoE loader + first validated MoE Megatron step on NPU are unbuilt/unvalidated.
4. **35B-A3B MoE *training* itself is not yet validated** on the box (only 27B-dense SFT is; MoE configs were short "已跑通" feasibility runs at `expert_parallel_size=1`). RL adds onto an not-fully-validated base.
5. **Multimodal scope** — assuming **text-only RL**. Confirm.
6. **RL-loss specifics** — re-enable grad clipping (`clip_grad=0.0` in SFT), reconcile MoE router aux-loss with the policy loss, large-vocab chunked logits.
7. **`sgl-kernel-npu` for CANN 9.0 / torch 2.10** — only needed if the SGLang secondary path is pursued; published wheel is CANN 8.5 / torch 2.8.

---

*Investigation artifacts*: 6-agent workflow (625k tokens, 181 tool calls) over the SLIME v0.3.0 clone + MindSpeed-MM + `mindspeed_sft_env`; live `ssh npu` probes; web verification of vLLM-Ascend / SGLang-NPU Qwen3.5 support. All code claims cite `path:line` in the agent outputs.
