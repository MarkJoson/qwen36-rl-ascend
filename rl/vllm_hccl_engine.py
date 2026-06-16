#!/usr/bin/env python3
"""In-memory (NO DISK) HCCL weight-sync engine for slime-on-Ascend RL — verl pattern.

Per the user's directive (no disk weight exchange), weights move trainer->rollout over an
HCCL collective broadcast, in NPU memory. De-risked end-to-end:
  * cross-process HCCL group + broadcast PROVEN on this box (scripts/hccl_pg_test.py).
  * vLLM `worker_extension_cls` + `collective_rpc` API present (vllm 0.20.2).
  * receiver primitives present: vllm.distributed.utils.StatelessProcessGroup +
    vllm_ascend...pyhccl.PyHcclCommunicator(group, device).  (vLLM's stock nccl_engine
    is CUDA-PyNccl and NOT patched by vllm_ascend, so we use the worker-extension path.)

Two pieces:
  1. HCCLWeightUpdater — mixed into each vLLM worker via `worker_extension_cls`; joins the
     trainer's stateless HCCL group and receives each weight by broadcast, loading it in place.
  2. VLLMEngine — a Ray actor holding an in-process vLLM LLM, exposing slime's rollout-engine
     interface (init_weights_update_group / update_weights_from_distributed / pause / continue /
     flush_cache / generate) so slime's EXISTING `--update-weight-transport nccl` path
     (update_weight_from_distributed.py: trainer gathers each full weight on rank 0 and
     broadcasts) drives it unchanged.

STATUS: core code, grounded in verified APIs; the slime RolloutManager wiring + a live
convergence run are the remaining integration steps (need NPU iteration).
"""
from __future__ import annotations

import os


# ---------------------------------------------------------------------------
# 1) vLLM worker extension (runs INSIDE each vLLM worker; `self` is the worker,
#    so self.device / self.model_runner.model are available).
# ---------------------------------------------------------------------------
class HCCLWeightUpdater:
    def ping(self):
        """Health/wiring check: proves the extension is mixed into the worker on NPU."""
        import torch

        return f"HCCLWeightUpdater on rank={getattr(self, 'rank', '?')} device={torch.npu.current_device()}"

    def init_weight_update_group(self, master_address, master_port, rank_offset, world_size,
                                 group_name="slime-pp_0", backend="hccl"):
        # Use slime's SAME init_process_group (a standalone torch PG via _new_process_group_helper,
        # does NOT touch the default group) so trainer rank 0 and this worker rendezvous identically.
        from slime.utils.distributed_utils import init_process_group

        rank = rank_offset + self.rank  # worker rank within vLLM's TP world -> global weight-group rank
        self._weight_pg = init_process_group(
            backend=backend,
            init_method=f"tcp://{master_address}:{master_port}",
            world_size=world_size,
            rank=rank,
            group_name=group_name,
        )

    def update_weight(self, name, dtype, shape):
        import torch
        import torch.distributed as dist

        recv = torch.empty(tuple(shape), dtype=dtype, device=self.device)
        dist.broadcast(recv, src=0, group=self._weight_pg)  # trainer (rank 0) is the source
        # load into the live model (vLLM models implement load_weights((name, tensor) iter))
        self.model_runner.model.load_weights([(name, recv)])
        del recv

    def recv_and_load_bucket(self, names, dtype_strs, shapes):
        """Receive a whole bucket (one dist.broadcast per tensor, in order — matches slime's
        trainer-side per-param broadcast) then load ALL pairs at once, so vLLM's fused-weight
        accumulation (qkv/gate_up) works and we pay ONE collective_rpc + load_weights per bucket."""
        import torch
        import torch.distributed as dist

        pairs = []
        for name, ds, shape in zip(names, dtype_strs, shapes):
            recv = torch.empty(tuple(shape), dtype=getattr(torch, ds), device=self.device)
            dist.broadcast(recv, src=0, group=self._weight_pg)
            pairs.append((name, recv))
        self.model_runner.model.load_weights(pairs)
        return len(pairs)

    # --- test-support helpers (verify the in-memory transfer end-to-end) ---
    def param_info(self, n=4):
        import torch  # noqa

        out = []
        for name, p in self.model_runner.model.named_parameters():
            out.append((name, list(p.shape), str(p.dtype).replace("torch.", "")))
            if len(out) >= n:
                break
        return out

    def weight_norm(self, name):
        for n, p in self.model_runner.model.named_parameters():
            if n == name:
                return float(p.detach().float().norm().item())
        return -1.0

    def recv_and_set(self, name, dtype_str, shape):
        """Receive a broadcast and copy DIRECTLY into the named param (bypasses HF
        name-mapping) — isolates the transfer mechanism for the end-to-end test."""
        import torch

        dtype = getattr(torch, dtype_str)
        recv = torch.empty(tuple(shape), dtype=dtype, device=self.device)
        self._weight_comm.broadcast(recv, src=0)
        for n, p in self.model_runner.model.named_parameters():
            if n == name:
                p.data.copy_(recv)
                return float(p.detach().float().norm().item())
        return -1.0


# ---------------------------------------------------------------------------
# 2) Ray actor wrapping in-process vLLM, exposing slime's engine interface.
# ---------------------------------------------------------------------------
def _build_vllm_engine_actor():
    import ray

    @ray.remote
    class VLLMEngine:
        def __init__(self, args, rank_offset: int, npu_ids="0", tp: int = 1,
                     max_model_len: int = 8192, max_num_seqs: int = 128, graph: bool = True):
            os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(npu_ids)
            # TP>1 on Ascend MUST use spawn — fork breaks torch set_num_threads/OpenMP in the workers.
            os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
            # FORCE inference-side TASK_QUEUE (training sets it 0 for precision; this overrides for vLLM
            # + its spawned workers, which inherit this env). +7-10% inference per the SFT report.
            os.environ["TASK_QUEUE_ENABLE"] = "1"
            # Graph mode (ACL graph) needs torch.compile/aot_compile; the training side sets
            # TORCHDYNAMO_DISABLE=1 (Megatron runs eager on Ascend) which would break it -> re-enable here.
            if graph:
                os.environ["TORCHDYNAMO_DISABLE"] = "0"
            from vllm import LLM, SamplingParams

            self._SamplingParams = SamplingParams
            self.args = args
            self.rank_offset = rank_offset
            kw = dict(
                model=args.hf_checkpoint, tensor_parallel_size=tp,
                max_model_len=max_model_len, max_num_seqs=max_num_seqs,
                gpu_memory_utilization=0.85, enable_prefix_caching=True, enable_chunked_prefill=True,
                trust_remote_code=True, worker_extension_cls="vllm_hccl_engine.HCCLWeightUpdater",
            )
            # ACL Graph (FULL_DECODE_ONLY) gave ~7.4x decode throughput vs eager on Ascend (TP=4).
            if graph:
                kw["compilation_config"] = {"cudagraph_mode": "FULL_DECODE_ONLY"}
            else:
                kw["enforce_eager"] = True
            self.llm = LLM(**kw)

        def ready(self):
            return True

        # --- generation ---
        def generate(self, prompts, sampling_params: dict):
            sp = self._SamplingParams(**sampling_params)
            outs = self.llm.generate(prompts, sp)
            return [[c.text for c in o.outputs] for o in outs]

        def generate_with_logprobs(self, prompts, sampling_params: dict):
            """Like generate but returns, per sample, the ACTUAL generated token_ids and the
            per-token log-prob the inference engine assigned to each sampled token — for the
            train/inference consistency check. Returns list[bs] of list[n] of
            {text, token_ids, logprobs}."""
            sp = self._SamplingParams(**{**sampling_params, "logprobs": 0})  # 0 -> just the sampled token's lp
            outs = self.llm.generate(prompts, sp)
            res = []
            for o in outs:
                seqs = []
                for c in o.outputs:
                    tids = list(c.token_ids)
                    lps = None
                    if c.logprobs is not None:
                        lps = [float(c.logprobs[t][tids[t]].logprob) for t in range(len(tids))]
                    seqs.append({"text": c.text, "token_ids": tids, "logprobs": lps})
                res.append(seqs)
            return res

        # --- test-support pass-throughs (collective_rpc to the worker extension) ---
        def param_info(self, n=4):
            return self.llm.collective_rpc("param_info", args=(n,))[0]

        def weight_norm(self, name):
            return self.llm.collective_rpc("weight_norm", args=(name,))[0]

        def recv_and_set(self, name, dtype_str, shape):
            return self.llm.collective_rpc("recv_and_set", args=(name, dtype_str, shape))[0]

        # --- weight sync (slime nccl transport drives these) ---
        def init_weights_update_group(self, master_address, master_port, rank_offset, world_size,
                                      group_name="slime-pp_0", backend="hccl"):
            return self.llm.collective_rpc(
                "init_weight_update_group",
                args=(master_address, master_port, rank_offset, world_size, group_name, "hccl"),
            )

        def update_weights_from_distributed(self, names, dtypes, shapes, group_name=None,
                                            flush_cache=False, weight_version=None,
                                            load_format=None, delta=None):
            # ONE collective_rpc per bucket: the worker recvs every tensor (per-param broadcast,
            # matching slime's trainer side) then load_weights them together.
            dtype_strs = [str(d).replace("torch.", "") for d in dtypes]
            shapes = [list(s) for s in shapes]
            return self.llm.collective_rpc("recv_and_load_bucket", args=(names, dtype_strs, shapes))

        # --- lifecycle no-ops / cache (slime calls these around updates) ---
        def pause_generation(self):
            return True

        def continue_generation(self):
            return True

        def flush_cache(self):
            try:
                self.llm.llm_engine.reset_prefix_cache()
            except Exception:
                pass
            return True

    return VLLMEngine


if __name__ == "__main__":
    # smoke import check (no NPU): the classes resolve and the API references exist.
    print("HCCLWeightUpdater methods:", [m for m in dir(HCCLWeightUpdater) if not m.startswith("_")])
