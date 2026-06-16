#!/usr/bin/env python3
"""Smoke + throughput test for the rollout vLLM config: worker_extension_cls (HCCL weight sync)
+ optional ACL graph mode + TP, measuring decode tok/s. NOTE: LLM() is under __main__ because
spawn-based multiproc (needed for TP>1 on Ascend) re-imports this module in each worker.

  ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 SMOKE_TP=4 SMOKE_GRAPH=1 VLLM_WORKER_MULTIPROC_METHOD=spawn python3 vllm_ext_smoke.py
"""
import os
import time


def main():
    from vllm import LLM, SamplingParams

    MODEL = os.environ.get("RL_BASE_HF", "/data/home/3120235672/models/Qwen/Qwen3-8B")
    TP = int(os.environ.get("SMOKE_TP", "1"))
    GRAPH = os.environ.get("SMOKE_GRAPH", "0") == "1"

    kw = dict(
        model=MODEL, tensor_parallel_size=TP,
        max_model_len=int(os.environ.get("SMOKE_MAXLEN", "8192")),
        gpu_memory_utilization=0.85, enable_prefix_caching=True, enable_chunked_prefill=True,
        trust_remote_code=True, worker_extension_cls="vllm_hccl_engine.HCCLWeightUpdater",
    )
    if GRAPH:
        kw["compilation_config"] = {"cudagraph_mode": "FULL_DECODE_ONLY"}
    else:
        kw["enforce_eager"] = True

    print("CONFIG:", {k: v for k, v in kw.items() if k != "model"}, flush=True)
    llm = LLM(**kw)
    print("PING:", llm.collective_rpc("ping"), flush=True)

    prompts = ["Solve: what is 17*23? Reason briefly then answer."] * 64
    t = time.time()
    out = llm.generate(prompts, SamplingParams(max_tokens=256, temperature=0.8))
    dt = time.time() - t
    toks = sum(len(o.outputs[0].token_ids) for o in out)
    print(f"THROUGHPUT: {toks} tok in {dt:.1f}s = {toks / dt:.0f} tok/s  (TP={TP} graph={GRAPH})", flush=True)
    print("SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()
