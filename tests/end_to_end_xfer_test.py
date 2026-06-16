#!/usr/bin/env python3
"""End-to-end in-memory weight transfer: mock trainer (rank 0, NPU 6) broadcasts ZEROS for a
real vLLM param over an HCCL stateless group; the VLLMEngine worker (rank 1, NPU 7) receives
and copies it in. Verifies the param's norm: nonzero -> 0.0. Proves the trainer->vLLM in-memory
weight push (the heart of the no-disk weight-sync) works on Ascend, via the SAME
StatelessProcessGroup + PyHcclCommunicator path the real engine uses.
"""
import os

import ray

from vllm_hccl_engine import _build_vllm_engine_actor

VLLMEngine = _build_vllm_engine_actor()


@ray.remote
class TrainerMock:
    def __init__(self, npu_id):
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(npu_id)
        import torch
        import torch_npu  # noqa: F401
        torch.npu.set_device(0)
        self._dev = 0

    def init_group(self, host, port, rank, world):
        from vllm.distributed.utils import StatelessProcessGroup
        from vllm_ascend.distributed.device_communicators.pyhccl import PyHcclCommunicator
        pg = StatelessProcessGroup.create(host=host, port=int(port), rank=rank, world_size=world)
        self._comm = PyHcclCommunicator(pg, device=self._dev)
        return True

    def broadcast_zeros(self, dtype_str, shape):
        import torch
        t = torch.zeros(tuple(shape), dtype=getattr(torch, dtype_str), device=f"npu:{self._dev}")
        self._comm.broadcast(t, src=0)
        return True


def main():
    ray.init()
    args = type("A", (), {"hf_checkpoint": os.environ["RL_BASE_HF"]})()
    vllm = VLLMEngine.remote(args, rank_offset=1, npu_id=7)
    trainer = TrainerMock.remote(6)
    ray.get(vllm.ready.remote())

    info = ray.get(vllm.param_info.remote(6))
    name, shape, dtype_str = info[0]
    print("TARGET:", name, shape, dtype_str, flush=True)
    print("NORM_BEFORE:", ray.get(vllm.weight_norm.remote(name)), flush=True)

    HOST, PORT = "127.0.0.1", 29611
    ray.get([vllm.init_weights_update_group.remote(HOST, PORT, 1, 2),
             trainer.init_group.remote(HOST, PORT, 0, 2)])
    print("GROUP_FORMED", flush=True)

    g1 = vllm.recv_and_set.remote(name, dtype_str, shape)
    g2 = trainer.broadcast_zeros.remote(dtype_str, shape)
    norm_after = ray.get(g1)
    ray.get(g2)
    print("NORM_AFTER:", norm_after, flush=True)
    print("XFER_OK" if norm_after == 0.0 else "XFER_FAIL", flush=True)


if __name__ == "__main__":
    main()
