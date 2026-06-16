#!/usr/bin/env python3
"""De-risk the in-memory HCCL weight-sync (no disk): can TWO INDEPENDENT processes
(separate interpreters, like the Megatron trainer + the vLLM server) form an HCCL
process group via a shared TCP store and broadcast a tensor NPU->NPU? This is the
exact primitive verl's Ascend+vLLM weight sync relies on. If this works, the whole
worker-extension weight-sync design is unblocked.

Run as two processes (see run_hccl_pg_test.sh): rank 0 on one NPU, rank 1 on another.
Rank 0 broadcasts [0..7]; rank 1 starts with [N..] and must end up with [0..7].
"""
import datetime
import os

import torch
import torch_npu  # noqa: F401  (registers the npu backend / hccl)
import torch.distributed as dist


def main():
    rank = int(os.environ["TEST_RANK"])
    dev = int(os.environ["TEST_DEV"])
    world = int(os.environ.get("TEST_WORLD", "2"))
    port = int(os.environ.get("TEST_PORT", "29577"))

    torch.npu.set_device(dev)
    store = dist.TCPStore("127.0.0.1", port, world_size=world,
                          is_master=(rank == 0),
                          timeout=datetime.timedelta(seconds=120))
    dist.init_process_group(backend="hccl", store=store, rank=rank, world_size=world)
    print(f"[rank{rank} dev{dev}] process group up (backend=hccl, world={world})", flush=True)

    t = torch.arange(8, dtype=torch.float32, device=f"npu:{dev}") * (rank + 1)
    print(f"[rank{rank} dev{dev}] before broadcast: {t.cpu().tolist()}", flush=True)
    dist.broadcast(t, src=0)
    torch.npu.synchronize()
    got = t.cpu().tolist()
    ok = got == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    print(f"[rank{rank} dev{dev}] after broadcast:  {got}  BCAST_OK={ok}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
