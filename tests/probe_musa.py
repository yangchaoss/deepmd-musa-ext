# SPDX-License-Identifier: LGPL-3.0-or-later
"""Execute only on an idle MUSA device, against the installed wheel."""

import importlib.metadata
import json
import statistics
import sys
import time
import types


def discover(expected):
    entries = importlib.metadata.entry_points(group="deepmd.pt_expt")
    ep = [e for e in entries if e.name == "musa"]
    assert len(ep) == int(expected), ep
    if expected:
        calls = []
        for name in ["deepmd", "deepmd.pt_expt", "deepmd.pt_expt.utils", "deepmd.pt_expt.accelerator"]:
            sys.modules[name] = types.ModuleType(name)
        sys.modules[name].register_provider = lambda *args, **kw: calls.append((args, kw))
        ep[0].load()
        assert len(calls) == 1
        assert calls[0][0][:2] == ("device", "musa")
        provider = calls[0][0][2]()
    loaded = sorted({"torch", "torch_musa", "triton"}.intersection(sys.modules))
    assert not loaded, loaded
    print(json.dumps(dict(installed=expected, eager_modules=loaded)), flush=True)
    if expected:
        return provider


def probe(provider):
    device = provider.resolve_device(0)
    import torch

    from deepmd_musa_ext.runtime.workspace import get_workspace

    musa = torch.musa
    assert str(device) == "musa:0"
    assert torch._C._dispatch_key_for_device("musa") == "PrivateUse1"
    assert torch._C._dispatch_has_kernel_for_dispatch_key("aten::mm", "PrivateUse1")
    try:
        provider.resolve_device(musa.device_count())
    except RuntimeError:
        pass
    else:
        raise AssertionError("Invalid rank was accepted")
    memory = provider.memory_info(device)
    assert memory and memory[0] > (1 << 30)
    size = 2 << 20
    pool = provider.get_workspace(device, budget_bytes=4 * size)
    assert get_workspace("musa:0") is pool
    assert provider.get_workspace(device) is pool
    assert pool.reserve("graph", size)
    assert not pool.reserve("oversize", 4 * size)
    streams = [provider.new_stream(device) for _ in range(2)]
    pointers, results = [], []
    for i, stream in enumerate(streams):
        with provider.stream(stream), pool.acquire(("test", 0), size, stream=stream) as x:
            assert x is not None
            pointers.append(x.data_ptr())
            x.fill_(i + 1)
            results.append(x.clone())
            event = provider.new_event()
            event.record(stream)
        provider.current_stream(device).wait_event(event)
    assert len(set(pointers)) == 2
    for i, result in enumerate(results):
        assert torch.all(result == (i + 1)).item()
    pool.release("graph")
    pool.clear()
    assert pool.stats()["bytes"] == 0

    def run(arm, n):
        musa.synchronize()
        start = time.perf_counter()
        for _ in range(n):
            if arm == "A":
                storage = torch.empty(size, dtype=torch.uint8, device=device)
                storage.fill_(17)
            else:
                with pool.acquire("bench", size) as storage:
                    assert storage is not None
                    storage.fill_(17)
        musa.synchronize()
        latency = (time.perf_counter() - start) / n * 1e6
        assert torch.all(storage == 17).item()
        return latency

    for key in "AB":
        run(key, 24)
    arms = [(key, run(key, 512)) for key in "ABBA" * 3]
    med = {k: statistics.median(t for a, t in arms if a == k) for k in "AB"}
    result = dict(
        torch=torch.__version__, device=str(device), gpu=musa.get_device_name(0),
        dispatch=torch._C._dispatch_key_for_device("musa"),
        free_total=memory, distinct_streams=len(set(pointers)), reuse=pool.stats(),
        bytes_per_call=size, iterations=512, warmup=24, arms_us=arms, median_us=med,
        native_over_managed=med["A"]/med["B"],
    )
    assert result["reuse"]["hits"] >= 512 * 6
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    installed = "--absent" not in sys.argv
    provider = discover(installed)
    if installed:
        probe(provider)
