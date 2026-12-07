"""Measure synthetic end-to-end inference on the selected checkpoint."""
import argparse
import json
import ctypes
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code/C2R_Consensus_FIS_Minimal"))
import torch
from consensus_config import CFG
from c2r_data import C2RVolumeDataset
from c2r_infer import _predict_volume_graph, load_inference_model


def peak_working_set():
    if sys.platform != "win32":
        return None
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in
            ("peak", "working", "quota_peak_paged", "quota_paged", "quota_peak_nonpaged",
             "quota_nonpaged", "pagefile", "peak_pagefile")
        ]

    counters = Counters()
    counters.size = ctypes.sizeof(counters)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    method = kernel.K32GetProcessMemoryInfo
    method.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    method.restype = wintypes.BOOL
    if not method(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.size):
        raise ctypes.WinError(ctypes.get_last_error())
    return counters.peak

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    config = CFG.with_updates(inference_pca_merge_max_normal_angle_degrees=15.,
                              inference_pca_merge_max_centroid_normal_projection=4.)
    model = load_inference_model(args.checkpoint, device, config)
    dataset = C2RVolumeDataset("val", config)
    sync = torch.cuda.synchronize if device.type == "cuda" else lambda: None
    with torch.inference_mode():
        _predict_volume_graph(model, dataset[0]["binary"], device, config)
        sync()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        timings = []
        for i in range(1, len(dataset) + 1):
            sample = dataset[i - 1]
            sync()
            start = time.perf_counter()
            _predict_volume_graph(model, sample["binary"], device, config)
            sync()
            timings.append(dict(sample_id=sample["sample_id"], seconds=time.perf_counter()-start))
            print(f"{i}/{len(dataset)} {sample['sample_id']}", flush=True)
    result = dict(device=str(device), cpu_threads=args.threads, checkpoint=str(args.checkpoint),
                  mean_seconds=statistics.mean(item["seconds"] for item in timings),
                  per_volume=timings, host_peak_working_set_bytes=peak_working_set(),
                  gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None,
                  gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type=="cuda" else None)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

