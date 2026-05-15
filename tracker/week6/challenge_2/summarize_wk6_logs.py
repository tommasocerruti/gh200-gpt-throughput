#!/usr/bin/env python3

import argparse
import csv
import glob
import pathlib
import re
import statistics
import sys


ITER_RE = re.compile(
    r"iteration\s+(\d+)/\s*(\d+).*?elapsed time per iteration \(ms\): ([0-9.]+).*?"
    r"throughput per GPU \(TFLOP/s/GPU\): ([0-9.]+).*?tokens/sec/GPU: (\d+)"
)
MEMORY_RE = re.compile(
    r"memory \(MB\).*?allocated: ([0-9.]+).*?max allocated: ([0-9.]+).*?"
    r"reserved: ([0-9.]+).*?max reserved: ([0-9.]+)"
)
VALID_BACKENDS = {
    "auto",
    "flash",
    "fused",
    "unfused",
    "local",
    "AttnBackend.auto",
    "AttnBackend.flash",
    "AttnBackend.fused",
    "AttnBackend.unfused",
    "AttnBackend.local",
}
OOM_PATTERNS = (
    "out of memory",
    "OutOfMemoryError",
    "CUDA error: out of memory",
    "torch.OutOfMemoryError",
)


def extract_int(text: str, pattern: str):
    match = re.search(pattern, text, re.MULTILINE)
    return int(match.group(1)) if match else None


def extract_float(text: str, pattern: str):
    match = re.search(pattern, text, re.MULTILINE)
    return float(match.group(1)) if match else None


def extract_str(text: str, pattern: str):
    match = re.search(pattern, text, re.MULTILINE)
    return match.group(1).strip() if match else None


def percentile(values, p):
    if not values:
        return ""
    if len(values) == 1:
        return float(values[0])
    ordered = sorted(values)
    idx = (len(ordered) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def parse_run_name(path: pathlib.Path):
    match = re.search(r"(.+)-(\d+)\.log$", path.name)
    if match:
        return match.group(1), match.group(2)
    return path.stem, ""


def classify_status(text, iterations):
    if "[after training is done]" in text:
        return "completed"
    if any(pattern in text for pattern in OOM_PATTERNS):
        return "oom"
    if iterations:
        return "partial"
    return "failed"


def summarize_log(path: pathlib.Path, warmup_start_iteration: int):
    text = path.read_text(errors="replace")
    iterations = [
        {
            "iteration": int(match.group(1)),
            "train_iters": int(match.group(2)),
            "elapsed_ms": float(match.group(3)),
            "throughput_tflops_per_gpu": float(match.group(4)),
            "tokens_per_sec_per_gpu": int(match.group(5)),
        }
        for match in ITER_RE.finditer(text)
    ]
    steady = [
        row["tokens_per_sec_per_gpu"]
        for row in iterations
        if row["iteration"] >= warmup_start_iteration
    ]

    run_name, job_id = parse_run_name(path)
    attention_backend = extract_str(
        text, r"attention_backend\s+\.+\s+([A-Za-z0-9_.]+)"
    )
    if attention_backend not in VALID_BACKENDS:
        attention_backend = extract_str(text, r"--attention-backend\s+([A-Za-z0-9_]+)")

    memory_rows = [tuple(float(value) for value in match.groups()) for match in MEMORY_RE.finditer(text)]
    max_allocated_mb = max((row[1] for row in memory_rows), default="")
    max_reserved_mb = max((row[3] for row in memory_rows), default="")

    row = {
        "log_path": str(path),
        "run_name": run_name,
        "job_id": job_id,
        "status": classify_status(text, iterations),
        "run_variant": extract_str(text, r"^RUN_VARIANT:\s+([A-Za-z0-9_.-]+)") or "",
        "attention_backend": attention_backend or "",
        "seq_length": extract_int(text, r"^[^\n]*\bseq_length\s+\.+\s+(\d+)") or "",
        "micro_batch_size": extract_int(text, r"^[^\n]*\bmicro_batch_size\s+\.+\s+(\d+)") or "",
        "global_batch_size": extract_int(text, r"^[^\n]*\bglobal_batch_size\s+\.+\s+(\d+)") or "",
        "tensor_model_parallel_size": extract_int(text, r"^[^\n]*\btensor_model_parallel_size\s+\.+\s+(\d+)") or "",
        "pipeline_model_parallel_size": extract_int(text, r"^[^\n]*\bpipeline_model_parallel_size\s+\.+\s+(\d+)") or "",
        "num_layers": extract_int(text, r"^[^\n]*\bnum_layers\s+\.+\s+(\d+)")
        or extract_int(text, r"^[^\n]*\bencoder_num_layers\s+\.+\s+(\d+)")
        or "",
        "hidden_size": extract_int(text, r"^[^\n]*\bhidden_size\s+\.+\s+(\d+)") or "",
        "num_attention_heads": extract_int(text, r"^[^\n]*\bnum_attention_heads\s+\.+\s+(\d+)") or "",
        "num_query_groups": extract_int(text, r"^[^\n]*\bnum_query_groups\s+\.+\s+(\d+)") or "",
        "use_pytorch_profiler": extract_str(text, r"^[^\n]*\buse_pytorch_profiler\s+\.+\s+([A-Za-z]+)") or "",
        "cuda_graph_impl": extract_str(text, r"^[^\n]*\bcuda_graph_impl\s+\.+\s+([A-Za-z_]+)") or "",
        "cuda_graph_scope": extract_str(text, r"^[^\n]*\bcuda_graph_scope\s+\.+\s+(.+?)\s*$") or "",
        "overlap_grad_reduce": extract_str(text, r"^[^\n]*\boverlap_grad_reduce\s+\.+\s+([A-Za-z]+)") or "",
        "overlap_param_gather": extract_str(text, r"^[^\n]*\boverlap_param_gather\s+\.+\s+([A-Za-z]+)") or "",
        "use_distributed_optimizer": extract_str(text, r"^[^\n]*\buse_distributed_optimizer\s+\.+\s+([A-Za-z]+)") or "",
        "warmup_start_iteration": warmup_start_iteration,
        "iterations_total": len(iterations),
        "iterations_steady": len(steady),
        "tokens_per_sec_per_gpu_mean": round(statistics.mean(steady), 2) if steady else "",
        "tokens_per_sec_per_gpu_median": round(statistics.median(steady), 2) if steady else "",
        "tokens_per_sec_per_gpu_min": min(steady) if steady else "",
        "tokens_per_sec_per_gpu_max": max(steady) if steady else "",
        "tokens_per_sec_per_gpu_p10": round(percentile(steady, 0.10), 2) if steady else "",
        "tokens_per_sec_per_gpu_p90": round(percentile(steady, 0.90), 2) if steady else "",
        "peak_max_allocated_mb": round(max_allocated_mb, 2) if max_allocated_mb != "" else "",
        "peak_max_reserved_mb": round(max_reserved_mb, 2) if max_reserved_mb != "" else "",
    }
    return row


def expand_paths(patterns):
    paths = []
    for pattern in patterns:
        matches = sorted(glob.glob(str(pathlib.Path(pattern).expanduser()), recursive=True))
        if matches:
            paths.extend(pathlib.Path(match) for match in matches)
            continue
        candidate = pathlib.Path(pattern).expanduser()
        if candidate.exists():
            paths.append(candidate)
            continue
        raise FileNotFoundError(pattern)
    return sorted(dict.fromkeys(paths))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", help="Log paths or glob patterns")
    parser.add_argument(
        "--warmup-start-iteration",
        type=int,
        default=15,
        help="First iteration included in steady-state summary",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=pathlib.Path("wk6_tp4_search_summary.csv"),
        help="CSV output path",
    )
    args = parser.parse_args()

    rows = [summarize_log(path, args.warmup_start_iteration) for path in expand_paths(args.paths)]
    fieldnames = list(rows[0].keys()) if rows else []

    if args.output == pathlib.Path("-"):
        writer = csv.DictWriter(sys.stdout, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
