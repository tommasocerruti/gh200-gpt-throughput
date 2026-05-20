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
FAILURE_PATTERNS = (
    "Traceback (most recent call last)",
    "RuntimeError:",
    "AssertionError:",
    "Megatron patches could not be applied cleanly",
    "FAILED",
    "failed",
    "CANCELLED",
    "cancelled",
)
DEFAULT_BASELINE_TOKENS_PER_SEC_PER_GPU = 7443.03

FIELDNAMES = [
    "log_path",
    "run_name",
    "job_id",
    "status",
    "run_variant",
    "attention_backend",
    "seq_length",
    "micro_batch_size",
    "global_batch_size",
    "tensor_model_parallel_size",
    "pipeline_model_parallel_size",
    "num_layers",
    "hidden_size",
    "num_attention_heads",
    "num_query_groups",
    "use_pytorch_profiler",
    "cuda_graph_impl",
    "cuda_graph_scope",
    "overlap_grad_reduce",
    "overlap_param_gather",
    "use_distributed_optimizer",
    "warmup_start_iteration",
    "iterations_total",
    "iterations_steady",
    "tokens_per_sec_per_gpu_mean",
    "tokens_per_sec_per_gpu_median",
    "tokens_per_sec_per_gpu_min",
    "tokens_per_sec_per_gpu_max",
    "tokens_per_sec_per_gpu_p10",
    "tokens_per_sec_per_gpu_p90",
    "peak_max_allocated_mb",
    "peak_max_reserved_mb",
    "nodes",
    "world_size",
    "TP",
    "PP",
    "DP",
    "mbs",
    "gbs",
    "pipeline_microbatches",
    "total_tokens_per_sec_mean",
    "baseline_tokens_per_sec_per_gpu",
    "scaling_efficiency",
]


def extract_int(text: str, pattern: str):
    match = re.search(pattern, text, re.MULTILINE)
    return int(match.group(1)) if match else None


def extract_float(text: str, pattern: str):
    match = re.search(pattern, text, re.MULTILINE)
    return float(match.group(1)) if match else None


def extract_str(text: str, pattern: str):
    match = re.search(pattern, text, re.MULTILINE)
    return match.group(1).strip() if match else None


def first_present(*values):
    for value in values:
        if value is not None and value != "":
            return value
    return None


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
    if any(pattern in text for pattern in FAILURE_PATTERNS):
        return "failed"
    return "failed"


def parse_attention_backend(text):
    attention_backend = extract_str(
        text, r"attention_backend\s+\.+\s+([A-Za-z0-9_.]+)"
    )
    if attention_backend not in VALID_BACKENDS:
        attention_backend = extract_str(text, r"--attention-backend\s+([A-Za-z0-9_]+)")
    return attention_backend or ""


def parse_parallel_metadata(text):
    nodes = first_present(
        extract_int(text, r"^RUN_NNODES:\s+(\d+)"),
        extract_int(text, r"--nnodes\s+(\d+)"),
    )
    nproc_per_node = first_present(
        extract_int(text, r"--nproc-per-node\s+(\d+)"),
        extract_int(text, r"--nproc_per_node\s+(\d+)"),
        4 if nodes else None,
    )
    world_size = first_present(
        extract_int(text, r"^RUN_WORLD_SIZE:\s+(\d+)"),
        nodes * nproc_per_node if nodes and nproc_per_node else None,
    )
    tp = first_present(
        extract_int(text, r"^RUN_TP:\s+(\d+)"),
        extract_int(text, r"^[^\n]*\btensor_model_parallel_size\s+\.+\s+(\d+)"),
        extract_int(text, r"--tensor-model-parallel-size\s+(\d+)"),
    )
    pp = first_present(
        extract_int(text, r"^RUN_PP:\s+(\d+)"),
        extract_int(text, r"^[^\n]*\bpipeline_model_parallel_size\s+\.+\s+(\d+)"),
        extract_int(text, r"--pipeline-model-parallel-size\s+(\d+)"),
    )
    dp = first_present(
        extract_int(text, r"^RUN_DP:\s+(\d+)"),
        world_size // (tp * pp) if world_size and tp and pp and world_size % (tp * pp) == 0 else None,
    )
    mbs = first_present(
        extract_int(text, r"^RUN_MBS:\s+(\d+)"),
        extract_int(text, r"^[^\n]*\bmicro_batch_size\s+\.+\s+(\d+)"),
        extract_int(text, r"--micro-batch-size\s+(\d+)"),
    )
    gbs = first_present(
        extract_int(text, r"^RUN_GBS:\s+(\d+)"),
        extract_int(text, r"^[^\n]*\bglobal_batch_size\s+\.+\s+(\d+)"),
        extract_int(text, r"--global-batch-size\s+(\d+)"),
    )
    pipeline_microbatches = first_present(
        extract_int(text, r"^RUN_PIPELINE_MICROBATCHES:\s+(\d+)"),
        gbs // (mbs * dp) if gbs and mbs and dp and gbs % (mbs * dp) == 0 else None,
    )
    return {
        "nodes": nodes or "",
        "world_size": world_size or "",
        "TP": tp or "",
        "PP": pp or "",
        "DP": dp or "",
        "mbs": mbs or "",
        "gbs": gbs or "",
        "pipeline_microbatches": pipeline_microbatches or "",
    }


def summarize_log(path: pathlib.Path, warmup_start_iteration: int, baseline_tokens_per_sec_per_gpu: float):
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
    memory_rows = [tuple(float(value) for value in match.groups()) for match in MEMORY_RE.finditer(text)]
    max_allocated_mb = max((row[1] for row in memory_rows), default="")
    max_reserved_mb = max((row[3] for row in memory_rows), default="")

    parallel = parse_parallel_metadata(text)
    tokens_per_sec_per_gpu_mean = round(statistics.mean(steady), 2) if steady else ""
    world_size = parallel["world_size"]
    total_tokens_per_sec_mean = (
        round(tokens_per_sec_per_gpu_mean * world_size, 2)
        if tokens_per_sec_per_gpu_mean != "" and world_size != ""
        else ""
    )
    scaling_efficiency = (
        round(tokens_per_sec_per_gpu_mean / baseline_tokens_per_sec_per_gpu, 4)
        if tokens_per_sec_per_gpu_mean != "" and baseline_tokens_per_sec_per_gpu > 0
        else ""
    )

    row = {
        "log_path": str(path),
        "run_name": run_name,
        "job_id": job_id,
        "status": classify_status(text, iterations),
        "run_variant": extract_str(text, r"^RUN_VARIANT:\s+([A-Za-z0-9_.-]+)") or "",
        "attention_backend": parse_attention_backend(text),
        "seq_length": first_present(
            extract_int(text, r"^RUN_SEQ:\s+(\d+)"),
            extract_int(text, r"^[^\n]*\bseq_length\s+\.+\s+(\d+)"),
            extract_int(text, r"--seq-length\s+(\d+)"),
        )
        or "",
        "micro_batch_size": first_present(
            extract_int(text, r"^[^\n]*\bmicro_batch_size\s+\.+\s+(\d+)"),
            extract_int(text, r"--micro-batch-size\s+(\d+)"),
        )
        or "",
        "global_batch_size": first_present(
            extract_int(text, r"^[^\n]*\bglobal_batch_size\s+\.+\s+(\d+)"),
            extract_int(text, r"--global-batch-size\s+(\d+)"),
        )
        or "",
        "tensor_model_parallel_size": first_present(
            extract_int(text, r"^[^\n]*\btensor_model_parallel_size\s+\.+\s+(\d+)"),
            extract_int(text, r"--tensor-model-parallel-size\s+(\d+)"),
        )
        or "",
        "pipeline_model_parallel_size": first_present(
            extract_int(text, r"^[^\n]*\bpipeline_model_parallel_size\s+\.+\s+(\d+)"),
            extract_int(text, r"--pipeline-model-parallel-size\s+(\d+)"),
        )
        or "",
        "num_layers": first_present(
            extract_int(text, r"^[^\n]*\bnum_layers\s+\.+\s+(\d+)"),
            extract_int(text, r"^[^\n]*\bencoder_num_layers\s+\.+\s+(\d+)"),
            extract_int(text, r"--num-layers\s+(\d+)"),
        )
        or "",
        "hidden_size": first_present(
            extract_int(text, r"^[^\n]*\bhidden_size\s+\.+\s+(\d+)"),
            extract_int(text, r"--hidden-size\s+(\d+)"),
        )
        or "",
        "num_attention_heads": first_present(
            extract_int(text, r"^[^\n]*\bnum_attention_heads\s+\.+\s+(\d+)"),
            extract_int(text, r"--num-attention-heads\s+(\d+)"),
        )
        or "",
        "num_query_groups": first_present(
            extract_int(text, r"^[^\n]*\bnum_query_groups\s+\.+\s+(\d+)"),
            extract_int(text, r"--num-query-groups\s+(\d+)"),
        )
        or "",
        "use_pytorch_profiler": extract_str(text, r"^[^\n]*\buse_pytorch_profiler\s+\.+\s+([A-Za-z]+)") or "",
        "cuda_graph_impl": extract_str(text, r"^[^\n]*\bcuda_graph_impl\s+\.+\s+([A-Za-z_]+)") or "",
        "cuda_graph_scope": extract_str(text, r"^[^\n]*\bcuda_graph_scope\s+\.+\s+(.+?)\s*$") or "",
        "overlap_grad_reduce": extract_str(text, r"^[^\n]*\boverlap_grad_reduce\s+\.+\s+([A-Za-z]+)") or "",
        "overlap_param_gather": extract_str(text, r"^[^\n]*\boverlap_param_gather\s+\.+\s+([A-Za-z]+)") or "",
        "use_distributed_optimizer": extract_str(text, r"^[^\n]*\buse_distributed_optimizer\s+\.+\s+([A-Za-z]+)") or "",
        "warmup_start_iteration": warmup_start_iteration,
        "iterations_total": len(iterations),
        "iterations_steady": len(steady),
        "tokens_per_sec_per_gpu_mean": tokens_per_sec_per_gpu_mean,
        "tokens_per_sec_per_gpu_median": round(statistics.median(steady), 2) if steady else "",
        "tokens_per_sec_per_gpu_min": min(steady) if steady else "",
        "tokens_per_sec_per_gpu_max": max(steady) if steady else "",
        "tokens_per_sec_per_gpu_p10": round(percentile(steady, 0.10), 2) if steady else "",
        "tokens_per_sec_per_gpu_p90": round(percentile(steady, 0.90), 2) if steady else "",
        "peak_max_allocated_mb": round(max_allocated_mb, 2) if max_allocated_mb != "" else "",
        "peak_max_reserved_mb": round(max_reserved_mb, 2) if max_reserved_mb != "" else "",
        **parallel,
        "total_tokens_per_sec_mean": total_tokens_per_sec_mean,
        "baseline_tokens_per_sec_per_gpu": baseline_tokens_per_sec_per_gpu,
        "scaling_efficiency": scaling_efficiency,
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
        "--baseline-tokens-per-sec-per-gpu",
        type=float,
        default=DEFAULT_BASELINE_TOKENS_PER_SEC_PER_GPU,
        help="Reference 1-GPU-rate baseline used for scaling efficiency",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=pathlib.Path("wk7_multinode_scaling_summary.csv"),
        help="CSV output path",
    )
    args = parser.parse_args()

    rows = [
        summarize_log(path, args.warmup_start_iteration, args.baseline_tokens_per_sec_per_gpu)
        for path in expand_paths(args.paths)
    ]

    if args.output == pathlib.Path("-"):
        writer = csv.DictWriter(sys.stdout, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
