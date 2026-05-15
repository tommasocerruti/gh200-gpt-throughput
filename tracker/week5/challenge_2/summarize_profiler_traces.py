#!/usr/bin/env python3

import argparse
import csv
import glob
import gzip
import json
import pathlib
import re
import sys
from collections import defaultdict


ATTENTION_TERMS = (
    "flash",
    "fused",
    "fmha",
    "attention",
    "attn",
    "sdpa",
    "softmax",
    "cudnn",
    "nvte",
    "transformer_engine",
)


def open_trace(path: pathlib.Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def expand_paths(patterns):
    paths = []
    for pattern in patterns:
        expanded = pathlib.Path(pattern).expanduser()
        matches = sorted(glob.glob(str(expanded), recursive=True))
        if matches:
            paths.extend(pathlib.Path(match) for match in matches)
            continue

        if expanded.exists():
            paths.append(expanded)
            continue

        raise FileNotFoundError(pattern)

    return sorted(dict.fromkeys(paths))


def is_kernel_or_cuda_event(event):
    category = str(event.get("cat", "")).lower()
    name = str(event.get("name", "")).lower()
    args = event.get("args") or {}
    external_id = args.get("External id") or args.get("external id")
    return (
        "kernel" in category
        or "cuda" in category
        or "gpu" in category
        or "cuda" in name
        or external_id is not None
    )


def is_attention_event(name):
    lower = name.lower()
    return any(term in lower for term in ATTENTION_TERMS)


def event_duration_us(event):
    duration = event.get("dur")
    if isinstance(duration, (int, float)):
        return float(duration)
    return 0.0


def aggregate_trace(path: pathlib.Path):
    with open_trace(path) as f:
        data = json.load(f)

    events = data.get("traceEvents", [])
    stats = defaultdict(
        lambda: {
            "calls": 0,
            "total_us": 0.0,
            "max_us": 0.0,
            "category": "",
        }
    )

    total_cuda_us = 0.0
    for event in events:
        if event.get("ph") != "X":
            continue
        if not is_kernel_or_cuda_event(event):
            continue

        duration_us = event_duration_us(event)
        if duration_us <= 0.0:
            continue

        name = str(event.get("name", "")).strip()
        category = str(event.get("cat", "")).strip()
        total_cuda_us += duration_us

        row = stats[name]
        row["calls"] += 1
        row["total_us"] += duration_us
        row["max_us"] = max(row["max_us"], duration_us)
        if category and not row["category"]:
            row["category"] = category

    return stats, total_cuda_us


def run_id_from_path(path: pathlib.Path):
    for part in path.parts:
        if part.startswith("wk5-"):
            return part
    match = re.search(r"(wk5-[A-Za-z0-9_.-]+)", path.name)
    return match.group(1) if match else ""


def rows_for_trace(path: pathlib.Path, top_n: int):
    stats, total_cuda_us = aggregate_trace(path)
    rows = []

    sorted_items = sorted(
        stats.items(), key=lambda item: item[1]["total_us"], reverse=True
    )
    sections = {
        "top": sorted_items[:top_n],
        "attention": [
            item for item in sorted_items if is_attention_event(item[0])
        ][:top_n],
    }

    for section, items in sections.items():
        for name, stat in items:
            total_us = stat["total_us"]
            calls = stat["calls"]
            rows.append(
                {
                    "trace_path": str(path),
                    "run_id": run_id_from_path(path),
                    "section": section,
                    "event_name": name,
                    "category": stat["category"],
                    "calls": calls,
                    "total_us": round(total_us, 3),
                    "mean_us": round(total_us / calls, 3) if calls else 0.0,
                    "max_us": round(stat["max_us"], 3),
                    "pct_cuda_time": (
                        round(100.0 * total_us / total_cuda_us, 3)
                        if total_cuda_us
                        else 0.0
                    ),
                    "trace_cuda_total_us": round(total_cuda_us, 3),
                }
            )

    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", help="Profiler trace paths or globs")
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=None,
        help="Optional CSV output path",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=40,
        help="Rows per trace and section",
    )
    args = parser.parse_args()

    paths = expand_paths(args.paths)
    rows = []
    for path in paths:
        rows.extend(rows_for_trace(path, args.top_n))

    fieldnames = [
        "trace_path",
        "run_id",
        "section",
        "event_name",
        "category",
        "calls",
        "total_us",
        "mean_us",
        "max_us",
        "pct_cuda_time",
        "trace_cuda_total_us",
    ]

    if args.output is None:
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
