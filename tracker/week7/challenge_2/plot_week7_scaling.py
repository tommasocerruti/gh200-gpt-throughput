#!/usr/bin/env python3

"""Create Week 7 scaling figures from summary CSVs.

The script uses only the Python standard library and writes standalone SVG
figures, so it works on the login-node Python 3.6 environment without
matplotlib or pandas.
"""

import argparse
import csv
import html
import math
import pathlib


DEFAULT_INPUTS = [
    "wk7_stage1_summary.csv",
    "wk7_stage2_summary.csv",
    "wk7_stage3_summary.csv",
    "wk7_stage4_confirm_summary.csv",
    "wk7_stage4_probe_summary.csv",
]

COLORS = {
    "blue": "#1f77b4",
    "orange": "#d95f02",
    "green": "#2a9d8f",
    "purple": "#6c5ce7",
    "red": "#c43d3d",
    "gray": "#666666",
    "grid": "#d9dee7",
    "axis": "#2f3542",
    "text": "#1f2933",
    "muted": "#64748b",
}


class Series(object):
    def __init__(self, label, rows, color, dash=""):
        self.label = label
        self.rows = rows
        self.color = color
        self.dash = dash


def as_float(row, key):
    value = row.get(key, "")
    if value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def as_int(row, key):
    value = as_float(row, key)
    if value is None:
        return None
    return int(value)


def esc(value):
    return html.escape(str(value), quote=True)


def read_rows(paths):
    rows = []
    for path in paths:
        if not path.exists():
            continue
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                row["_source_csv"] = path.name
                rows.append(row)
    return rows


def completed(rows):
    return [row for row in rows if row.get("status") == "completed"]


def has_metric(row, metric):
    return as_float(row, metric) is not None and as_int(row, "world_size") is not None


def tp2_mbs2_original(rows):
    wanted = {
        "stage1-lower-tp-75",
        "stage2-lower-tp-2n",
        "stage3-tp2-4n",
        "stage3-tp2-8n",
    }
    selected = [
        row
        for row in completed(rows)
        if row.get("run_variant") in wanted
        and as_int(row, "TP") == 2
        and as_int(row, "PP") == 1
        and as_int(row, "mbs") == 2
    ]
    return sorted(selected, key=lambda row: as_int(row, "world_size") or 0)


def tp2_mbs2_confirmed(rows):
    selected = [
        row
        for row in completed(rows)
        if row.get("run_variant", "").startswith("stage4-confirm-tp2-")
        and as_int(row, "TP") == 2
        and as_int(row, "PP") == 1
        and as_int(row, "mbs") == 2
    ]
    return sorted(selected, key=lambda row: as_int(row, "world_size") or 0)


def row_score(row):
    variant = row.get("run_variant", "")
    confirm = 1 if "confirm" in variant else 0
    iterations = as_int(row, "iterations_total") or 0
    throughput = as_float(row, "tokens_per_sec_per_gpu_mean") or 0.0
    return confirm, iterations, throughput


def representative_by_world_size(rows, metric):
    """Pick one row per world size, preferring 150-iteration confirmations."""

    best = {}
    for row in rows:
        world_size = as_int(row, "world_size")
        if world_size is None or not has_metric(row, metric):
            continue
        old = best.get(world_size)
        if old is None or row_score(row) > row_score(old):
            best[world_size] = row
    return [best[key] for key in sorted(best)]


def tp2_mbs3_best_available(rows, metric):
    candidates = [
        row
        for row in completed(rows)
        if as_int(row, "TP") == 2
        and as_int(row, "PP") == 1
        and as_int(row, "mbs") == 3
        and "stage4-" in row.get("run_variant", "")
    ]
    return representative_by_world_size(candidates, metric)


def major_series(rows, metric):
    return [
        Series(
            "TP2 MBS2 original pilots",
            [row for row in tp2_mbs2_original(rows) if has_metric(row, metric)],
            COLORS["gray"],
            dash="5 4",
        ),
        Series(
            "TP2 MBS2 150-it confirmations",
            [row for row in tp2_mbs2_confirmed(rows) if has_metric(row, metric)],
            COLORS["blue"],
        ),
        Series(
            "TP2 MBS3 best available",
            tp2_mbs3_best_available(rows, metric),
            COLORS["orange"],
        ),
    ]


def pp_candidates(rows):
    selected = [
        row
        for row in completed(rows)
        if as_int(row, "TP") == 1
        and as_int(row, "PP") in {2, 4}
        and has_metric(row, "tokens_per_sec_per_gpu_mean")
    ]
    return representative_by_world_size(selected, "tokens_per_sec_per_gpu_mean")


def tp4_candidates(rows):
    selected = [
        row
        for row in completed(rows)
        if as_int(row, "TP") == 4
        and as_int(row, "PP") == 1
        and has_metric(row, "tokens_per_sec_per_gpu_mean")
    ]
    return representative_by_world_size(selected, "tokens_per_sec_per_gpu_mean")


def nice_number(value, do_round):
    if value == 0:
        return 1.0
    exponent = math.floor(math.log10(abs(value)))
    fraction = abs(value) / (10 ** exponent)
    if do_round:
        if fraction < 1.5:
            nice_fraction = 1.0
        elif fraction < 3.0:
            nice_fraction = 2.0
        elif fraction < 7.0:
            nice_fraction = 5.0
        else:
            nice_fraction = 10.0
    else:
        if fraction <= 1.0:
            nice_fraction = 1.0
        elif fraction <= 2.0:
            nice_fraction = 2.0
        elif fraction <= 5.0:
            nice_fraction = 5.0
        else:
            nice_fraction = 10.0
    sign = -1.0 if value < 0 else 1.0
    return sign * nice_fraction * (10 ** exponent)


def nice_ticks(min_value, max_value, count=6):
    if min_value == max_value:
        min_value -= 1.0
        max_value += 1.0
    span = nice_number(max_value - min_value, False)
    step = nice_number(span / max(1, count - 1), True)
    tick_min = math.floor(min_value / step) * step
    tick_max = math.ceil(max_value / step) * step
    ticks = []
    value = tick_min
    while value <= tick_max + step * 0.5:
        ticks.append(round(value, 6))
        value += step
    return ticks


def fmt_tick(value):
    if abs(value) >= 1000:
        return "{:,.0f}".format(value)
    if abs(value) >= 10:
        return "{:.0f}".format(value)
    return "{:.2f}".format(value).rstrip("0").rstrip(".")


def svg_document(width, height, elements):
    body = "\n".join(elements)
    return """<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">
<style>
text {{ font-family: Arial, Helvetica, sans-serif; fill: {text_color}; }}
.title {{ font-size: 22px; font-weight: 700; }}
.subtitle {{ font-size: 13px; fill: {muted_color}; }}
.axis-label {{ font-size: 13px; font-weight: 600; fill: {axis_color}; }}
.tick {{ font-size: 12px; fill: {muted_color}; }}
.legend {{ font-size: 12px; fill: {text_color}; }}
.note {{ font-size: 11px; fill: {muted_color}; }}
</style>
{body}
</svg>
""".format(
        width=width,
        height=height,
        text_color=COLORS["text"],
        muted_color=COLORS["muted"],
        axis_color=COLORS["axis"],
        body=body,
    )


def line(x1, y1, x2, y2, color, width=1.0, dash=""):
    dash_attr = ' stroke-dasharray="{}"'.format(dash) if dash else ""
    return (
        '<line x1="{:.2f}" y1="{:.2f}" x2="{:.2f}" y2="{:.2f}" '
        'stroke="{}" stroke-width="{}"{} />'
    ).format(x1, y1, x2, y2, color, width, dash_attr)


def rect(x, y, w, h, fill, stroke="none"):
    return (
        '<rect x="{:.2f}" y="{:.2f}" width="{:.2f}" height="{:.2f}" '
        'fill="{}" stroke="{}" />'
    ).format(x, y, w, h, fill, stroke)


def circle(x, y, r, fill, stroke="white"):
    return (
        '<circle cx="{:.2f}" cy="{:.2f}" r="{:.2f}" '
        'fill="{}" stroke="{}" stroke-width="1.5" />'
    ).format(x, y, r, fill, stroke)


def text(x, y, value, cls="", anchor="start", rotate=None):
    class_attr = ' class="{}"'.format(cls) if cls else ""
    transform = ' transform="rotate({:.0f} {:.2f} {:.2f})"'.format(rotate, x, y) if rotate is not None else ""
    return '<text x="{:.2f}" y="{:.2f}" text-anchor="{}"{}{}>{}</text>'.format(
        x, y, anchor, class_attr, transform, esc(value)
    )


def polyline(points, color, width, dash=""):
    if not points:
        return ""
    point_text = " ".join("{:.2f},{:.2f}".format(x, y) for x, y in points)
    dash_attr = ' stroke-dasharray="{}"'.format(dash) if dash else ""
    return (
        '<polyline points="{}" fill="none" stroke="{}" '
        'stroke-width="{}" stroke-linejoin="round" stroke-linecap="round"{} />'
    ).format(point_text, color, width, dash_attr)


def draw_axes(elements, x_ticks, y_ticks, map_x, map_y, left, top, plot_w, plot_h, x_label, y_label):
    bottom = top + plot_h
    right = left + plot_w
    elements.append(rect(left, top, plot_w, plot_h, "#ffffff", COLORS["grid"]))
    for tick_value in y_ticks:
        y = map_y(tick_value)
        elements.append(line(left, y, right, y, COLORS["grid"], 1))
        elements.append(text(left - 10, y + 4, fmt_tick(tick_value), "tick", "end"))
    for tick_value in x_ticks:
        x = map_x(tick_value)
        elements.append(line(x, bottom, x, bottom + 6, COLORS["axis"], 1))
        elements.append(text(x, bottom + 23, str(tick_value), "tick", "middle"))
    elements.append(line(left, bottom, right, bottom, COLORS["axis"], 1.2))
    elements.append(line(left, top, left, bottom, COLORS["axis"], 1.2))
    elements.append(text(left + plot_w / 2, bottom + 52, x_label, "axis-label", "middle"))
    elements.append(text(24, top + plot_h / 2, y_label, "axis-label", "middle", rotate=-90))


def draw_legend(elements, series, x, y):
    for idx, item in enumerate(series):
        yy = y + idx * 20
        elements.append(line(x, yy - 4, x + 28, yy - 4, item.color, 3, item.dash))
        elements.append(circle(x + 14, yy - 4, 4, item.color))
        elements.append(text(x + 38, yy, item.label, "legend"))


def draw_line_chart(path, title, subtitle, rows_by_series, metric, y_label, baseline=None, y_min_zero=False):
    width, height = 1120, 680
    left, top, plot_w, plot_h = 100, 105, 820, 450
    x_values = sorted(
        set(
            as_int(row, "world_size")
            for series in rows_by_series
            for row in series.rows
            if as_int(row, "world_size") is not None and has_metric(row, metric)
        )
    )
    y_values = []
    for series in rows_by_series:
        for row in series.rows:
            for value in [
                as_float(row, metric),
                as_float(row, "tokens_per_sec_per_gpu_p10") if metric == "tokens_per_sec_per_gpu_mean" else None,
                as_float(row, "tokens_per_sec_per_gpu_p90") if metric == "tokens_per_sec_per_gpu_mean" else None,
            ]:
                if value is not None:
                    y_values.append(value)
    if baseline is not None:
        y_values.append(baseline)
    if not x_values or not y_values:
        raise SystemExit("No plottable data for {}".format(path.name))

    spread = max(y_values) - min(y_values)
    if spread == 0:
        spread = max(1.0, max(y_values) * 0.02)
    y_min = 0.0 if y_min_zero else min(y_values) - spread * 0.12
    y_max = max(y_values) + spread * 0.16
    y_ticks = nice_ticks(y_min, y_max)
    y_min, y_max = y_ticks[0], y_ticks[-1]
    x_min, x_max = math.log(min(x_values), 2), math.log(max(x_values), 2)
    if x_min == x_max:
        x_max += 1.0

    def map_x(value):
        return left + (math.log(value, 2) - x_min) / (x_max - x_min) * plot_w

    def map_y(value):
        return top + (y_max - value) / (y_max - y_min) * plot_h

    elements = [
        text(left, 42, title, "title"),
        text(left, 66, subtitle, "subtitle"),
    ]
    draw_axes(
        elements,
        x_values,
        y_ticks,
        map_x,
        map_y,
        left,
        top,
        plot_w,
        plot_h,
        "GPUs (world size, log2 spacing)",
        y_label,
    )
    if baseline is not None and y_min <= baseline <= y_max:
        y = map_y(baseline)
        elements.append(line(left, y, left + plot_w, y, COLORS["red"], 1.2, "4 4"))
        elements.append(text(left + plot_w + 10, y + 4, "baseline {:.0f}".format(baseline), "note"))

    for idx, series in enumerate(rows_by_series):
        plottable_rows = [row for row in series.rows if has_metric(row, metric)]
        points = []
        x_offset = (idx - (len(rows_by_series) - 1) / 2.0) * 7
        for row in plottable_rows:
            world_size = as_int(row, "world_size")
            value = as_float(row, metric)
            x = map_x(world_size) + x_offset
            y = map_y(value)
            points.append((x, y))
        elements.append(polyline(points, series.color, 2.8, series.dash))
        for row, point in zip(plottable_rows, points):
            x, y = point
            if metric == "tokens_per_sec_per_gpu_mean":
                lo = as_float(row, "tokens_per_sec_per_gpu_p10")
                hi = as_float(row, "tokens_per_sec_per_gpu_p90")
                if lo is not None and hi is not None:
                    elements.append(line(x, map_y(lo), x, map_y(hi), series.color, 1.4))
                    elements.append(line(x - 5, map_y(lo), x + 5, map_y(lo), series.color, 1.4))
                    elements.append(line(x - 5, map_y(hi), x + 5, map_y(hi), series.color, 1.4))
            marker_radius = 5.5 if "confirm" in row.get("run_variant", "") else 4.5
            elements.append(circle(x, y, marker_radius, series.color))

    draw_legend(elements, rows_by_series, 945, 145)
    elements.append(
        text(
            left,
            height - 34,
            "Error bars show p10-p90 over steady iterations. MBS3 prefers 150-it confirmations when present, otherwise 75-it probes.",
            "note",
        )
    )
    path.write_text(svg_document(width, height, elements))


def draw_bar_chart(path, rows):
    width, height = 1120, 700
    left, top, plot_w, plot_h = 100, 110, 830, 450
    bar_series = [
        Series("TP4 PP1 MBS2", tp4_candidates(rows), COLORS["gray"]),
        Series("TP2 PP1 MBS2", tp2_mbs2_confirmed(rows), COLORS["blue"]),
        Series("TP2 PP1 MBS3", tp2_mbs3_best_available(rows, "tokens_per_sec_per_gpu_mean"), COLORS["orange"]),
        Series("PP candidate", pp_candidates(rows), COLORS["green"]),
    ]
    x_values = sorted(
        set(
            as_int(row, "world_size")
            for series in bar_series
            for row in series.rows
            if has_metric(row, "tokens_per_sec_per_gpu_mean")
        )
    )
    y_values = [
        as_float(row, "tokens_per_sec_per_gpu_mean")
        for series in bar_series
        for row in series.rows
        if has_metric(row, "tokens_per_sec_per_gpu_mean")
    ]
    y_values = [value for value in y_values if value is not None]
    if not x_values or not y_values:
        raise SystemExit("No plottable data for parallelism comparison")
    y_ticks = nice_ticks(min(y_values) * 0.92, max(y_values) * 1.03)
    y_min, y_max = y_ticks[0], y_ticks[-1]
    group_w = float(plot_w) / len(x_values)
    n_series = len(bar_series)
    bar_w = group_w / (n_series + 1.2)

    def map_y(value):
        return top + (y_max - value) / (y_max - y_min) * plot_h

    def group_center(idx):
        return left + group_w * idx + group_w / 2.0

    elements = [
        text(left, 42, "Parallelism comparison", "title"),
        text(
            left,
            66,
            "Main metric is tokens/sec/GPU. Missing bars mean that shape was not part of the final run set.",
            "subtitle",
        ),
    ]
    bottom = top + plot_h
    right = left + plot_w
    elements.append(rect(left, top, plot_w, plot_h, "#ffffff", COLORS["grid"]))
    for tick_value in y_ticks:
        y = map_y(tick_value)
        elements.append(line(left, y, right, y, COLORS["grid"], 1))
        elements.append(text(left - 10, y + 4, fmt_tick(tick_value), "tick", "end"))
    elements.append(line(left, bottom, right, bottom, COLORS["axis"], 1.2))
    elements.append(line(left, top, left, bottom, COLORS["axis"], 1.2))
    for idx, world_size in enumerate(x_values):
        x = group_center(idx)
        elements.append(text(x, bottom + 23, str(world_size), "tick", "middle"))
    elements.append(text(left + plot_w / 2, bottom + 52, "GPUs (world size)", "axis-label", "middle"))
    elements.append(text(24, top + plot_h / 2, "tokens/sec/GPU", "axis-label", "middle", rotate=-90))

    rows_by_series_world = []
    for series in bar_series:
        rows_by_series_world.append(
            {as_int(row, "world_size"): row for row in series.rows if as_int(row, "world_size") is not None}
        )
    for group_idx, world_size in enumerate(x_values):
        center = group_center(group_idx)
        for series_idx, series in enumerate(bar_series):
            row = rows_by_series_world[series_idx].get(world_size)
            if not row:
                continue
            value = as_float(row, "tokens_per_sec_per_gpu_mean")
            if value is None:
                continue
            x = center - (n_series / 2.0) * bar_w + series_idx * bar_w + bar_w * 0.1
            y = map_y(value)
            elements.append(rect(x, y, bar_w * 0.82, bottom - y, series.color))
            elements.append(text(x + bar_w * 0.41, y - 8, "{:.0f}".format(value), "note", "middle"))

    draw_legend(elements, [Series(item.label, [], item.color) for item in bar_series], 955, 145)
    elements.append(
        text(
            left,
            height - 34,
            "PP candidate is TP1 PP4 at 4 GPUs and TP1 PP2 where available; pipeline microbatch counts differ and should be noted.",
            "note",
        )
    )
    path.write_text(svg_document(width, height, elements))


def write_plot_source_summary(path, rows):
    fields = [
        "run_variant",
        "job_id",
        "status",
        "nodes",
        "world_size",
        "TP",
        "PP",
        "DP",
        "mbs",
        "gbs",
        "pipeline_microbatches",
        "iterations_total",
        "tokens_per_sec_per_gpu_mean",
        "tokens_per_sec_per_gpu_p10",
        "tokens_per_sec_per_gpu_p90",
        "total_tokens_per_sec_mean",
        "scaling_efficiency",
        "peak_max_reserved_mb",
        "_source_csv",
    ]
    interesting = []
    for row in rows:
        variant = row.get("run_variant", "")
        if variant.startswith(("stage1-", "stage2-", "stage3-", "stage4-")):
            interesting.append(row)
    interesting.sort(
        key=lambda row: (
            as_int(row, "world_size") or 999,
            as_int(row, "TP") or 999,
            as_int(row, "PP") or 999,
            as_int(row, "mbs") or 999,
            row.get("run_variant", ""),
        )
    )
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in interesting:
            writer.writerow({field: row.get(field, "") for field in fields})


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        nargs="*",
        default=DEFAULT_INPUTS,
        help="Summary CSV files to read. Defaults to the Week 7 stage summaries.",
    )
    parser.add_argument(
        "--output-dir",
        default="figures",
        help="Directory where SVG figures and plot-source CSV will be written.",
    )
    parser.add_argument(
        "--baseline-tokens-per-sec-per-gpu",
        type=float,
        default=7443.03,
        help="Baseline used for the visual reference line in per-GPU plots.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    root = pathlib.Path.cwd()
    input_paths = []
    for item in args.input:
        path = pathlib.Path(item)
        input_paths.append(path if path.is_absolute() else root / path)
    output_dir = pathlib.Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_rows(input_paths)
    if not rows:
        raise SystemExit("No summary rows found. Run the Week 7 summarizer first.")

    draw_line_chart(
        output_dir / "wk7_tp2_tokens_per_gpu.svg",
        "TP2 scaling keeps per-GPU throughput high",
        "8B GPT, seq=8192, fused attention, TE, bf16, distributed optimizer, real-data loader with num_workers=4.",
        major_series(rows, "tokens_per_sec_per_gpu_mean"),
        "tokens_per_sec_per_gpu_mean",
        "tokens/sec/GPU",
        baseline=args.baseline_tokens_per_sec_per_gpu,
    )
    draw_line_chart(
        output_dir / "wk7_tp2_total_tokens.svg",
        "Aggregate throughput scales with GPU count",
        "Total tokens/sec is secondary to tokens/sec/GPU, but shows useful scaling capacity.",
        major_series(rows, "total_tokens_per_sec_mean"),
        "total_tokens_per_sec_mean",
        "total tokens/sec",
        y_min_zero=True,
    )
    draw_line_chart(
        output_dir / "wk7_tp2_scaling_efficiency.svg",
        "Scaling efficiency stays near or above the Week 6 reference",
        "Efficiency is tokens/sec/GPU divided by the 7443.03 tok/s/GPU Week 6 sustained TP4 reference.",
        major_series(rows, "scaling_efficiency"),
        "scaling_efficiency",
        "scaling efficiency",
        baseline=1.0,
    )
    draw_bar_chart(output_dir / "wk7_parallelism_comparison.svg", rows)
    write_plot_source_summary(output_dir / "wk7_plot_source_summary.csv", rows)

    print("Wrote figures to {}".format(output_dir))
    for name in [
        "wk7_tp2_tokens_per_gpu.svg",
        "wk7_tp2_total_tokens.svg",
        "wk7_tp2_scaling_efficiency.svg",
        "wk7_parallelism_comparison.svg",
        "wk7_plot_source_summary.csv",
    ]:
        print("  {}".format(output_dir / name))


if __name__ == "__main__":
    main()
