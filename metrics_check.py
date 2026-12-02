"""Run the existing Merlin RAG and WikiLLM query pipelines against the frozen benchmark.

Place beside streamlit_app.py. Default benchmark: evaluation/benchmark_100.json
Run: python evaluate_pipeline.py
Optional: python evaluate_pipeline.py --top-k 10

This imports only imports/configuration/function definitions from streamlit_app.py,
so the Streamlit UI is not launched. It uses the app's own loading, retrieval and
prompt functions. No indexes are rebuilt. No judge scores are generated.
"""
import argparse
import ast
import csv
import datetime as dt
import json
import statistics
import time
import traceback
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP_FILE = ROOT / "streamlit_app.py"
DEFAULT_BENCHMARK = ROOT / "evaluation" / "benchmark_100.json"
OUTPUT_DIR = ROOT / "evaluation" / "results"

def load_pipeline_namespace():
    """
    Load imports and configuration declared before the first function, plus
    the exact retrieval/prompt/dependency functions from streamlit_app.py.
    Skip the Streamlit UI block so importing this evaluator does not execute
    widgets or launch the app.
    """
    tree = ast.parse(APP_FILE.read_text(encoding="utf-8"), filename=str(APP_FILE))
    needed = {"load_pipeline_dependencies", "query_collection", "build_answer_prompt"}
    config_nodes = []
    function_nodes = {}
    before_first_function = True

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            before_first_function = False
            if node.name in needed:
                function_nodes[node.name] = node
        elif before_first_function and isinstance(
            node, (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign)
        ):
            config_nodes.append(node)

    missing = needed - set(function_nodes)
    if missing:
        raise RuntimeError(
            "Expected function(s) not found in streamlit_app.py: "
            + ", ".join(sorted(missing))
        )

    module = ast.Module(
        body=config_nodes + [function_nodes[name] for name in sorted(needed)],
        type_ignores=[]
    )
    ast.fix_missing_locations(module)
    ns = {"__file__": str(APP_FILE), "__name__": "_merlin_eval_pipeline"}
    exec(compile(module, str(APP_FILE), "exec"), ns)
    return ns

def read_benchmark(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Benchmark must be a JSON array.")
    required = {"id", "question", "reference_answer", "question_type"}
    ids = set()
    for i, item in enumerate(data):
        if not isinstance(item, dict) or required - set(item):
            missing = required - set(item) if isinstance(item, dict) else required
            raise ValueError(f"Benchmark item {i} is invalid; missing keys: {sorted(missing)}")
        if not str(item["question"]).strip():
            raise ValueError(f"Benchmark item {i} has an empty question.")
        key = str(item["id"])
        if key in ids:
            raise ValueError(f"Duplicate benchmark id: {key}")
        ids.add(key)
    return data

def get_usage_value(usage, key):
    if usage is None:
        return None
    value = getattr(usage, key, None)
    if value is None and isinstance(usage, dict):
        value = usage.get(key)
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None

def semantic_cosine_similarity(model, text_a, text_b):
    """
    Numeric embedding cosine similarity, not a correctness score.
    It indicates semantic proximity only; it cannot prove factual equivalence.
    """
    if not text_a or not text_b:
        return None
    import numpy as np
    vectors = model.encode(
        [str(text_a), str(text_b)],
        normalize_embeddings=True,
        show_progress_bar=False
    )
    return float(np.dot(vectors[0], vectors[1]))

def evaluate_one(system, item, top_k, ns, deps, run_id):
    collection = deps["rag_collection"] if system == "RAG" else deps["wiki_collection"]
    row = {
        "run_id": run_id,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "pipeline": system,
        "benchmark_id": item["id"],
        "question_type": item["question_type"],
        "question": item["question"],
        "reference_answer": item["reference_answer"],
        "top_k_requested": top_k,
        "retrieved_count": None,
        "retrieved_items_json": None,
        "retrieval_seconds": None,
        "generation_seconds": None,
        "end_to_end_seconds": None,
        "answer": None,
        "answer_reference_cosine_similarity": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "usage_available": False,
        "status": "started",
        "error": None,
        "azure_deployment": ns.get("AZURE_DEPLOYMENT"),
        "azure_api_version": ns.get("AZURE_API_VERSION"),
    }
    started = time.perf_counter()
    try:
        chunks, retrieval_time = ns["query_collection"](
            collection, deps["embedding_model"], item["question"], top_k
        )
        row["retrieval_seconds"] = float(retrieval_time)
        row["retrieved_count"] = len(chunks)
        row["retrieved_items_json"] = json.dumps(chunks, ensure_ascii=False, default=str)

        if not chunks:
            # Same no-context branch as process_pipeline() in the supplied app.
            row["answer"] = "Insufficient information in the source documents."
            row["generation_seconds"] = 0.0
            row["status"] = "success_no_context"
        else:
            prompt = ns["build_answer_prompt"](item["question"], chunks)
            deployment = ns.get("AZURE_DEPLOYMENT")
            if not deployment:
                raise RuntimeError("AZURE_DEPLOYMENT is missing from streamlit_app.py.")
            gen_start = time.perf_counter()
            response = deps["azure_client"].chat.completions.create(
                model=deployment,
                messages=[{"role": "user", "content": prompt}],
                max_completion_tokens=1000,
            )
            row["generation_seconds"] = time.perf_counter() - gen_start
            choices = getattr(response, "choices", None) or []
            if choices:
                content = choices[0].message.content
                row["answer"] = content.strip() if isinstance(content, str) else content
            usage = getattr(response, "usage", None)
            row["prompt_tokens"] = get_usage_value(usage, "prompt_tokens")
            row["completion_tokens"] = get_usage_value(usage, "completion_tokens")
            row["total_tokens"] = get_usage_value(usage, "total_tokens")
            row["usage_available"] = usage is not None
            if usage is not None:
                try:
                    raw = usage.model_dump() if hasattr(usage, "model_dump") else usage
                    row["raw_usage_json"] = json.dumps(raw, ensure_ascii=False, default=str)
                except Exception:
                    row["raw_usage_json"] = str(usage)
            row["status"] = "success" if row["answer"] is not None else "empty_answer"

        # Diagnostic semantic similarity to the reference answer.
        # This is NOT treated as factual correctness or completeness.
        row["answer_reference_cosine_similarity"] = semantic_cosine_similarity(
            deps["embedding_model"], row.get("answer"), item.get("reference_answer")
        )
    except Exception as exc:
        row["status"] = "failed"
        row["error"] = f"{type(exc).__name__}: {exc}"
        row["traceback"] = traceback.format_exc()
    row["end_to_end_seconds"] = time.perf_counter() - started
    return row


def write_excel_report(rows, run_id, benchmark_count):
    """Create a colour-coded workbook from recorded executions only."""
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill, Border, Side, Alignment
        from openpyxl.formatting.rule import ColorScaleRule
        from openpyxl.utils import get_column_letter
    except ImportError as exc:
        raise RuntimeError(
            "Excel export requires openpyxl. Install it with: pip install openpyxl"
        ) from exc

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"RAG_vs_WikiLLM_Evaluation_{run_id}.xlsx"

    wb = Workbook()
    summary_ws = wb.active
    summary_ws.title = "Executive Summary"
    detail_ws = wb.create_sheet("Question Results")
    category_ws = wb.create_sheet("Category Summary")
    quality_ws = wb.create_sheet("Quality Review")

    navy = "17365D"
    blue = "D9EAF7"
    green = "E2F0D9"
    red = "FCE4D6"
    amber = "FFF2CC"
    grey = "E7E6E6"
    white = "FFFFFF"
    thin_grey = Side(style="thin", color="D9E1F2")

    def style_header(ws, row=1):
        for cell in ws[row]:
            cell.fill = PatternFill("solid", fgColor=navy)
            cell.font = Font(color=white, bold=True)
            cell.alignment = Alignment(wrap_text=True, vertical="center")
            cell.border = Border(bottom=thin_grey)
        ws.row_dimensions[row].height = 32
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions

    def autosize(ws, max_width=48):
        for col in ws.columns:
            letter = get_column_letter(col[0].column)
            width = max((len(str(c.value)) if c.value is not None else 0) for c in col)
            ws.column_dimensions[letter].width = min(max(width + 2, 12), max_width)

    def mean_or_blank(values):
        vals = [float(v) for v in values if isinstance(v, (int, float))]
        return statistics.mean(vals) if vals else None

    systems = ("RAG", "WikiLLM")
    summary_ws.append(["Metric", "RAG", "WikiLLM", "Comparison / Notes"])
    metrics = []
    for system in systems:
        sr = [r for r in rows if r["pipeline"] == system]
        successful = [r for r in sr if r["status"] in ("success", "success_no_context")]
        usage = [r for r in sr if r["usage_available"]]
        metrics.append({
            "attempted": len(sr),
            "successful": len(successful),
            "failed": sum(r["status"] == "failed" for r in sr),
            "usage_n": len(usage),
            "prompt_tokens": sum(r["prompt_tokens"] for r in usage if r["prompt_tokens"] is not None) if usage else None,
            "completion_tokens": sum(r["completion_tokens"] for r in usage if r["completion_tokens"] is not None) if usage else None,
            "total_tokens": sum(r["total_tokens"] for r in usage if r["total_tokens"] is not None) if usage else None,
            "avg_retrieval": mean_or_blank([r["retrieval_seconds"] for r in successful]),
            "avg_generation": mean_or_blank([r["generation_seconds"] for r in successful]),
            "avg_end_to_end": mean_or_blank([r["end_to_end_seconds"] for r in successful]),
            "avg_retrieved": mean_or_blank([r["retrieved_count"] for r in successful]),
        })

    rows_summary = [
        ("Benchmark questions", benchmark_count, benchmark_count, "Same benchmark for both systems"),
        ("Executions attempted", metrics[0]["attempted"], metrics[1]["attempted"], "Actual attempts"),
        ("Successful executions", metrics[0]["successful"], metrics[1]["successful"], "Includes no-context responses"),
        ("Failed executions", metrics[0]["failed"], metrics[1]["failed"], "Lower is better"),
        ("Responses with Azure usage metadata", metrics[0]["usage_n"], metrics[1]["usage_n"], "Token totals only include responses with actual usage metadata"),
        ("Prompt tokens (total)", metrics[0]["prompt_tokens"], metrics[1]["prompt_tokens"], "Actual Azure usage; blank if unavailable"),
        ("Completion tokens (total)", metrics[0]["completion_tokens"], metrics[1]["completion_tokens"], "Actual Azure usage; blank if unavailable"),
        ("Total tokens (total)", metrics[0]["total_tokens"], metrics[1]["total_tokens"], "Actual Azure usage; blank if unavailable"),
        ("Mean retrieval time (seconds)", metrics[0]["avg_retrieval"], metrics[1]["avg_retrieval"], "Successful executions with recorded retrieval time"),
        ("Mean generation time (seconds)", metrics[0]["avg_generation"], metrics[1]["avg_generation"], "Successful executions with recorded generation time"),
        ("Mean end-to-end time (seconds)", metrics[0]["avg_end_to_end"], metrics[1]["avg_end_to_end"], "Successful executions with recorded end-to-end time"),
        ("Mean retrieved items", metrics[0]["avg_retrieved"], metrics[1]["avg_retrieved"], "Actual retrieved chunks/pages"),
    ]
    for row in rows_summary:
        summary_ws.append(list(row))
    summary_ws.append([])
    summary_ws.append(["Run ID", run_id])
    summary_ws.append(["Quality assessment", "Not automatically scored. Complete the Quality Review sheet using evidence."])
    summary_ws.append(["Important", "Blank values mean unavailable/not measured; they are not zero."])
    style_header(summary_ws)
    summary_ws.freeze_panes = "A2"
    for r in range(2, 14):
        summary_ws.cell(r, 2).fill = PatternFill("solid", fgColor=blue)
        summary_ws.cell(r, 3).fill = PatternFill("solid", fgColor=blue)
    # Highlight lower-is-better metrics; this is a visual comparison of observed values only.
    lower_better_rows = {5, 7, 8, 9, 10, 11, 12, 13}
    higher_better_rows = {4, 6}
    for r in range(2, 14):
        a, b = summary_ws.cell(r, 2).value, summary_ws.cell(r, 3).value
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            if a == b:
                continue
            if r in lower_better_rows:
                summary_ws.cell(r, 2 if a < b else 3).fill = PatternFill("solid", fgColor=green)
                summary_ws.cell(r, 3 if a < b else 2).fill = PatternFill("solid", fgColor=red)
            elif r in higher_better_rows:
                summary_ws.cell(r, 2 if a > b else 3).fill = PatternFill("solid", fgColor=green)
                summary_ws.cell(r, 3 if a > b else 2).fill = PatternFill("solid", fgColor=red)

    detail_headers = [
        "Run ID", "Pipeline", "Benchmark ID", "Question Type", "Question",
        "Reference Answer", "Actual Answer", "Status", "Top-k Requested",
        "Retrieved Count", "Retrieved Items / Evidence (JSON)",
        "Answer-Reference Cosine Similarity (diagnostic only)",
        "Retrieval Seconds", "Generation Seconds", "End-to-End Seconds",
        "Prompt Tokens", "Completion Tokens", "Total Tokens", "Usage Available",
        "Error", "Timestamp UTC"
    ]
    detail_ws.append(detail_headers)
    for r in rows:
        detail_ws.append([
            r.get("run_id"), r.get("pipeline"), r.get("benchmark_id"),
            r.get("question_type"), r.get("question"), r.get("reference_answer"),
            r.get("answer"), r.get("status"), r.get("top_k_requested"),
            r.get("retrieved_count"), r.get("retrieved_items_json"),
            r.get("answer_reference_cosine_similarity"),
            r.get("retrieval_seconds"), r.get("generation_seconds"),
            r.get("end_to_end_seconds"), r.get("prompt_tokens"),
            r.get("completion_tokens"), r.get("total_tokens"),
            r.get("usage_available"), r.get("error"), r.get("timestamp_utc")
        ])
    style_header(detail_ws)
    for row_idx in range(2, detail_ws.max_row + 1):
        status = detail_ws.cell(row_idx, 8).value
        color = green if status in ("success", "success_no_context") else red
        detail_ws.cell(row_idx, 8).fill = PatternFill("solid", fgColor=color)
        for col_idx in (5, 6, 7, 11, 19):
            detail_ws.cell(row_idx, col_idx).alignment = Alignment(wrap_text=True, vertical="top")
    detail_ws.column_dimensions["E"].width = 42
    detail_ws.column_dimensions["F"].width = 42
    detail_ws.column_dimensions["G"].width = 42
    detail_ws.column_dimensions["K"].width = 55
    detail_ws.column_dimensions["S"].width = 40

    # Category summaries are derived only from observed run rows.
    category_ws.append([
        "Question Type", "Pipeline", "Attempted", "Successful", "Failed",
        "Mean Retrieval Seconds", "Mean Generation Seconds",
        "Mean End-to-End Seconds", "Mean Retrieved Items",
        "Total Tokens (actual usage only)", "Usage Metadata Responses"
    ])
    categories = sorted({str(r.get("question_type")) for r in rows})
    for category in categories:
        for system in systems:
            subset = [r for r in rows if str(r.get("question_type")) == category and r["pipeline"] == system]
            ok = [r for r in subset if r["status"] in ("success", "success_no_context")]
            usage = [r for r in subset if r["usage_available"]]
            category_ws.append([
                category, system, len(subset),
                len(ok), sum(r["status"] == "failed" for r in subset),
                mean_or_blank([r["retrieval_seconds"] for r in ok]),
                mean_or_blank([r["generation_seconds"] for r in ok]),
                mean_or_blank([r["end_to_end_seconds"] for r in ok]),
                mean_or_blank([r["retrieved_count"] for r in ok]),
                sum(r["total_tokens"] for r in usage if r["total_tokens"] is not None) if usage else None,
                len(usage)
            ])
    style_header(category_ws)

    # Human/expert evidence review. Blank fields intentionally remain blank.
    quality_ws.append([
        "Pipeline", "Benchmark ID", "Question Type", "Question", "Reference Answer",
        "Actual Answer", "Retrieved Evidence (JSON)", "Correctness (expert review)",
        "Completeness (expert review)", "Hallucination Finding (expert review)",
        "Retrieval Relevance (expert review)", "Abstention Outcome (expert review)",
        "Evidence / Reviewer Notes"
    ])
    for r in rows:
        quality_ws.append([
            r.get("pipeline"), r.get("benchmark_id"), r.get("question_type"),
            r.get("question"), r.get("reference_answer"), r.get("answer"),
            r.get("retrieved_items_json"), None, None, None, None, None, None
        ])
    style_header(quality_ws)
    for row_idx in range(2, quality_ws.max_row + 1):
        for col_idx in range(8, 14):
            quality_ws.cell(row_idx, col_idx).fill = PatternFill("solid", fgColor=amber)
        for col_idx in (4, 5, 6, 7, 13):
            quality_ws.cell(row_idx, col_idx).alignment = Alignment(wrap_text=True, vertical="top")
    quality_ws.column_dimensions["D"].width = 38
    quality_ws.column_dimensions["E"].width = 38
    quality_ws.column_dimensions["F"].width = 38
    quality_ws.column_dimensions["G"].width = 48
    quality_ws.column_dimensions["M"].width = 38

    for ws in wb.worksheets:
        ws.sheet_view.showGridLines = False
        ws.freeze_panes = ws.freeze_panes or "A2"
        autosize(ws)
    # Reapply widths after autosizing for long-text columns.
    detail_ws.column_dimensions["E"].width = 42
    detail_ws.column_dimensions["F"].width = 42
    detail_ws.column_dimensions["G"].width = 42
    detail_ws.column_dimensions["K"].width = 55
    quality_ws.column_dimensions["D"].width = 38
    quality_ws.column_dimensions["E"].width = 38
    quality_ws.column_dimensions["F"].width = 38
    quality_ws.column_dimensions["G"].width = 48
    quality_ws.column_dimensions["M"].width = 38

    wb.save(path)
    return path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=10,
                        help="Same top-k for both systems; default 10 matches the app slider.")
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    args = parser.parse_args()
    if not 3 <= args.top_k <= 30:
        parser.error("--top-k must be between 3 and 30, matching the Streamlit slider.")
    benchmark_path = args.benchmark if args.benchmark.is_absolute() else ROOT / args.benchmark
    benchmark = read_benchmark(benchmark_path)
    if not APP_FILE.is_file():
        raise FileNotFoundError(f"Place this evaluator beside streamlit_app.py: {APP_FILE}")

    print(f"Benchmark questions: {len(benchmark)}")
    print(f"Same top-k for both systems: {args.top_k}")
    ns = load_pipeline_namespace()
    deps = ns["load_pipeline_dependencies"]()
    for key in ("embedding_model", "rag_collection", "wiki_collection", "azure_client"):
        if key not in deps:
            raise RuntimeError(f"load_pipeline_dependencies() did not return '{key}'.")

    print(f"Actual RAG collection count: {deps['rag_collection'].count()}")
    print(f"Actual Wiki collection count: {deps['wiki_collection'].count()}")
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    rows = []
    total = len(benchmark) * 2
    n = 0
    # One actual run per benchmark question per system; no automatic retries.
    for item in benchmark:
        for system in ("RAG", "WikiLLM"):
            n += 1
            print(f"[{n}/{total}] {system}, id={item['id']}: {str(item['question'])[:80]}")
            result = evaluate_one(system, item, args.top_k, ns, deps, run_id)
            rows.append(result)
            print(f"  {result['status']} | retrieved={result['retrieved_count']} | "
                  f"retrieval_s={result['retrieval_seconds']} | "
                  f"generation_s={result['generation_seconds']} | tokens={result['total_tokens']}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_file = OUTPUT_DIR / f"pipeline_evaluation_{run_id}.json"
    csv_file = OUTPUT_DIR / f"pipeline_evaluation_{run_id}.csv"
    summary_file = OUTPUT_DIR / f"pipeline_evaluation_summary_{run_id}.json"
    json_file.write_text(json.dumps(rows, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with csv_file.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "run_id": run_id,
        "benchmark_questions": len(benchmark),
        "planned_executions": total,
        "actual_executions": len(rows),
        "note": "No correctness scores are generated. Token values come only from Azure response usage. Null means unavailable.",
        "systems": {}
    }
    for system in ("RAG", "WikiLLM"):
        sr = [r for r in rows if r["pipeline"] == system]
        ok = [r for r in sr if r["status"] in ("success", "success_no_context")]
        with_usage = [r for r in sr if r["usage_available"]]
        def mean(values):
            return statistics.mean(values) if values else None
        summary["systems"][system] = {
            "planned": len(benchmark),
            "attempted": len(sr),
            "successful": len(ok),
            "failed": sum(r["status"] == "failed" for r in sr),
            "responses_with_usage_metadata": len(with_usage),
            "prompt_tokens_total": sum(r["prompt_tokens"] for r in with_usage if r["prompt_tokens"] is not None) if with_usage else None,
            "completion_tokens_total": sum(r["completion_tokens"] for r in with_usage if r["completion_tokens"] is not None) if with_usage else None,
            "total_tokens_total": sum(r["total_tokens"] for r in with_usage if r["total_tokens"] is not None) if with_usage else None,
            "mean_retrieval_seconds_successful": mean([r["retrieval_seconds"] for r in ok if r["retrieval_seconds"] is not None]),
            "mean_generation_seconds_successful": mean([r["generation_seconds"] for r in ok if r["generation_seconds"] is not None]),
            "mean_end_to_end_seconds_successful": mean([r["end_to_end_seconds"] for r in ok if r["end_to_end_seconds"] is not None]),
            "latency_sample_counts": {
                "retrieval": sum(r["retrieval_seconds"] is not None for r in ok),
                "generation": sum(r["generation_seconds"] is not None for r in ok),
                "end_to_end": sum(r["end_to_end_seconds"] is not None for r in ok),
            }
        }
    summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    excel_file = write_excel_report(rows, run_id, len(benchmark))
    print("\nFinished. Output files:")
    print(json_file)
    print(csv_file)
    print(summary_file)
    print(excel_file)
    print("\nNo AI correctness scores are included. Compare the recorded answers with reference_answer.")

if __name__ == "__main__":
    main()
