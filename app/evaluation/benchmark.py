"""
app/evaluation/benchmark.py

Evaluation suite for the Text-to-SQL pipeline.
Runs a set of ground-truth QA pairs and computes:
- Execution Accuracy: % of generated SQL that runs without DB error
- Result Accuracy: % of generated SQL that returns the same rows as ground-truth SQL
- p95 Latency
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass
from typing import Any

from app.core.database import try_execute
from app.core.logging import get_logger
from app.correction.loop import run_correction_loop, MaxRetriesExceeded
from app.schema.retriever import get_schema_context

logger = get_logger(__name__)


@dataclass
class BenchmarkResult:
    id: str
    question: str
    expected_sql: str
    difficulty: str
    generated_sql: str = ""
    execution_success: bool = False
    result_match: bool = False
    latency_ms: float = 0.0
    attempts: int = 0
    error: str = ""


def _compare_results(expected: list[tuple], actual: list[tuple]) -> bool:
    """Compare two sets of DB rows, ignoring order."""
    # Convert tuples to strings for easier set comparison, as some DB types might not be hashable
    exp_set = {str(row) for row in expected}
    act_set = {str(row) for row in actual}
    return exp_set == act_set


def run_benchmark(qa_file_path: str) -> list[BenchmarkResult]:
    with open(qa_file_path, encoding="utf-8") as f:
        qa_pairs = json.load(f)

    logger.info("Starting benchmark with %d questions from %s", len(qa_pairs), qa_file_path)
    results = []

    for item in qa_pairs:
        qid = item.get("id", "unknown")
        question = item["question"]
        expected_sql = item["expected_sql"]
        difficulty = item.get("difficulty", "unknown")

        logger.info("Evaluating [%s] (Difficulty: %s): %s", qid, difficulty, question)

        result = BenchmarkResult(
            id=qid,
            question=question,
            expected_sql=expected_sql,
            difficulty=difficulty
        )

        try:
            # Execute expected SQL to get ground truth rows
            expected_qr, expected_err = try_execute(expected_sql)
            if expected_err:
                logger.error("Ground truth SQL failed for [%s]: %s", qid, expected_err)
                result.error = f"Ground truth failed: {expected_err}"
                results.append(result)
                continue
            
            # Run the pipeline
            start_time = time.perf_counter()
            schema_context = get_schema_context(question)
            
            try:
                pipeline_result = run_correction_loop(question=question, schema=schema_context)
                result.generated_sql = pipeline_result.sql
                result.execution_success = True
                result.attempts = pipeline_result.attempts
                
                # Compare rows
                result.result_match = _compare_results(expected_qr.rows, pipeline_result.query_result.rows)
                
            except MaxRetriesExceeded as e:
                result.generated_sql = e.last_sql
                result.execution_success = False
                result.error = e.last_error
                result.attempts = e.attempts
                
            result.latency_ms = (time.perf_counter() - start_time) * 1000

        except Exception as exc:
            logger.error("Unexpected error on [%s]: %s", qid, exc)
            result.error = str(exc)

        results.append(result)

    return results


def print_report(results: list[BenchmarkResult]):
    total = len(results)
    if total == 0:
        print("No results to report.")
        return

    exec_success = sum(1 for r in results if r.execution_success)
    res_match = sum(1 for r in results if r.result_match)
    
    latencies = [r.latency_ms for r in results if r.execution_success]
    p95_lat = statistics.quantiles(latencies, n=20)[18] if len(latencies) >= 20 else (max(latencies) if latencies else 0)
    avg_attempts = sum(r.attempts for r in results) / total

    print("\n" + "="*50)
    print("BENCHMARK REPORT")
    print("="*50)
    print(f"Total Queries:      {total}")
    print(f"Execution Accuracy: {exec_success / total * 100:.1f}% ({exec_success}/{total})")
    print(f"Result Accuracy:    {res_match / total * 100:.1f}% ({res_match}/{total})")
    print(f"p95 Latency:        {p95_lat:.0f} ms")
    print(f"Average Attempts:   {avg_attempts:.2f}")
    print("="*50)
    
    # Group by difficulty
    diffs = {}
    for r in results:
        diffs.setdefault(r.difficulty, []).append(r)
        
    for d, items in diffs.items():
        d_total = len(items)
        d_exec = sum(1 for i in items if i.execution_success)
        d_res = sum(1 for i in items if i.result_match)
        print(f"Difficulty: {d.upper()} ({d_total}) -> Exec: {d_exec/d_total*100:.0f}%, Result: {d_res/d_total*100:.0f}%")
        
    print("="*50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Text-to-SQL Benchmark")
    parser.add_argument("--qa-file", type=str, required=True, help="Path to JSON file with QA pairs")
    args = parser.parse_args()

    results = run_benchmark(args.qa_file)
    print_report(results)
