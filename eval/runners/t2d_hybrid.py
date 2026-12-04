"""Evaluate the fixed T2D corpus against an already running Milvus index."""

import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter
from urllib.parse import urlsplit

from eval.core import BACKEND_ROOT, DATASET_DIR, PROJECT_ROOT, RUNS_DIR, build_run_id, load_json, save_json, utc_now_iso
from eval.metrics.retrieval import calculate_evidence_metrics, percentile
from eval.runners.retrieval import select_cases


DATASET = DATASET_DIR / "t2d_hybrid"
PDF_DIR = PROJECT_ROOT / "runtime" / "eval" / "t2d_hybrid" / "pdfs"
CONTEXT_K = 5
CANDIDATE_K = CONTEXT_K * 5


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def save_case(run_dir, result):
    path = run_dir / "cases" / f"{result['case_id']}.json"
    temporary = path.with_suffix(".tmp")
    save_json(result, temporary)
    temporary.replace(path)


def freeze_scope(database, kb_name, manifest, collection):
    expected = {row["sha256"]: row for row in manifest}
    matches = []
    for kb in database.knowledge_bases.find({"name": kb_name}, {"user_id": 1}):
        documents = list(database.pdf_reviews.find({
            "user_id": kb["user_id"], "active_review_index.kb_id": kb["_id"],
            "active_review_index.collection": collection,
        }, {"filename": 1, "source_sha256": 1, "status": 1, "cleaned_revision_id": 1, "active_review_index": 1}))
        if len(documents) != len(expected) or {doc["source_sha256"] for doc in documents} != expected.keys():
            continue
        if any(
            doc["status"] != "published"
            or not doc["active_review_index"].get("generation_id")
            or doc["active_review_index"]["cleaned_revision_id"] != doc["cleaned_revision_id"]
            for doc in documents
        ):
            continue
        matches.append((kb["user_id"], kb["_id"], sorted(documents, key=lambda doc: doc["_id"])))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one '{kb_name}' KB with exactly the manifest and its published generations")
    return matches[0]


@lru_cache(maxsize=128)
def page_text(path: Path, page_number: int) -> str:
    import fitz

    with fitz.open(path) as pdf:
        return pdf[page_number - 1].get_text()


def scoring_candidates(rows, document_by_id):
    results = []
    for row in rows:
        document = document_by_id[row["document_id"]]
        pages = row["pages"]
        candidate = {
            "document_key": document["document_key"],
            "page_number": pages[0] if pages else None,
            "text": row["text"],
        }
        if len(pages) > 1:
            candidate["page_texts"] = {
                page: page_text(PDF_DIR / document["filename"], page) for page in pages
            }
        results.append(candidate)
    return results


def summarize(rows):
    successful = [row for row in rows if "metrics" in row]
    answerable = [row for row in successful if row["answerable"]]
    cross_document = [row for row in answerable if row["cross_document"]]
    stages = {}
    if answerable:
        for stage, sample in answerable[0]["metrics"].items():
            stages[stage] = {
                key: mean(row["metrics"][stage][key] for row in answerable)
                for key in sample if key.startswith(("evidence_hit_rate_", "evidence_recall_", "evidence_mrr_", "evidence_ndcg_"))
                and (stage != "union" or key.startswith("evidence_recall_"))
            }
            if cross_document and stage in {"rrf5", "context5"}:
                stages[stage]["cross_document_full_evidence_rate_at_5"] = mean(
                    row["metrics"][stage]["evidence_recall_at_5"] == 1 for row in cross_document
                )
    groups = {}
    for name, cases in (
        ("single_document", [row for row in answerable if not row["cross_document"]]),
        ("cross_document", cross_document),
    ):
        groups[name] = {"n": len(cases), **({
            "rrf_recall_at_5": mean(row["metrics"]["rrf5"]["evidence_recall_at_5"] for row in cases),
            "context_recall_at_5": mean(row["metrics"]["context5"]["evidence_recall_at_5"] for row in cases),
        } if cases else {})}
    tags = {}
    for tag in sorted({tag for row in answerable for tag in row["tags"]}):
        tagged = [row for row in answerable if tag in row["tags"]]
        tags[tag] = {
            "n": len(tagged),
            "rrf_recall_at_5": mean(row["metrics"]["rrf5"]["evidence_recall_at_5"] for row in tagged),
            "context_recall_at_5": mean(row["metrics"]["context5"]["evidence_recall_at_5"] for row in tagged),
        }
    misses = {
        "union_missing_evidence": [
            row["case_id"] for row in answerable if row["metrics"]["union"]["evidence_recall_at_40"] < 1
        ],
        "rrf_top5_loses_evidence": [
            row["case_id"] for row in answerable
            if row["metrics"]["union"]["evidence_recall_at_40"] > row["metrics"]["rrf5"]["evidence_recall_at_5"]
        ],
        "rerank_and_filter_lose_parent_evidence": [
            row["case_id"] for row in answerable
            if row["metrics"]["parent_rrf5"]["evidence_recall_at_5"] > row["metrics"]["context5"]["evidence_recall_at_5"]
        ],
    }
    latencies = {}
    for key in sorted({key for row in rows for key in row.get("latency_ms", {})}):
        values = [row["latency_ms"][key] for row in rows if key in row.get("latency_ms", {})]
        latencies[key] = {"n": len(values), "p50": percentile(values, 0.50), "p95": percentile(values, 0.95)}
    return {
        "attempted": len(rows), "retrieval_completed": len(successful), "answerable_evaluated": len(answerable),
        "run_errors": dict(Counter(row["error"] for row in rows if row.get("error"))),
        "generation_completed": sum(row.get("answer") is not None for row in rows),
        "no_answer_cases": [row["case_id"] for row in rows if not row["answerable"]],
        "ranking_metrics": stages, "by_scope": groups, "by_tag": tags, "misses": misses, "latency_ms": latencies,
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kb-name", default="test")
    parser.add_argument("--milvus-url", help="URL of an already running Milvus listener")
    parser.add_argument("--case-id", action="append", dest="case_ids")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--single-document", action="store_true", help="Restrict each eligible case to its selected PDF")
    scope.add_argument("--cross-document", action="store_true", help="Restrict each cross-document case to its selected PDFs")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--cpu-threads", type=int, help="Override CPU threads for the evaluation's reranker")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--generate-from", type=Path, help="Generate answers from the frozen context of a completed retrieval run")
    source.add_argument("--resume", type=Path, help="Continue an interrupted retrieval-only run without repeating completed cases")
    return parser.parse_args()


def resume_retrieval(run_dir, previous, current, cases):
    if not previous["retrieval_only"] or not current["retrieval_only"]:
        raise ValueError("Resume requires a retrieval-only run and --retrieval-only")
    for key, value in current.items():
        if key not in {"implementation_sha256", "retrieval_batches"} and previous.get(key) != value:
            raise ValueError(f"Cannot resume: frozen setting changed: {key}")
    runner = "eval/runners/t2d_hybrid.py"
    for path, digest in previous["implementation_sha256"].items():
        if path != runner and current["implementation_sha256"].get(path) != digest:
            raise ValueError(f"Cannot resume: frozen implementation changed: {path}")
    rows, pending = [], []
    for case in cases:
        path = run_dir / "cases" / f"{case['case_id']}.json"
        if not path.is_file():
            pending.append(case)
            continue
        result = load_json(path)
        if result["case_id"] != case["case_id"] or result["question"] != case["question"]:
            raise ValueError(f"Saved case does not match frozen dataset: {case['case_id']}")
        if "error" in result or "metrics" not in result:
            pending.append(case)
        else:
            rows.append(result)
    return rows, pending


def generate_for_case(case, result):
    from services.chat_service import NO_SOURCE_ANSWER, normalize_generated_answer
    from services.llm_service import generate_answer
    from services.prompt_service import build_rag_prompt

    saved = result["candidates"]["context"]
    context = [{"元数据": row["metadata"], "文本块": row["text"]} for row in saved]
    started = perf_counter()
    try:
        answer = generate_answer(build_rag_prompt(case["question"], context), operation="answer") if context else NO_SOURCE_ANSWER
        result["answer"] = normalize_generated_answer(answer)
    finally:
        result["latency_ms"]["generation"] = (perf_counter() - started) * 1000


def judge_row(case, result):
    return {
        "case_id": case["case_id"], "query": case["question"], "answerable": case["answerable"],
        "reference_answer": case["reference_answer"], "status": "success" if result["answer"] is not None else "error",
        "actual": {"answer": result["answer"], "sources": result.get("candidates", {}).get("context", [])},
    }


def generate_from_run(source, cases):
    from config import ANSWER_LLM_MODEL, ANSWER_LLM_PROVIDER

    config = load_json(source / "config.json")
    summary = load_json(source / "summary.json")
    if summary["run_errors"] or not summary["index_scope_unchanged"]:
        raise ValueError("The source run must have completed against a stable index")
    if config["cases_sha256"] != file_hash(DATASET / "single_turn.json"):
        raise ValueError("The question set differs from the source run")
    prompt_path = "medrag/backend/prompts/qa_prompt.txt"
    if config["implementation_sha256"][prompt_path] != file_hash(PROJECT_ROOT / prompt_path):
        raise ValueError("The QA prompt differs from the source run")
    if config["answer_model"] != ANSWER_LLM_MODEL:
        raise ValueError("The configured answer model differs from the source run")
    if not set(case["case_id"] for case in cases) <= set(config["case_ids"]):
        raise ValueError("Select only cases included in the source run")
    output = RUNS_DIR / "t2d_hybrid" / build_run_id("generation")
    config.update(
        source_run=str(source.resolve()), retrieval_only=False, answer_provider=ANSWER_LLM_PROVIDER,
        case_ids=[case["case_id"] for case in cases],
    )
    print(f"Run: {output}", flush=True)
    save_json(config, output / "config.json")
    rows = []
    judge_input = []
    for case in cases:
        result = load_json(source / "cases" / f"{case['case_id']}.json")
        result["answer"] = None
        try:
            generate_for_case(case, result)
        except Exception as error:
            result["error"] = f"generation:{type(error).__name__}"
        rows.append(result)
        judge_input.append(judge_row(case, result))
        save_case(output, result)
        print(case["case_id"], result.get("error", "ok"), flush=True)
    save_json({"run_id": output.name, "config": config, "results": judge_input}, output / "results.json")
    summary = summarize(rows)
    save_json(summary, output / "summary.json")
    if summary["run_errors"]:
        raise SystemExit(1)


def main():
    args = parse_args()
    sys.path.insert(0, str(BACKEND_ROOT))
    cases = load_json(DATASET / "single_turn.json")["cases"]
    if args.generate_from:
        source_config = load_json(args.generate_from / "config.json")
        generate_from_run(args.generate_from, select_cases(cases, args.case_ids or source_config["case_ids"]))
        return
    if args.resume and args.case_ids:
        raise ValueError("Resume uses the original run's case list")
    previous = load_json(args.resume / "config.json") if args.resume else None
    single_document = args.single_document or bool(previous and previous.get("single_document"))
    cross_document = args.cross_document or bool(previous and previous.get("cross_document"))
    if single_document and cross_document:
        raise ValueError("Resume must use the original document scope")
    if single_document:
        cases = [case for case in cases if case.get("document_key") and not case.get("document_keys")]
    if cross_document:
        cases = [case for case in cases if len(case.get("document_keys") or []) > 1]
    from config import ANSWER_LLM_MODEL, EMBEDDING_MODEL, EVIDENCE_RERANK_MIN_SCORE, MILVUS_COLLECTION, MILVUS_URI
    from services import milvus_child_store, review_retrieval_service
    from services.embedding_service import get_embedding
    from services.evidence_filter_service import filter_relevant_evidence
    from services.retrieval_fusion_service import reciprocal_rank_fusion
    import torch

    if args.cpu_threads is not None:
        if args.cpu_threads < 1:
            raise ValueError("--cpu-threads must be positive")
        torch.set_num_threads(args.cpu_threads)
    from services.rerank_service import rerank_chunks

    endpoint = args.milvus_url or MILVUS_URI
    if urlsplit(endpoint).scheme not in {"http", "https"} or not urlsplit(endpoint).hostname:
        raise ValueError("Pass --milvus-url for a running local Milvus listener. This runner does not start Milvus.")
    if os.name == "nt" and args.milvus_url and MILVUS_URI.lower().endswith(".db") and "://" not in MILVUS_URI:
        os.environ["DOCRAG_SHARED_MILVUS_URI"] = endpoint
    else:
        milvus_child_store.MILVUS_URI = endpoint
    database = review_retrieval_service.read_database()
    manifest = load_json(DATASET / "documents.json")
    cases = select_cases(cases, previous["case_ids"] if previous else args.case_ids)
    for document in manifest:
        if file_hash(PDF_DIR / document["filename"]) != document["sha256"]:
            raise ValueError(f"PDF hash mismatch: {document['filename']}")
    owner, kb_id, documents = freeze_scope(database, args.kb_name, manifest, MILVUS_COLLECTION)
    by_hash = {row["sha256"]: row for row in manifest}
    by_id = {row["_id"]: by_hash[row["source_sha256"]] for row in documents}
    by_key = {by_id[row["_id"]]["document_key"]: row for row in documents}
    generations = {
        by_id[row["_id"]]["document_key"]: {
            "document_id": row["_id"], **{
                field: row["active_review_index"].get(field) for field in (
                    "generation_id", "cleaned_revision_id", "fingerprint", "chunk_strategy",
                    "parent_count", "child_count",
                )
            },
        }
        for row in documents
    }
    run_kind = "retrieval" if args.retrieval_only else "qa"
    if single_document:
        run_kind = f"single-document-{run_kind}"
    elif cross_document:
        run_kind = f"cross-document-selected-{run_kind}"
    run_dir = args.resume.resolve() if args.resume else RUNS_DIR / "t2d_hybrid" / build_run_id(run_kind)
    config = {
        "kb_name": args.kb_name, "kb_id": kb_id, "case_ids": [case["case_id"] for case in cases],
        "manifest_sha256": file_hash(DATASET / "documents.json"), "cases_sha256": file_hash(DATASET / "single_turn.json"),
        "generations": generations, "embedding_model": EMBEDDING_MODEL, "answer_model": ANSWER_LLM_MODEL,
        "evidence_rerank_min_score": EVIDENCE_RERANK_MIN_SCORE, "query_rewrite": False,
        "reranker_cpu_threads": torch.get_num_threads(),
        "route_k": review_retrieval_service.ROUTE_LIMIT, "candidate_k": CANDIDATE_K, "context_k": CONTEXT_K,
        "rrf_k": 60, "retrieval_only": args.retrieval_only,
        "implementation_sha256": {
            path: file_hash(PROJECT_ROOT / path) for path in (
                "eval/runners/t2d_hybrid.py", "eval/metrics/retrieval.py",
                "medrag/backend/services/review_retrieval_service.py",
                "medrag/backend/services/retrieval_fusion_service.py",
                "medrag/backend/services/rerank_service.py", "medrag/backend/prompts/qa_prompt.txt",
            )
        },
    }
    if single_document:
        config["single_document"] = True
    elif cross_document:
        config["cross_document"] = True
    rows = []
    if previous:
        rows, cases = resume_retrieval(run_dir, previous, config, cases)
        config, current_hashes = previous, config["implementation_sha256"]
        print(f"Resume: {len(rows)} saved, {len(cases)} pending", flush=True)
    else:
        current_hashes = config["implementation_sha256"]
    if cases:
        config.setdefault("retrieval_batches", []).append({
            "started_at": utc_now_iso(), "case_ids": [case["case_id"] for case in cases],
            "runner_sha256": current_hashes["eval/runners/t2d_hybrid.py"],
            "https_proxy_configured": bool(os.environ.get("HTTPS_PROXY")),
        })
    save_json(config, run_dir / "config.json")
    print(f"Run: {run_dir}", flush=True)

    def retrieve(question, result, selected_documents):
        latency = result["latency_ms"]
        started = perf_counter()
        vector = get_embedding(question)
        latency["embedding"] = (perf_counter() - started) * 1000
        started = perf_counter()
        diagnostics = result["route_diagnostics"]
        rankings = review_retrieval_service.review_child_rankings(owner, selected_documents, question, vector, diagnostics=diagnostics)
        latency["milvus_total"] = (perf_counter() - started) * 1000
        latency.update({name: details["elapsed_ms"] for name, details in diagnostics.items()})
        result["candidate_counts"] = {name: len(hits) for name, hits in rankings.items()}
        result["candidates"] = {
            name: [{**hit, "pages": sorted({anchor["page"] for anchor in hit["source_anchors"]})} for hit in hits]
            for name, hits in rankings.items()
        }
        if set(rankings) != {"dense", "sparse"}:
            raise RuntimeError("An evaluation retrieval route did not complete")
        dense, sparse = result["candidates"]["dense"], result["candidates"]["sparse"]
        started = perf_counter()
        fused = reciprocal_rank_fusion({"dense": dense, "sparse": sparse}, limit=2 * review_retrieval_service.ROUTE_LIMIT)
        latency["rrf"] = (perf_counter() - started) * 1000
        result["candidates"]["rrf"] = fused
        started = perf_counter()
        parents = review_retrieval_service.expand_review_parents(owner, selected_documents, fused)[:CANDIDATE_K]
        parent_pages = {
            row["_id"]: sorted({anchor["page"] for anchor in row["source_anchors"]})
            for row in database.pdf_review_parent_chunks.find({
                "user_id": owner, "_id": {"$in": [parent["chunk_id"] for parent in parents]},
            }, {"source_anchors": 1})
        }
        latency["parent_expansion"] = (perf_counter() - started) * 1000
        started = perf_counter()
        context = filter_relevant_evidence(rerank_chunks(question, parents, CONTEXT_K)) if parents else []
        latency["rerank_and_filter"] = (perf_counter() - started) * 1000
        def with_parent_pages(parent):
            return {
                "chunk_id": parent["chunk_id"], "text": parent["文本块"],
                "document_id": parent["元数据"]["document_id"], "pages": parent_pages[parent["chunk_id"]],
                "citation_page": parent["元数据"]["page_number"], "metadata": parent["元数据"],
                "rerank_score": parent.get("rerank_score"), "rrf_score": parent["rrf_score"],
            }
        result["candidates"]["parents"] = [with_parent_pages(parent) for parent in parents]
        result["candidates"]["context"] = [with_parent_pages(parent) for parent in context]

    judge_input = []
    for case in cases:
        case_started = perf_counter()
        question = case["question"]
        result = {
            "case_id": case["case_id"], "question": question, "answerable": case["answerable"],
            "cross_document": bool(case.get("document_keys")), "tags": case.get("tags", []),
            "latency_ms": {}, "route_diagnostics": {}, "answer": None,
        }
        selected_documents = documents
        if single_document:
            result["scope_document_key"] = case["document_key"]
            selected_documents = [by_key[case["document_key"]]]
        elif cross_document:
            result["scope_document_keys"] = list(case["document_keys"])
            selected_documents = [by_key[key] for key in result["scope_document_keys"]]
        stage = "retrieval"
        try:
            retrieve(question, result, selected_documents)
            candidates = {key: scoring_candidates(value, by_id) for key, value in result["candidates"].items()}
            result["metrics"] = {
                label: calculate_evidence_metrics(case["gold_evidence"], candidates[source], k)
                for label, source, k in (
                    ("dense20", "dense", 20), ("sparse20", "sparse", 20),
                    ("dense5", "dense", 5), ("sparse5", "sparse", 5),
                    ("union", "rrf", 40), ("rrf3", "rrf", 3), ("rrf5", "rrf", 5),
                    ("rrf15", "rrf", 15), ("parent_rrf5", "parents", 5), ("context5", "context", 5),
                )
            }
            if not args.retrieval_only:
                stage = "generation"
                generate_for_case(case, result)
        except Exception as error:
            result["error"] = f"{stage}:{type(error).__name__}"
            if stage == "retrieval":
                result["route_diagnostics"]["failed_stage"] = stage
        result["latency_ms"]["case_wall_time"] = (perf_counter() - case_started) * 1000
        rows.append(result)
        save_case(run_dir, result)
        if not args.retrieval_only:
            judge_input.append(judge_row(case, result))
        print(case["case_id"], result.get("error", "ok"), result.get("candidate_counts", {}), flush=True)
    summary = summarize(sorted(rows, key=lambda row: row["case_id"]))
    if previous:
        summary["latency_by_completed_batch_ms"] = []
        remaining = {row["case_id"]: row for row in rows}
        for batch in reversed(config["retrieval_batches"]):
            batch_rows = [remaining.pop(case_id) for case_id in batch["case_ids"] if case_id in remaining]
            if batch_rows:
                summary["latency_by_completed_batch_ms"].append(summarize(batch_rows)["latency_ms"])
        if remaining:
            summary["latency_by_completed_batch_ms"].append(summarize(list(remaining.values()))["latency_ms"])
        summary["latency_by_completed_batch_ms"].reverse()
    summary["index_scope_unchanged"] = (owner, kb_id, documents) == freeze_scope(
        database, args.kb_name, manifest, MILVUS_COLLECTION,
    )
    save_json(summary, run_dir / "summary.json")
    if judge_input:
        save_json({"run_id": run_dir.name, "config": config, "results": judge_input}, run_dir / "results.json")
    if summary["run_errors"] or not summary["index_scope_unchanged"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
