"""Pilot query decomposition using the fixed T2D cross-document questions."""

import argparse
from collections import defaultdict
import os
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter
from urllib.parse import urlsplit

from eval.core import BACKEND_ROOT, RUNS_DIR, build_run_id, load_json, save_json
from eval.metrics.retrieval import calculate_evidence_metrics, percentile
from eval.runners.t2d_hybrid import DATASET, file_hash, freeze_scope, save_case, scoring_candidates


# Split only the subjects and constraints in the original questions.
# These queries are an experimental input, not a production routing policy.
SUBQUERIES = {
    "T2D-027": ["SUGAR-DM-HF 试验中改善的左室影像指标及效应值",
                "DAPA-LVH 试验中改善的左室影像指标及效应值"],
    "T2D-028": ["GLoW 试验 12 个月 HbA1c 组间差异及显著性",
                "每月模拟禁食饮食的基层试验 12 个月 HbA1c 组间差异及显著性"],
    "T2D-029": ["普通成人全自动闭环交叉试验闭环期，研究定义的目标血糖范围内时间",
                "需要透析的成人全自动闭环交叉试验闭环期，研究定义的目标血糖范围内时间"],
    "T2D-030": ["手机上传自测血糖并获医生反馈的研究，额外 HbA1c 降幅及时间点",
                "低碳水营养辅导加 CGM 的研究，额外 HbA1c 降幅及时间点"],
    "T2D-031": ["限时进食的正常血糖时间", "地中海饮食的 IL-6", "低能量全代餐的体重"],
    "T2D-032": ["实时 FGM 试验的血糖目标范围指标变化及对照",
                "透析全自动闭环试验的血糖目标范围指标变化及对照"],
}


def interleave(groups, limit):
    """Give each subject a turn, deduplicating shared parents across subjects."""
    result = {}
    for rank in range(max(map(len, groups), default=0)):
        for group in groups:
            if rank < len(group):
                row = group[rank]
                result.setdefault(row["chunk_id"], row)
            if len(result) == limit:
                return list(result.values())
    return list(result.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--milvus-url", required=True)
    args = parser.parse_args()
    endpoint = urlsplit(args.milvus_url)
    if endpoint.scheme != "http" or endpoint.hostname != "127.0.0.1" or not endpoint.port:
        parser.error("Pass the already running local Milvus URL")
    os.environ["DOCRAG_SHARED_MILVUS_URI"] = args.milvus_url
    sys.path.insert(0, str(BACKEND_ROOT))
    import torch
    from config import EMBEDDING_MODEL, EVIDENCE_RERANK_MIN_SCORE, MILVUS_COLLECTION
    from services import review_retrieval_service as review
    from services.embedding_service import get_embedding
    from services.evidence_filter_service import filter_relevant_evidence
    from services.retrieval_fusion_service import reciprocal_rank_fusion

    baseline = load_json(args.baseline / "config.json")
    if baseline["cases_sha256"] != file_hash(DATASET / "single_turn.json") or baseline["manifest_sha256"] != file_hash(DATASET / "documents.json"):
        raise ValueError("Evaluation inputs differ from the baseline")
    if (baseline["embedding_model"], baseline["evidence_rerank_min_score"], baseline["route_k"]) != (
        EMBEDDING_MODEL, EVIDENCE_RERANK_MIN_SCORE, review.ROUTE_LIMIT,
    ):
        raise ValueError("Retrieval configuration differs from the baseline")
    torch.set_num_threads(baseline["reranker_cpu_threads"])
    from services.rerank_service import rerank_chunks

    manifest = load_json(DATASET / "documents.json")
    cases = load_json(DATASET / "single_turn.json")["cases"]
    database = review.read_database()
    owner, kb_id, documents = freeze_scope(database, baseline["kb_name"], manifest, MILVUS_COLLECTION)
    by_hash = {row["sha256"]: row for row in manifest}
    by_id = {row["_id"]: by_hash[row["source_sha256"]] for row in documents}
    frozen_ids = {
        row["_id"]: row["active_review_index"]["generation_id"] for row in documents
    }
    if kb_id != baseline["kb_id"] or frozen_ids != {
        row["document_id"]: row["generation_id"] for row in baseline["generations"].values()
    }:
        raise ValueError("Active generations differ from the baseline")

    output = RUNS_DIR / "t2d_hybrid" / build_run_id("cross-document")
    save_json({"baseline": str(args.baseline.resolve()), "subqueries": SUBQUERIES,
               "context_k": baseline["context_k"], "candidate_k_per_subject": baseline["candidate_k"]},
              output / "config.json")
    print(f"Run: {output}", flush=True)
    rows = []
    for case in cases:
        case_id = case["case_id"]
        if case_id not in SUBQUERIES:
            continue
        started = perf_counter()
        groups, expanded = [], {}
        union = {}
        for query in SUBQUERIES[case_id]:
            rankings = review.review_child_rankings(owner, documents, query, get_embedding(query))
            if set(rankings) != {"dense", "sparse"}:
                raise RuntimeError(f"A retrieval route failed for {case_id}")
            fused = reciprocal_rank_fusion(rankings, limit=2 * review.ROUTE_LIMIT)
            for hit in fused:
                union.setdefault(hit["chunk_id"], {
                    **hit, "pages": sorted({anchor["page"] for anchor in hit["source_anchors"]}),
                })
            parents = review.expand_review_parents(owner, documents, fused)[:baseline["candidate_k"]]
            ranked = filter_relevant_evidence(rerank_chunks(query, parents, baseline["context_k"])) if parents else []
            groups.append(ranked)
            expanded[query] = [row["chunk_id"] for row in ranked]
        selected = interleave(groups, baseline["context_k"])
        parent_pages = {
            row["_id"]: sorted({anchor["page"] for anchor in row["source_anchors"]})
            for row in database.pdf_review_parent_chunks.find({
                "user_id": owner, "_id": {"$in": [row["chunk_id"] for row in selected]},
            }, {"source_anchors": 1})
        }
        context = [{
            "chunk_id": row["chunk_id"], "document_id": row["元数据"]["document_id"],
            "text": row["文本块"], "pages": parent_pages[row["chunk_id"]], "metadata": row["元数据"],
        } for row in selected]
        evidence = case["gold_evidence"]
        metrics = calculate_evidence_metrics(evidence, scoring_candidates(context, by_id), baseline["context_k"])
        before = load_json(args.baseline / "cases" / f"{case_id}.json")
        recall_key = f"evidence_recall_at_{baseline['context_k']}"
        record = {
            "case_id": case_id, "subject_rankings": expanded, "context": context, "metrics": metrics,
            "baseline_context_recall": before["metrics"]["context5"][recall_key],
            "context_recall": metrics[recall_key],
            "candidate_union_recall": calculate_evidence_metrics(
                evidence, scoring_candidates(list(union.values()), by_id), max(1, len(union)),
            )[f"evidence_recall_at_{max(1, len(union))}"],
            "latency_ms": (perf_counter() - started) * 1000,
        }
        save_case(output, record)
        rows.append(record)
        print(case_id, record["baseline_context_recall"], "->", record["context_recall"], flush=True)
    if (owner, kb_id, documents) != freeze_scope(database, baseline["kb_name"], manifest, MILVUS_COLLECTION):
        raise RuntimeError("Active index changed during the pilot")
    save_json({
        "cases": [row["case_id"] for row in rows],
        "baseline_context_recall_mean": mean(row["baseline_context_recall"] for row in rows),
        "context_recall_mean": mean(row["context_recall"] for row in rows),
        "baseline_full_evidence_count": sum(row["baseline_context_recall"] == 1 for row in rows),
        "full_evidence_count": sum(row["context_recall"] == 1 for row in rows),
        "candidate_union_recall_mean": mean(row["candidate_union_recall"] for row in rows),
        "latency_p50_ms": percentile([row["latency_ms"] for row in rows], 0.5),
    }, output / "summary.json")


if __name__ == "__main__":
    main()
