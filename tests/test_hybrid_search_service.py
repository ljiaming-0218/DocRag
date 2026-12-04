from unittest.mock import Mock

import pytest

from services import search_service as service
from services import review_retrieval_service as review
from services import comparison_query_service as comparison


def make_candidate(
    text: str,
    *,
    document_id: str = "document-1",
    chunk_index: int = 0,
    distance: float | None = 0.2,
) -> dict:
    return {
        "chunk_id": f"{document_id}-{chunk_index}",
        "文本块": text,
        "距离": distance,
        "元数据": {
            "document_id": document_id,
            "page_number": 1,
            "chunk_index": chunk_index,
        },
    }


def test_comparison_query_plan_accepts_only_supplied_document_numbers(monkeypatch):
    model = Mock(return_value='{"1":"trial A endpoint at 12 months","2":42,"3":"unknown doc"}')
    monkeypatch.setattr(comparison, "generate_answer", model)
    docs = [
        {"document_id": "left", "filename": "a.pdf", "opening": "Trial A"},
        {"document_id": "right", "filename": "b.pdf", "opening": "Trial B"},
    ]

    assert comparison.plan_comparison_queries("Compare 12-month endpoints", docs) == {
        "left": "trial A endpoint at 12 months"
    }
    assert model.call_args.kwargs["operation"] == "comparison_query"
    model.return_value = "not JSON"
    assert comparison.plan_comparison_queries("Compare 12-month endpoints", docs) == {}


def test_comparison_retrieval_targets_each_document_and_traces_fallback(monkeypatch):
    original = "分别给出两篇论文的十二个月结果"
    focused = "trial A adjusted HbA1c treatment effect at 12 months"
    overview = Mock(return_value=[make_candidate("Trial A abstract", document_id="left")])
    planner = Mock(return_value={"left": focused})
    retrieve = Mock(side_effect=lambda user, doc, query, k, generation: [
        make_candidate(f"{doc} methods", document_id=doc, chunk_index=1),
        make_candidate(f"{doc} outcome", document_id=doc, chunk_index=2),
    ])
    rerank = Mock(side_effect=lambda query, rows, k: list(reversed(rows))[:k])
    monkeypatch.setattr(service, "overview_candidates", overview)
    monkeypatch.setattr(service, "plan_comparison_queries", planner)
    monkeypatch.setattr(service, "retrieve_candidate_chunks", retrieve)
    monkeypatch.setattr(service, "rerank_chunks", rerank)
    monkeypatch.setattr(service, "filter_relevant_evidence", lambda rows: rows)
    generations = {"left": "gen-a", "right": "gen-b"}

    result = service.search_comparison_chunks_for_documents(
        "u", ["left", "right"], original, per_document_keep=1,
        index_generations=generations, document_filenames={"left": "a.pdf", "right": "b.pdf"},
    )

    overview.assert_called_once_with("u", ["left", "right"], generations)
    assert planner.call_args.args[1][0]["opening"] == "Trial A abstract"
    assert [call.args[1:] for call in retrieve.call_args_list] == [
        ("left", focused, 8, "gen-a"), ("left", original, 8, "gen-a"),
        ("right", original, 8, "gen-b"),
    ]
    assert [call.args[0] for call in rerank.call_args_list] == [focused, original]
    assert [source["chunk_id"] for source in result["sources"]] == ["left-2", "right-2"]
    trace = result["comparison_trace"]["left"]
    assert [row["chunk_id"] for row in trace["candidates"]] == ["left-1", "left-2"]
    assert [row["chunk_id"] for row in trace["reranked"]] == ["left-2", "left-1"]
    assert trace["selected_chunk_ids"] == ["left-2"]


def test_milvus_fuses_child_routes_once_before_parent_deduplication(monkeypatch):
    document = {"_id": "doc", "active_review_index": {"generation_id": "gen"}}

    def hit(child_id, parent_id, page):
        return {"entity": {
            "chunk_id": child_id, "parent_id": parent_id, "document_id": "doc",
            "generation_id": "gen", "text": child_id, "page_start": page,
            "page_end": page, "source_anchors": [{"page": page}],
        }}

    client = Mock()
    client.search.side_effect = [
        [[hit("dense-child", "parent-1", 1), hit("shared-child", "parent-1", 2)]],
        [[hit("shared-child", "parent-1", 2), hit("sparse-child", "parent-2", 3)]],
    ]
    parents = Mock()
    parents.find.return_value = [
        {"_id": parent_id, "document_id": "doc", "generation_id": "gen",
         "position": position, "section_path": [], "text": f"Context {position}"}
        for position, parent_id in enumerate(("parent-1", "parent-2"))
    ]
    monkeypatch.setattr(service, "RETRIEVAL_MODE", "milvus")
    monkeypatch.setattr(service, "active_reviews", Mock(return_value=[document]))
    monkeypatch.setattr(service, "get_embedding", Mock(return_value=[0.1]))
    monkeypatch.setattr(review.milvus, "connect", Mock(return_value=client))
    monkeypatch.setattr(review, "read_database", Mock(return_value={"pdf_review_parent_chunks": parents}))
    fuse = Mock(wraps=service.reciprocal_rank_fusion)
    monkeypatch.setattr(service, "reciprocal_rank_fusion", fuse)

    results = service.retrieve_candidate_chunks_for_documents("owner", ["doc"], "query", 2, {"doc": "gen"})

    assert [row["chunk_id"] for row in results] == ["parent-1", "parent-2"]
    assert results[0]["文本块"] == "Context 0"
    assert results[0]["rerank_text"] == "shared-child"
    assert results[0]["元数据"]["source_anchors"] == [{"page": 2}]
    assert results[0]["retrieval_sources"] == ["dense", "sparse"]
    assert results[1]["retrieval_routes"] == ["sparse"]
    assert [(call.kwargs["anns_field"], call.kwargs["limit"]) for call in client.search.call_args_list] == [
        ("dense", 20), ("sparse", 20),
    ]
    fuse.assert_called_once()
    assert set(fuse.call_args.args[0]) == {"dense", "sparse"}


def test_dense_mode_does_not_call_sparse_retrieval(monkeypatch):
    monkeypatch.setattr(service, "RETRIEVAL_MODE", "dense")
    monkeypatch.setattr(
        service,
        "get_embedding",
        Mock(return_value=[0.1]),
    )
    query_chunks = Mock(return_value={
        "ids": [["chunk-1"]],
        "documents": [["LoRA evidence"]],
        "distances": [[0.2]],
        "metadatas": [[{
            "document_id": "document-1",
            "page_number": 1,
            "chunk_index": 0,
        }]],
    })
    sparse_retrieval = Mock()
    monkeypatch.setattr(service, "query_chunks", query_chunks)
    monkeypatch.setattr(
        service,
        "retrieve_sparse_candidates",
        sparse_retrieval,
    )

    result = service.retrieve_candidate_chunks(
        "user-1",
        "document-1",
        "LoRA",
        10,
    )

    assert result[0]["chunk_id"] == "chunk-1"
    assert result[0]["dense_rank"] == 1
    assert result[0]["retrieval_sources"] == ["dense"]
    sparse_retrieval.assert_not_called()


def test_hybrid_search_fuses_candidates_then_reranks_once(monkeypatch):
    monkeypatch.setattr(service, "RETRIEVAL_MODE", "hybrid")
    dense = [make_candidate("dense evidence")]
    sparse = [
        make_candidate(
            "sparse evidence",
            document_id="document-2",
            distance=None,
        )
    ]
    fused = [*dense, *sparse]

    dense_retrieval = Mock(return_value=dense)
    sparse_retrieval = Mock(return_value=sparse)
    fusion = Mock(return_value=fused)
    rerank = Mock(side_effect=lambda _query, chunks, top_k: chunks[:top_k])
    monkeypatch.setattr(
        service,
        "retrieve_dense_candidate_chunks",
        dense_retrieval,
    )
    monkeypatch.setattr(
        service,
        "retrieve_sparse_candidates",
        sparse_retrieval,
    )
    monkeypatch.setattr(service, "reciprocal_rank_fusion", fusion)
    monkeypatch.setattr(service, "rerank_chunks", rerank)
    evidence_filter = Mock(side_effect=lambda chunks: chunks)
    monkeypatch.setattr(
        service,
        "filter_relevant_evidence",
        evidence_filter,
    )

    result = service.search_relevant_chunks(
        "user-1",
        "document-1",
        "LoRA",
        n_results=2,
    )

    dense_retrieval.assert_called_once_with(
        "user-1",
        "document-1",
        "LoRA",
        10,
    )
    sparse_retrieval.assert_called_once_with(
        "user-1",
        ["document-1"],
        "LoRA",
        10,
    )
    fusion.assert_called_once_with(
        {"dense": dense, "sparse": sparse},
        limit=10,
    )
    rerank.assert_called_once_with("LoRA", fused, 2)
    evidence_filter.assert_called_once_with(fused)
    assert result == fused


def test_hybrid_retrieval_contract_merges_same_chunk(monkeypatch):
    monkeypatch.setattr(service, "RETRIEVAL_MODE", "hybrid")
    dense = [make_candidate("shared evidence", distance=0.2)]
    sparse = [
        {
            **make_candidate("shared evidence", distance=None),
            "sparse_score": 4.5,
            "sparse_rank": 1,
            "retrieval_sources": ["sparse"],
        }
    ]
    monkeypatch.setattr(
        service,
        "retrieve_dense_candidate_chunks",
        Mock(return_value=dense),
    )
    monkeypatch.setattr(
        service,
        "retrieve_sparse_candidates",
        Mock(return_value=sparse),
    )

    result = service.retrieve_candidate_chunks(
        "user-1",
        "document-1",
        "LoRA",
        10,
    )

    assert len(result) == 1
    assert result[0]["距离"] == 0.2
    assert result[0]["sparse_score"] == 4.5
    assert result[0]["retrieval_sources"] == ["dense", "sparse"]
    assert result[0]["rrf_score"] > 0


@pytest.mark.parametrize("failed_component", ["sparse", "fusion"])
def test_hybrid_failure_falls_back_to_dense(
    monkeypatch,
    failed_component,
):
    monkeypatch.setattr(service, "RETRIEVAL_MODE", "hybrid")
    dense = [make_candidate("dense evidence")]
    monkeypatch.setattr(
        service,
        "retrieve_dense_candidate_chunks",
        Mock(return_value=dense),
    )
    sparse = Mock(return_value=[make_candidate("sparse evidence")])
    fusion = Mock(return_value=dense)
    if failed_component == "sparse":
        sparse.side_effect = RuntimeError("sparse unavailable")
    else:
        fusion.side_effect = RuntimeError("fusion unavailable")
    monkeypatch.setattr(service, "retrieve_sparse_candidates", sparse)
    monkeypatch.setattr(service, "reciprocal_rank_fusion", fusion)
    monkeypatch.setattr(
        service,
        "rerank_chunks",
        Mock(side_effect=lambda _query, chunks, _top_k: chunks),
    )
    monkeypatch.setattr(
        service,
        "filter_relevant_evidence",
        Mock(side_effect=lambda chunks: chunks),
    )

    result = service.search_relevant_chunks(
        "user-1",
        "document-1",
        "LoRA",
        3,
    )

    assert result == dense


def test_hybrid_multi_document_search_preserves_scope(monkeypatch):
    monkeypatch.setattr(service, "RETRIEVAL_MODE", "hybrid")
    monkeypatch.setattr(service, "get_embedding", Mock(return_value=[0.1]))
    monkeypatch.setattr(
        service,
        "query_chunks_by_documents",
        Mock(return_value={
            "ids": [["chunk-1"]],
            "documents": [["dense evidence"]],
            "distances": [[0.2]],
            "metadatas": [[{
                "document_id": "document-1",
                "page_number": 1,
                "chunk_index": 0,
            }]],
        }),
    )
    sparse_retrieval = Mock(return_value=[])
    monkeypatch.setattr(
        service,
        "retrieve_sparse_candidates",
        sparse_retrieval,
    )

    result = service.retrieve_candidate_chunks_for_documents(
        "user-1",
        ["document-1", "document-2"],
        "compare methods",
        10,
    )

    sparse_retrieval.assert_called_once_with(
        "user-1",
        ["document-1", "document-2"],
        "compare methods",
        10,
    )
    assert result[0]["retrieval_sources"] == ["dense"]


def test_dense_multi_document_search_embeds_query_once(monkeypatch):
    get_embedding = Mock(return_value=[0.1])
    query_chunks = Mock(return_value={
        "ids": [["chunk-1"]],
        "documents": [["dense evidence"]],
        "distances": [[0.2]],
        "metadatas": [[{
            "document_id": "document-2",
            "page_number": 1,
            "chunk_index": 0,
        }]],
    })
    monkeypatch.setattr(service, "get_embedding", get_embedding)
    monkeypatch.setattr(service, "query_chunks_by_documents", query_chunks)

    result = service.retrieve_dense_candidate_chunks_for_documents(
        "user-1",
        ["document-1", "document-2"],
        "compare methods",
        10,
        {"document-1": "generation-1", "document-2": "generation-2"},
    )

    get_embedding.assert_called_once_with("compare methods")
    query_chunks.assert_called_once_with(
        "user-1",
        ["document-1", "document-2"],
        [0.1],
        10,
        {"document-1": "generation-1", "document-2": "generation-2"},
    )
    assert result[0]["chunk_id"] == "chunk-1"


def test_invalid_retrieval_mode_stops_before_retrieval(monkeypatch):
    monkeypatch.setattr(service, "RETRIEVAL_MODE", "unsupported")
    dense_retrieval = Mock()
    monkeypatch.setattr(
        service,
        "retrieve_dense_candidate_chunks",
        dense_retrieval,
    )

    with pytest.raises(ValueError, match="dense, hybrid"):
        service.retrieve_candidate_chunks(
            "user-1",
            "document-1",
            "LoRA",
            10,
        )

    dense_retrieval.assert_not_called()


def test_summary_merge_accepts_sparse_only_distance():
    merged = {}
    service.merge_candidate_chunks(
        merged,
        [make_candidate("sparse evidence", distance=None)],
        "LoRA",
    )
    service.merge_candidate_chunks(
        merged,
        [make_candidate("dense evidence", distance=0.3)],
        "low-rank adaptation",
    )

    candidate = next(iter(merged.values()))
    assert candidate["距离"] == 0.3
    assert candidate["matched_queries"] == [
        "LoRA",
        "low-rank adaptation",
    ]


def test_summary_filters_seed_evidence_before_coverage_merge(monkeypatch):
    candidate = make_candidate("summary evidence")
    candidate["rerank_score"] = -1.0
    rerank = Mock(side_effect=lambda _query, chunks, _top_k: chunks)
    evidence_filter = Mock(return_value=[])
    monkeypatch.setattr(
        service,
        "retrieve_candidate_chunks",
        Mock(return_value=[candidate]),
    )
    monkeypatch.setattr(
        service,
        "build_summary_subqueries",
        Mock(return_value=[]),
    )
    monkeypatch.setattr(service, "rerank_chunks", rerank)
    monkeypatch.setattr(
        service,
        "filter_relevant_evidence",
        evidence_filter,
    )

    result = service.search_summary_chunks(
        "user-1",
        "document-1",
        "summarize the paper",
    )

    assert rerank.call_count == 1
    evidence_filter.assert_called_once()
    assert result["sources"] == []


def test_summary_uses_original_query_when_rewrite_has_no_candidates(
    monkeypatch,
):
    original_candidate = make_candidate("original-query evidence")

    def retrieve(_user_id, _document_id, query, *_args):
        if query == "原始总结问题":
            return [original_candidate]
        return []

    monkeypatch.setattr(
        service,
        "retrieve_candidate_chunks",
        Mock(side_effect=retrieve),
    )
    monkeypatch.setattr(
        service,
        "rerank_chunks",
        Mock(side_effect=lambda _query, chunks, _top_k: chunks),
    )
    monkeypatch.setattr(
        service,
        "filter_relevant_evidence",
        Mock(side_effect=lambda chunks: chunks),
    )
    monkeypatch.setattr(
        service,
        "build_summary_subqueries",
        Mock(return_value=[]),
    )

    result = service.search_summary_chunks(
        "user-1",
        "document-1",
        "rewritten summary query",
        original_query="原始总结问题",
    )

    assert result["sources"] == [{
        **original_candidate,
        "matched_queries": ["原始总结问题"],
    }]
    assert result["retrieval_queries"] == [
        "原始总结问题",
        "rewritten summary query",
    ]


def test_summary_selection_preserves_subquery_coverage():
    method = make_candidate("method", chunk_index=1)
    method["rerank_score"] = 0.9
    method["matched_queries"] = ["method query"]
    result = make_candidate("result", chunk_index=2)
    result["rerank_score"] = 0.1
    result["matched_queries"] = ["result query"]

    selected = service.select_query_covered_chunks(
        [method, result],
        ["method query", "result query"],
        limit=2,
    )

    assert selected == [method, result]


def test_knowledge_base_overview_preserves_document_coverage(monkeypatch):
    document_ids = ["document-1", "document-2", "document-3"]
    chunks = []
    for document_id in document_ids:
        chunks.extend([
            make_candidate(
                f"{document_id} title and authors",
                document_id=document_id,
                chunk_index=0,
            ),
            make_candidate(
                f"Abstract: {document_id} research objective",
                document_id=document_id,
                chunk_index=1,
            ),
            make_candidate(
                f"{document_id} method and conclusion",
                document_id=document_id,
                chunk_index=2,
            ),
        ])
    read_chunks = Mock(return_value=chunks)
    monkeypatch.setattr(
        service,
        "get_chunks_by_documents",
        read_chunks,
    )
    summary_queries = Mock(return_value=["core method query"])
    retrieve = Mock(side_effect=lambda _user, document_id, *_args: [
        chunk for chunk in chunks
        if chunk["元数据"]["document_id"] == document_id
    ])
    monkeypatch.setattr(
        service,
        "build_summary_subqueries",
        summary_queries,
    )
    monkeypatch.setattr(service, "retrieve_candidate_chunks", retrieve)
    monkeypatch.setattr(
        service,
        "rerank_chunks",
        Mock(side_effect=lambda _query, candidates, top_k: candidates[:top_k]),
    )
    monkeypatch.setattr(
        service,
        "filter_relevant_evidence",
        Mock(side_effect=lambda candidates: candidates),
    )

    result = service.search_summary_chunks_for_documents(
        "user-1",
        document_ids,
        "What do the documents in the current literature cover?",
        per_query_k=2,
        per_query_keep=2,
        context_k=6,
        index_generations={
            document_id: f"generation-{document_id[-1]}"
            for document_id in document_ids
        },
        overview=True,
    )

    returned_document_ids = [
        source["元数据"]["document_id"]
        for source in result["sources"]
    ]
    assert returned_document_ids == [
        "document-1",
        "document-2",
        "document-3",
        "document-1",
        "document-2",
        "document-3",
    ]
    assert result["retrieval_queries"][0] == (
        "What do the documents in the current literature cover?"
    )
    assert result["retrieval_queries"][1] == "core method query"
    read_chunks.assert_called_once_with(
        "user-1",
        document_ids,
        {
            document_id: f"generation-{document_id[-1]}"
            for document_id in document_ids
        },
    )
    assert retrieve.call_count == 6

def test_knowledge_base_overview_uses_original_query_after_rewrite(
    monkeypatch,
):
    chunks = [
        make_candidate(
            "Abstract: document-1 research objective",
            document_id="document-1",
            chunk_index=1,
        ),
        make_candidate(
            "Abstract: document-2 research objective",
            document_id="document-2",
            chunk_index=1,
        ),
    ]
    read_chunks = Mock(return_value=chunks)
    summary_queries = Mock(return_value=["core method query"])
    monkeypatch.setattr(service, "get_chunks_by_documents", read_chunks)
    monkeypatch.setattr(
        service,
        "build_summary_subqueries",
        summary_queries,
    )
    monkeypatch.setattr(
        service,
        "retrieve_candidate_chunks",
        Mock(side_effect=lambda _user, document_id, *_args: [
            chunk for chunk in chunks
            if chunk["元数据"]["document_id"] == document_id
        ]),
    )
    monkeypatch.setattr(
        service,
        "rerank_chunks",
        Mock(side_effect=lambda _query, candidates, top_k: candidates[:top_k]),
    )
    monkeypatch.setattr(
        service,
        "filter_relevant_evidence",
        Mock(side_effect=lambda candidates: candidates),
    )

    result = service.search_summary_chunks_for_documents(
        "user-1",
        ["document-1", "document-2"],
        "Describe the research scope of the available material.",
        context_k=2,
        original_query="这个知识库中的文档分别研究了什么问题？",
        overview=True,
    )

    assert len(result["sources"]) == 2
    assert {
        source["元数据"]["document_id"]
        for source in result["sources"]
    } == {"document-1", "document-2"}
    summary_queries.assert_called_once()
    assert len(result["retrieval_queries"]) == 2


def test_summary_reranks_full_candidate_window_for_coverage(monkeypatch):
    candidates = [
        make_candidate(f"summary evidence {index}", chunk_index=index)
        for index in range(8)
    ]
    retrieve = Mock(return_value=candidates)
    rerank = Mock(side_effect=lambda _query, chunks, _top_k: chunks)
    monkeypatch.setattr(service, "retrieve_candidate_chunks", retrieve)
    monkeypatch.setattr(service, "rerank_chunks", rerank)
    monkeypatch.setattr(
        service,
        "filter_relevant_evidence",
        Mock(side_effect=lambda chunks: chunks),
    )
    monkeypatch.setattr(
        service,
        "build_summary_subqueries",
        Mock(return_value=["method query"]),
    )

    service.search_summary_chunks(
        "user-1",
        "document-1",
        "summary query",
        per_query_k=10,
        per_query_keep=3,
        context_k=10,
    )

    assert retrieve.call_args_list[-1].args[3] == 10
    assert rerank.call_args_list[-1].args[2] == len(candidates)
