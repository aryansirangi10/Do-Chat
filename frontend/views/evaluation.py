"""Live evaluation dashboard displaying ONLY measured persisted evaluation reports."""

from __future__ import annotations

import streamlit as st

from evaluation.dashboard.report_loader import list_historical_runs, load_latest_reports


def _fmt(value: object, suffix: str = "") -> str:
    if value is None:
        return "Not measured"
    if isinstance(value, float):
        return f"{value:.4f}{suffix}"
    return f"{value}{suffix}"


def render_evaluation_view() -> None:
    st.header("RAG Evaluation Dashboard")
    reports = load_latest_reports()
    ret = reports["retrieval"]
    rag = reports["rag"]
    bench = reports["benchmark"]

    if ret is None and rag is None and bench is None:
        st.info(
            "No evaluation reports found yet. Run the evaluation runners to populate real measured results:\n"
            "`python -m evaluation.runners.retrieval_runner --config evaluation/configs/evaluation.yaml`"
        )
        return

    st.caption(
        "All metrics below are loaded directly from persisted JSON reports under `evaluation/reports/`. "
        "Unmeasured metrics (such as live LLM-as-a-judge when no API key is configured) display `Not measured`."
    )

    if ret is not None:
        st.subheader("Retrieval Quality")
        env = ret.get("environment") or {}
        st.caption(
            f"Run `{ret.get('run_id')}` · Dataset `{ret.get('dataset_version')}` "
            f"(SHA-256 `{str(ret.get('dataset_checksum_sha256', ''))[:12]}...`) · "
            f"Origin: `{ret.get('data_origin')}` · Embedder: `{ret.get('embedder_model')}` · "
            f"Postgres: `{ret.get('postgres_status')}` · {env.get('timestamp_utc', '—')}"
        )
        strategies = ret.get("strategies") or []
        if strategies:
            primary = next(
                (s for s in strategies if "hybrid_rrf" in s.get("strategy", "")),
                strategies[0],
            )
            pm = primary.get("metrics") or {}
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Precision@5", _fmt(pm.get("precision@5")))
            c2.metric("Recall@5", _fmt(pm.get("recall@5")))
            c3.metric("MRR", _fmt(pm.get("mrr")))
            c4.metric("NDCG@5", _fmt(pm.get("ndcg@5")))

            table_rows = [
                {
                    "Strategy": s.get("strategy"),
                    "MRR": _fmt((s.get("metrics") or {}).get("mrr")),
                    "P@1": _fmt((s.get("metrics") or {}).get("precision@1")),
                    "P@3": _fmt((s.get("metrics") or {}).get("precision@3")),
                    "P@5": _fmt((s.get("metrics") or {}).get("precision@5")),
                    "R@5": _fmt((s.get("metrics") or {}).get("recall@5")),
                    "NDCG@5": _fmt((s.get("metrics") or {}).get("ndcg@5")),
                    "Hit@5": _fmt((s.get("metrics") or {}).get("hit_rate@5")),
                    "Median (ms)": _fmt((s.get("latency") or {}).get("median_ms")),
                    "P95 (ms)": _fmt((s.get("latency") or {}).get("p95_ms")),
                }
                for s in strategies
            ]
            st.dataframe(table_rows, use_container_width=True, hide_index=True)

    st.divider()

    if rag is not None:
        st.subheader("Generation, Grounding & Citations")
        agg = rag.get("aggregate") or {}
        det = agg.get("deterministic") or {}
        cit = agg.get("citations") or {}
        judge = agg.get("llm_judge") or {}
        lat = agg.get("latency") or {}
        st.caption(
            f"Run `{rag.get('run_id')}` · LLM mode: `{rag.get('llm_mode')}` · "
            f"Judge mode: `{rag.get('judge_mode')}` · Origin: `{rag.get('data_origin')}`"
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Faithfulness (lexical)", _fmt(det.get("faithfulness_lexical")))
        m2.metric("Answer Relevancy (lexical)", _fmt(det.get("answer_relevancy_lexical")))
        m3.metric("Citation Correctness", _fmt(cit.get("citation_correctness")))
        m4.metric("LLM Judge Faithfulness", _fmt(judge.get("faithfulness")))

        st.caption(
            f"Context relevancy (lexical): {_fmt(det.get('context_relevancy_lexical'))} · "
            f"Fact completeness: {_fmt(det.get('fact_completeness'))} · "
            f"Citation precision/recall: {_fmt(cit.get('citation_precision'))} / {_fmt(cit.get('citation_recall'))} · "
            f"Median / P95 latency: {_fmt(lat.get('median_ms'), ' ms')} / {_fmt(lat.get('p95_ms'), ' ms')}"
        )

    st.divider()

    if bench is not None:
        st.subheader("Performance Benchmark")
        st.caption(
            f"Run `{bench.get('run_id')}` · {bench.get('chunk_count')} chunks · "
            f"{bench.get('iterations')} iterations · Postgres: `{bench.get('postgres_status')}`"
        )
        b_rows = [
            {
                "Operation": name,
                "Mean (ms)": _fmt(stats.get("mean_ms")),
                "Median (ms)": _fmt(stats.get("median_ms")),
                "P95 (ms)": _fmt(stats.get("p95_ms")),
                "Throughput (ops/s)": _fmt(stats.get("throughput_ops_per_sec")),
            }
            for name, stats in (bench.get("benchmarks") or {}).items()
        ]
        st.dataframe(b_rows, use_container_width=True, hide_index=True)
        if bench.get("caveat"):
            st.caption(str(bench["caveat"]))

    runs = list_historical_runs()
    if runs:
        with st.expander("Historical Evaluation Runs", expanded=False):
            st.dataframe(runs, use_container_width=True, hide_index=True)
