"""Verified citation, grounding, and retrieval-debug inspection panel."""

from __future__ import annotations

from typing import Any

import streamlit as st

from frontend.utils.formatting import safe_plain_text


def build_citation_summary(response_meta: dict[str, Any]) -> dict[str, Any]:
    """Pure helper transforming backend ChatResponse metadata into structured display data."""
    citations = list(response_meta.get("citations") or [])
    grounding = response_meta.get("grounding") or {}
    cit_val = response_meta.get("citation_validation") or {}
    return {
        "verified_citations": citations,
        "invalid_citations": list(cit_val.get("invalid_citations") or []),
        "missing_citations": bool(cit_val.get("missing_citations")),
        "citation_valid": cit_val.get("is_valid") if cit_val else None,
        "is_grounded": grounding.get("is_grounded") if grounding else None,
        "unsupported_claims": list(grounding.get("unsupported_claims") or []),
        "used_fallback": bool(response_meta.get("used_fallback")),
        "fallback_reason": response_meta.get("fallback_reason"),
        "retrieval_retries": int(response_meta.get("retrieval_retries") or 0),
        "generation_retries": int(response_meta.get("generation_retries") or 0),
        "trace": list(response_meta.get("trace") or []),
    }


def render_citation_panel(response_meta: dict[str, Any] | None) -> None:
    """Render verified citations, grounding status, and safe retrieval debug metadata."""
    if not response_meta:
        st.info("Citations and grounding verification details will appear here after you send a question.")
        return

    summary = build_citation_summary(response_meta)

    if summary["used_fallback"]:
        reason = safe_plain_text(summary["fallback_reason"] or "insufficient_evidence")
        st.warning(f"Safe fallback response used (reason: {reason}).")

    # Verification indicators
    col1, col2 = st.columns(2)
    with col1:
        if summary["is_grounded"] is True:
            st.success("Grounding: Verified")
        elif summary["is_grounded"] is False:
            st.error("Grounding: Issues detected")
        else:
            st.caption("Grounding: Not reported")
    with col2:
        if summary["citation_valid"] is True:
            st.success("Citations: Verified")
        elif summary["citation_valid"] is False:
            st.error("Citations: Validation warning")
        else:
            st.caption("Citations: Not reported")

    st.markdown("#### Supporting Sources")
    verified = summary["verified_citations"]
    if verified:
        for idx, cite in enumerate(verified, start=1):
            fname = safe_plain_text(cite.get("source_filename", "unknown"))
            page = cite.get("page_number", "?")
            chunk_id = safe_plain_text(cite.get("chunk_id") or "n/a")
            ctype = safe_plain_text(cite.get("content_type") or "text")
            with st.container(border=True):
                st.text(f"[{idx}] {fname} — Page {page}")
                st.caption(f"Type: {ctype} · Chunk ID: {chunk_id} · Status: Verified")
        st.caption(
            "Note: Raw chunk excerpts are not returned by the current `/api/v1/chat` schema "
            "and are intentionally not invented."
        )
    else:
        st.caption("No verified citations attached to this response.")

    if summary["missing_citations"]:
        st.warning("Backend flagged missing inline citations for this answer.")

    if summary["invalid_citations"]:
        st.error("Rejected / unverified citation references:")
        for bad in summary["invalid_citations"]:
            st.code(safe_plain_text(bad), language=None)

    if summary["unsupported_claims"]:
        st.error("Unsupported statements flagged by grounding verifier:")
        for claim in summary["unsupported_claims"]:
            st.text(f"• {safe_plain_text(claim)}")

    # Safe retrieval debug view (node timings/counts only — zero prompts or secrets!)
    with st.expander("Retrieval Debug View", expanded=False):
        st.caption(
            f"Retrieval retries: {summary['retrieval_retries']} · "
            f"Generation retries: {summary['generation_retries']}"
        )
        trace = summary["trace"]
        if trace:
            rows = [
                {
                    "Node": safe_plain_text(evt.get("node")),
                    "Status": safe_plain_text(evt.get("status")),
                    "Latency (ms)": round(float(evt.get("latency_ms") or 0.0), 2),
                    "Details": safe_plain_text(evt.get("details")),
                }
                for evt in trace
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)
        else:
            st.caption("No execution trace returned for this response.")
