
import os
import html
import streamlit as st
import matplotlib.pyplot as plt

from src.rag_pipeline import load_pdf_chunks, retrieve_chunks
from src.gemini_model import generate_answer
from src.lime_explainer import explain_similarity

st.set_page_config(
    page_title="Explainable Document Intelligence Platform",
    page_icon="📄",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: radial-gradient(circle at 10% 0%, #202044 0, #0b1020 38%, #080d18 100%);
    color: #eef2ff;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #11182b, #0c1220);
    border-right: 1px solid #29334d;
}
.block-container {
    padding-top: 2rem;
    max-width: 1400px;
}
.hero {
    padding: 1.5rem 1.7rem;
    border: 1px solid #303b59;
    border-radius: 22px;
    background: linear-gradient(120deg, rgba(99,102,241,.22), rgba(14,165,233,.08));
    margin-bottom: 1rem;
}
.hero h1 {
    font-size: 2.15rem;
    margin: 0;
    color: #f8fafc;
}
.hero p {
    color: #b8c4df;
    margin: .45rem 0 0;
}
.panel {
    background: rgba(18,27,46,.82);
    border: 1px solid #2b3652;
    padding: 1.1rem 1.2rem;
    border-radius: 18px;
}
.metric {
    background: #131d31;
    border: 1px solid #2b3652;
    border-radius: 14px;
    padding: 1rem;
}
.smallmuted {
    color: #9baac7;
    font-size: .9rem;
}
.answer {
    background: #131d31;
    border: 1px solid #2b3652;
    border-radius: 16px;
    padding: 1.2rem;
    line-height: 1.7;
    color: #eef2ff;
}
.stButton > button {
    border-radius: 12px;
    border: 1px solid #6366f1;
    background: linear-gradient(90deg, #6366f1, #7c3aed);
    color: white;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## Workspace")

    api_key = st.text_input(
        "Gemini API key",
        type="password",
        value=os.getenv("GEMINI_API_KEY", "")
    )

    model_name = st.selectbox(
        "Gemini model",
        ["gemini-3.5-flash-lite","gemini-2.0-flash"]
    )

    uploaded = st.file_uploader(
        "Upload  PDF",
        type=["pdf"]
    )

    st.caption("For deployment, set GEMINI_API_KEY in Space Secrets.")

    st.divider()

    st.markdown("### Legend")
    st.markdown("+ Positive similarity influence")
    st.markdown("- Negative similarity influence")

st.markdown(
    '<div class="hero">'
    '<h1>InsightRAG AI — Explainable Document Intelligence Platform</h1>'
    '<p>Document-grounded answers with LIME word-level interpretability</p>'
    '</div>',
    unsafe_allow_html=True
)

if "chunks" not in st.session_state:
    st.session_state.chunks = None

if "result" not in st.session_state:
    st.session_state.result = None

if uploaded:
    try:
        with st.spinner("Reading and indexing PDF..."):
            st.session_state.chunks = load_pdf_chunks(uploaded)

        if st.session_state.chunks:
            st.sidebar.success(
                f"Document indexed: {len(st.session_state.chunks)} chunks"
            )
        else:
            st.sidebar.warning("No readable text found in the PDF.")

    except Exception as e:
        st.session_state.chunks = None
        st.sidebar.error(f"PDF indexing error: {e}")

col_chat, col_evidence = st.columns([1.55, 1], gap="large")

with col_chat:
    st.markdown("### Ask from your document")

    query = st.text_area(
        "Question",
        placeholder="Example: What does the document contains?",
        height=100,
        label_visibility="collapsed"
    )

    run = st.button(
        "Generate explainable answer",
        use_container_width=True
    )

    if run:
        st.session_state.result = None

        if not st.session_state.chunks:
            st.warning("Upload a readable PDF first.")

        elif not api_key.strip():
            st.warning("Enter a Gemini API key.")

        elif not query.strip():
            st.warning("Enter a question.")

        else:
            try:
                with st.spinner("Retrieving evidence and generating response..."):
                    embedder, retrieved = retrieve_chunks(
                        query.strip(),
                        st.session_state.chunks
                    )

                    if not retrieved:
                        raise ValueError(
                            "No relevant evidence was retrieved from the PDF."
                        )

                    answer = generate_answer(
                        query.strip(),
                        retrieved,
                        api_key.strip(),
                        model_name
                    )

                    if isinstance(answer, list):
                        answer = "\n".join(
                            str(item.get("text", item)) if isinstance(item, dict)
                            else str(item)
                            for item in answer
                        )

                    if not isinstance(answer, str):
                        answer = str(answer)

                    if not answer.strip():
                        raise ValueError(
                            "Gemini returned an empty answer."
                        )

                with st.spinner("Generating LIME explanation..."):
                    explanation = explain_similarity(
                        query.strip(),
                        answer,
                        embedder
                    )

                st.session_state.result = {
                    "query": query.strip(),
                    "answer": answer,
                    "retrieved": retrieved,
                    "explanation": explanation
                }

            except Exception as e:
                st.error(f"Pipeline error: {e}")

result = st.session_state.get("result")

with col_chat:
    if result:
        st.markdown("#### Response")

        safe_answer = html.escape(result["answer"]).replace("\n", "<br>")

        st.markdown(
            f'<div class="answer">{safe_answer}</div>',
            unsafe_allow_html=True
        )

        explanation_weights = result["explanation"].as_list()

        download_content = (
            "QUESTION\n"
            + result["query"]
            + "\n\nANSWER\n"
            + result["answer"]
            + "\n\nLIME WORD WEIGHTS\n"
            + "\n".join(
                f"{word}: {weight:.4f}"
                for word, weight in explanation_weights
            )
        )

        st.download_button(
            "Download answer and LIME weights",
            data=download_content,
            file_name="explanation.txt",
            mime="text/plain"
        )

with col_evidence:
    st.markdown("### Retrieved evidence")

    if result:
        for i, (chunk, score) in enumerate(result["retrieved"], 1):
            with st.expander(
                f"Source {i} • Page {chunk['page']} • Similarity {score:.3f}",
                expanded=(i == 1)
            ):
                st.write(chunk["text"])

    else:
        st.markdown(
            '<div class="panel">'
            '<p class="smallmuted">'
            'Retrieved document passages appear here after submitting a question.'
            '</p>'
            '</div>',
            unsafe_allow_html=True
        )

if result:
    st.divider()

    st.markdown("## LIME explainability")

    st.caption(
        "LIME estimates the influence of response words on semantic similarity "
        "with the query. It is not calibrated confidence or factual correctness."
    )

    features = result["explanation"].as_list()

    chart_col, weights_col = st.columns([1.2, 1], gap="large")

    with chart_col:
        fig, ax = plt.subplots(figsize=(8, 4.6))

        labels = [word for word, weight in features][::-1]
        weights = [weight for word, weight in features][::-1]

        colors = [
            "#f59e0b" if weight > 0 else "#38bdf8"
            for weight in weights
        ]

        ax.barh(labels, weights, color=colors)
        ax.axvline(0, color="#94a3b8", linewidth=0.8)

        ax.set_xlabel("LIME weight")
        ax.set_title("Word influence on query-response similarity")

        fig.patch.set_facecolor("#111827")
        ax.set_facecolor("#111827")

        ax.tick_params(colors="#dbeafe")
        ax.xaxis.label.set_color("#dbeafe")
        ax.title.set_color("#f8fafc")

        for spine in ax.spines.values():
            spine.set_color("#334155")

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with weights_col:
        st.markdown("#### Word-level contributions")

        for word, weight in features:
            polarity = "Positive" if weight > 0 else "Negative"
            color = "#f59e0b" if weight > 0 else "#38bdf8"

            st.markdown(
                f'<div class="metric" style="margin-bottom:.45rem">'
                f'<span style="color:{color};font-weight:700">'
                f'{html.escape(word)}</span>'
                f'<span style="float:right">{weight:+.4f}</span>'
                f'<div class="smallmuted">{polarity} influence</div>'
                f'</div>',
                unsafe_allow_html=True
            )
