"""
app_ui.py
=========
Gradio-based web UI for the Multi-Modal RAG system.
Run with: python app_ui.py
Then open: http://localhost:7860
"""

import gradio as gr
import time
import os
import sys
from pathlib import Path

# Make sure imports work from the project root
sys.path.insert(0, str(Path(__file__).parent))

from services.query_service import QueryService

# ── Initialize the RAG service once at startup ────────────────────
print("Initializing RAG system...")
service = QueryService()
print("RAG system ready!")

# Track ingested documents in this session
ingested_docs = {}


def ingest_pdf(pdf_file, doc_id_input):
    """Handle PDF upload and ingestion."""
    if pdf_file is None:
        return (
            gr.update(value="⚠️ Please upload a PDF file first.", visible=True),
            gr.update(choices=list(ingested_docs.keys())),
        )

    pdf_path = pdf_file.name
    doc_id = doc_id_input.strip() if doc_id_input.strip() else Path(pdf_path).stem

    try:
        start = time.time()
        summary = service.pipeline.ingest(pdf_path, document_id=doc_id)
        elapsed = time.time() - start

        ingested_docs[doc_id] = {
            "path": pdf_path,
            "chunks": summary["total"],
            "text": summary["text"],
            "tables": summary["table"],
            "images": summary["image"],
        }

        status_msg = f"""✅ **Ingestion Complete!**

📄 **Document:** {Path(pdf_path).name}
🆔 **Document ID:** {doc_id}
⏱️ **Time:** {elapsed:.1f}s

📊 **Chunks Extracted:**
- 📝 Text chunks: {summary['text']}
- 📋 Table chunks: {summary['table']}
- 🖼️ Image/Chart chunks: {summary['image']}
- **Total: {summary['total']} chunks indexed**

✨ Ready to answer questions!"""

        return (
            gr.update(value=status_msg, visible=True),
            gr.update(choices=list(ingested_docs.keys()), value=doc_id),
        )

    except Exception as e:
        return (
            gr.update(value=f"❌ **Error during ingestion:**\n\n{str(e)}", visible=True),
            gr.update(choices=list(ingested_docs.keys())),
        )


def answer_question(question, selected_doc):
    """Handle a question and return the answer with citations."""
    if not question.strip():
        return "", "", ""

    if not ingested_docs:
        return (
            "⚠️ No documents ingested yet. Please upload a PDF first.",
            "",
            "",
        )

    try:
        start = time.time()
        response = service.pipeline.query(question.strip())
        elapsed = time.time() - start

        answer = response.answer

        # Build citations block
        if response.citations:
            citations_lines = []
            seen = set()
            for c in response.citations:
                key = f"{c.page}_{c.modality.value}"
                if key not in seen:
                    seen.add(key)
                    section = f" — {c.section}" if c.section and c.section != "Unknown Section" else ""
                    citations_lines.append(
                        f"• **Page {c.page}** [{c.modality.value.upper()}]{section}"
                    )
            citations_text = "\n".join(citations_lines)
        else:
            citations_text = "No specific citations available."

        # Build supporting context
        if response.supporting_context:
            ctx_parts = []
            for i, ctx in enumerate(response.supporting_context[:3], 1):
                preview = ctx[:200] + "..." if len(ctx) > 200 else ctx
                ctx_parts.append(f"**[{i}]** {preview}")
            context_text = "\n\n".join(ctx_parts)
        else:
            context_text = "No supporting context available."

        metrics = f"⏱️ {elapsed:.2f}s | 📦 {len(response.citations)} sources"

        return answer, citations_text, context_text, metrics

    except Exception as e:
        return f"❌ Error: {str(e)}", "", "", ""


# ── Custom CSS ────────────────────────────────────────────────────
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@300;400;500&display=swap');

:root {
    --bg: #0a0a0f;
    --surface: #111118;
    --surface2: #1a1a24;
    --border: #2a2a3a;
    --accent: #7c6aff;
    --accent2: #00e5c0;
    --accent3: #ff6b6b;
    --text: #e8e8f0;
    --text-muted: #7a7a9a;
    --radius: 12px;
}

* { box-sizing: border-box; }

body, .gradio-container {
    background: var(--bg) !important;
    font-family: 'DM Mono', monospace !important;
    color: var(--text) !important;
}

.gradio-container {
    max-width: 1200px !important;
    margin: 0 auto !important;
    padding: 0 !important;
}

/* Header */
.rag-header {
    background: linear-gradient(135deg, #0a0a0f 0%, #12102a 50%, #0a0a0f 100%);
    border-bottom: 1px solid var(--border);
    padding: 40px 48px 32px;
    position: relative;
    overflow: hidden;
}

.rag-header::before {
    content: '';
    position: absolute;
    top: -60px; left: -60px;
    width: 300px; height: 300px;
    background: radial-gradient(circle, rgba(124,106,255,0.15) 0%, transparent 70%);
    pointer-events: none;
}

.rag-header::after {
    content: '';
    position: absolute;
    bottom: -40px; right: 100px;
    width: 200px; height: 200px;
    background: radial-gradient(circle, rgba(0,229,192,0.1) 0%, transparent 70%);
    pointer-events: none;
}

.header-badge {
    display: inline-block;
    background: rgba(124,106,255,0.15);
    border: 1px solid rgba(124,106,255,0.4);
    color: #a89aff;
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    letter-spacing: 2px;
    text-transform: uppercase;
    padding: 4px 12px;
    border-radius: 4px;
    margin-bottom: 16px;
}

.header-title {
    font-family: 'Syne', sans-serif !important;
    font-size: 42px !important;
    font-weight: 800 !important;
    color: #ffffff !important;
    line-height: 1.1 !important;
    margin: 0 0 8px 0 !important;
}

.header-title span {
    background: linear-gradient(90deg, #7c6aff, #00e5c0);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.header-sub {
    font-family: 'DM Mono', monospace;
    font-size: 13px;
    color: var(--text-muted);
    margin: 0;
    letter-spacing: 0.5px;
}

.header-pills {
    display: flex;
    gap: 8px;
    margin-top: 20px;
    flex-wrap: wrap;
}

.pill {
    background: var(--surface2);
    border: 1px solid var(--border);
    color: var(--text-muted);
    font-size: 11px;
    padding: 4px 10px;
    border-radius: 20px;
    font-family: 'DM Mono', monospace;
}

/* Main panels */
.panel-wrap {
    padding: 32px 48px;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 24px;
}

/* Gradio component overrides */
.gr-box, .gr-form, .gr-panel {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
}

label, .gr-block-label {
    font-family: 'DM Mono', monospace !important;
    font-size: 11px !important;
    letter-spacing: 1px !important;
    text-transform: uppercase !important;
    color: var(--text-muted) !important;
    margin-bottom: 6px !important;
}

input, textarea, .gr-text-input, .gr-textarea {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 13px !important;
    padding: 12px !important;
    transition: border-color 0.2s !important;
}

input:focus, textarea:focus {
    border-color: var(--accent) !important;
    outline: none !important;
    box-shadow: 0 0 0 3px rgba(124,106,255,0.15) !important;
}

/* Buttons */
button.primary, .gr-button-primary {
    background: linear-gradient(135deg, var(--accent), #5b4de8) !important;
    border: none !important;
    border-radius: 8px !important;
    color: white !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    padding: 12px 24px !important;
    cursor: pointer !important;
    transition: all 0.2s !important;
    letter-spacing: 0.5px !important;
}

button.primary:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 24px rgba(124,106,255,0.35) !important;
}

button.secondary, .gr-button-secondary {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 13px !important;
    padding: 12px 24px !important;
}

/* Answer output */
.answer-box .gr-markdown {
    background: var(--surface2) !important;
    border: 1px solid rgba(0,229,192,0.2) !important;
    border-radius: var(--radius) !important;
    padding: 20px !important;
    font-size: 14px !important;
    line-height: 1.7 !important;
}

/* Section labels */
.section-label {
    font-family: 'Syne', sans-serif;
    font-size: 16px;
    font-weight: 700;
    color: var(--text);
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    gap: 8px;
}

.section-label::before {
    content: '';
    display: inline-block;
    width: 3px;
    height: 16px;
    background: linear-gradient(to bottom, var(--accent), var(--accent2));
    border-radius: 2px;
}

/* Status/markdown output */
.gr-markdown {
    color: var(--text) !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 13px !important;
    line-height: 1.6 !important;
}

/* Tabs */
.gr-tab-item {
    background: var(--surface) !important;
    border-color: var(--border) !important;
    color: var(--text-muted) !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 12px !important;
}

.gr-tab-item.selected {
    color: var(--accent) !important;
    border-bottom-color: var(--accent) !important;
}

/* File upload */
.gr-file {
    background: var(--surface2) !important;
    border: 2px dashed var(--border) !important;
    border-radius: var(--radius) !important;
    transition: border-color 0.2s !important;
}

.gr-file:hover {
    border-color: var(--accent) !important;
}

/* Metrics bar */
.metrics-bar {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 8px 14px;
    font-size: 11px;
    color: var(--text-muted);
    font-family: 'DM Mono', monospace;
}

/* Accordion */
.gr-accordion {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
}

/* Dropdown */
.gr-dropdown {
    background: var(--surface2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
}

/* Scrollbar */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--surface); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent); }

/* Example queries */
.example-chip {
    display: inline-block;
    background: rgba(124,106,255,0.1);
    border: 1px solid rgba(124,106,255,0.25);
    color: #a89aff;
    font-size: 11px;
    padding: 4px 10px;
    border-radius: 20px;
    cursor: pointer;
    transition: all 0.15s;
    font-family: 'DM Mono', monospace;
    margin: 3px;
}

.example-chip:hover {
    background: rgba(124,106,255,0.2);
    border-color: var(--accent);
}
"""

# ── Build the UI ──────────────────────────────────────────────────
with gr.Blocks(css=CSS, title="MultiModal RAG", theme=gr.themes.Base()) as demo:

    # ── Header ────────────────────────────────────────────────────
    gr.HTML("""
    <div class="rag-header">
        <div class="header-badge">Multimodal · RAG · AI</div>
        <h1 class="header-title">Document <span>Intelligence</span></h1>
        <p class="header-sub">Upload any PDF → ask questions → get grounded answers with citations</p>
        <div class="header-pills">
            <span class="pill">📝 Text</span>
            <span class="pill">📋 Tables</span>
            <span class="pill">🖼️ Images</span>
            <span class="pill">📊 Charts</span>
            <span class="pill">🔍 Hybrid Retrieval</span>
            <span class="pill">⚡ Groq LLM</span>
        </div>
    </div>
    """)

    with gr.Row(equal_height=False):

        # ── LEFT COLUMN: Upload ───────────────────────────────────
        with gr.Column(scale=1):
            gr.HTML('<div class="section-label">Upload Document</div>')

            pdf_input = gr.File(
                label="Drop PDF here or click to browse",
                file_types=[".pdf"],
                type="filepath",
            )

            doc_id_input = gr.Textbox(
                label="Document ID (optional)",
                placeholder="e.g. annual_report_2024",
                lines=1,
            )

            ingest_btn = gr.Button("⚡ Ingest Document", variant="primary", size="lg")

            ingest_status = gr.Markdown(
                value="",
                visible=False,
                label="",
            )

            gr.HTML('<div style="margin-top: 24px;" class="section-label">Active Documents</div>')

            doc_selector = gr.Dropdown(
                label="Select document context",
                choices=[],
                value=None,
                interactive=True,
            )

        # ── RIGHT COLUMN: Q&A ─────────────────────────────────────
        with gr.Column(scale=2):
            gr.HTML('<div class="section-label">Ask a Question</div>')

            question_input = gr.Textbox(
                label="Your question",
                placeholder="e.g. What was the total revenue in FY2024? / Summarize the key risks.",
                lines=3,
            )

            with gr.Row():
                ask_btn = gr.Button("🔍 Get Answer", variant="primary", size="lg")
                clear_btn = gr.Button("✕ Clear", variant="secondary", size="lg")

            # Example questions
            gr.HTML("""
            <div style="margin: 8px 0 16px; color: #7a7a9a; font-size: 11px; font-family: 'DM Mono', monospace; letter-spacing: 1px; text-transform: uppercase;">
                Quick examples →
                <span class="example-chip">What is the total revenue?</span>
                <span class="example-chip">Summarize key findings</span>
                <span class="example-chip">What are the main risks?</span>
            </div>
            """)

            metrics_output = gr.Markdown(value="", label="")

            # Answer
            gr.HTML('<div style="margin-top:16px;" class="section-label">Answer</div>')
            answer_output = gr.Markdown(
                value="*Your answer will appear here...*",
                label="",
                elem_classes=["answer-box"],
            )

            # Citations + Context in tabs
            with gr.Accordion("📄 Sources & Supporting Context", open=False):
                with gr.Tabs():
                    with gr.Tab("Citations"):
                        citations_output = gr.Markdown(label="", value="")
                    with gr.Tab("Retrieved Context"):
                        context_output = gr.Markdown(label="", value="")

    # ── Footer ────────────────────────────────────────────────────
    gr.HTML("""
    <div style="
        border-top: 1px solid #2a2a3a;
        padding: 20px 48px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        color: #4a4a6a;
        font-family: 'DM Mono', monospace;
        font-size: 11px;
        letter-spacing: 0.5px;
    ">
        <span>MultiModal RAG System · Built with ChromaDB + Groq + sentence-transformers</span>
        <span>Answers grounded strictly in document content · No hallucination</span>
    </div>
    """)

    # ── Event handlers ────────────────────────────────────────────

    ingest_btn.click(
        fn=ingest_pdf,
        inputs=[pdf_input, doc_id_input],
        outputs=[ingest_status, doc_selector],
    ).then(
        fn=lambda: gr.update(visible=True),
        outputs=[ingest_status],
    )

    ask_btn.click(
        fn=answer_question,
        inputs=[question_input, doc_selector],
        outputs=[answer_output, citations_output, context_output, metrics_output],
    )

    question_input.submit(
        fn=answer_question,
        inputs=[question_input, doc_selector],
        outputs=[answer_output, citations_output, context_output, metrics_output],
    )

    clear_btn.click(
        fn=lambda: ("", "*Your answer will appear here...*", "", "", ""),
        outputs=[question_input, answer_output, citations_output, context_output, metrics_output],
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        inbrowser=True,       # auto-opens browser
    )