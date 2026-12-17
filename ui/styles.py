"""Custom dark-mode research dashboard CSS for Streamlit."""

from __future__ import annotations

import streamlit as st

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg-primary: #0b0f19;
    --bg-secondary: #111827;
    --bg-card: rgba(17, 24, 39, 0.78);
    --bg-card-hover: rgba(30, 41, 59, 0.85);
    --border-subtle: rgba(148, 163, 184, 0.16);
    --border-accent: rgba(56, 189, 248, 0.35);
    --text-primary: #f1f5f9;
    --text-secondary: #94a3b8;
    --accent-cyan: #38bdf8;
    --accent-indigo: #818cf8;
    --accent-emerald: #34d399;
    --accent-amber: #fbbf24;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background: radial-gradient(circle at 12% 10%, rgba(56, 189, 248, 0.08), transparent 36%),
                radial-gradient(circle at 88% 15%, rgba(129, 140, 248, 0.08), transparent 40%),
                linear-gradient(180deg, #090d16 0%, #0f172a 100%);
    color: var(--text-primary);
}

/* Hide default Streamlit chrome clutter while keeping sidebar toggle */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header[data-testid="stHeader"] {
    background: rgba(9, 13, 22, 0.65);
    backdrop-filter: blur(10px);
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1322 0%, #090d16 100%);
    border-right: 1px solid var(--border-subtle);
}

/* Brand Header */
.brand-card {
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.14), rgba(129, 140, 248, 0.12));
    border: 1px solid var(--border-accent);
    border-radius: 14px;
    padding: 14px 16px;
    margin-bottom: 14px;
}
.brand-title {
    font-size: 1.15rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    background: linear-gradient(90deg, #38bdf8, #a5b4fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}
.brand-subtitle {
    font-size: 0.76rem;
    color: var(--text-secondary);
    margin-top: 3px;
}

/* Route badges */
.route-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    margin-bottom: 10px;
    animation: fadeInSlide 0.25s ease-out;
}
.route-document_rag {
    background: rgba(52, 211, 153, 0.14);
    color: #6ee7b7;
    border: 1px solid rgba(52, 211, 153, 0.35);
}
.route-web_search {
    background: rgba(56, 189, 248, 0.14);
    color: #7dd3fc;
    border: 1px solid rgba(56, 189, 248, 0.35);
}
.route-url_extract {
    background: rgba(251, 191, 36, 0.14);
    color: #fcd34d;
    border: 1px solid rgba(251, 191, 36, 0.35);
}
.route-hybrid {
    background: rgba(129, 140, 248, 0.16);
    color: #c7d2fe;
    border: 1px solid rgba(129, 140, 248, 0.4);
}

/* Document pill & cards */
.doc-card {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 10px 12px;
    margin-bottom: 6px;
    transition: border-color 0.2s ease, background 0.2s ease;
}
.doc-card:hover {
    border-color: var(--border-accent);
    background: var(--bg-card-hover);
}
.doc-name {
    font-size: 0.84rem;
    font-weight: 600;
    color: var(--text-primary);
    word-break: break-word;
}
.doc-meta {
    font-size: 0.72rem;
    color: var(--text-secondary);
    margin-top: 2px;
    font-family: 'JetBrains Mono', monospace;
}

/* Source cards */
.source-card {
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 10px 13px;
    margin-bottom: 8px;
    transition: transform 0.15s ease, border-color 0.15s ease;
}
.source-card:hover {
    border-color: var(--border-accent);
    transform: translateY(-1px);
}
.source-title {
    font-size: 0.86rem;
    font-weight: 600;
    color: #7dd3fc;
    text-decoration: none;
}
.source-snippet {
    font-size: 0.78rem;
    color: var(--text-secondary);
    margin-top: 4px;
    line-height: 1.45;
}
.source-meta {
    font-size: 0.71rem;
    color: #64748b;
    margin-top: 4px;
    font-family: 'JetBrains Mono', monospace;
}

/* PDF citation badge */
.pdf-cite-chip {
    display: inline-block;
    background: rgba(52, 211, 153, 0.12);
    border: 1px solid rgba(52, 211, 153, 0.3);
    color: #a7f3d0;
    border-radius: 8px;
    padding: 4px 10px;
    font-size: 0.76rem;
    margin: 3px 6px 3px 0;
    font-family: 'JetBrains Mono', monospace;
}

/* Primary image card */
.image-panel {
    background: rgba(15, 23, 42, 0.82);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 10px;
    margin-bottom: 10px;
}
.image-caption {
    font-size: 0.75rem;
    color: var(--text-secondary);
    margin-top: 8px;
    line-height: 1.4;
}
.image-empty {
    background: rgba(15, 23, 42, 0.5);
    border: 1px dashed var(--border-subtle);
    border-radius: 12px;
    padding: 16px;
    text-align: center;
    color: var(--text-secondary);
    font-size: 0.78rem;
}

/* Welcome hero */
.welcome-hero {
    background: linear-gradient(135deg, rgba(17, 24, 39, 0.88), rgba(30, 41, 59, 0.65));
    border: 1px solid var(--border-subtle);
    border-radius: 18px;
    padding: 28px 30px;
    margin-bottom: 20px;
    animation: fadeInSlide 0.35s ease-out;
}
.welcome-title {
    font-size: 1.85rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    background: linear-gradient(90deg, #f8fafc, #38bdf8, #a5b4fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 8px;
}
.capability-card {
    background: rgba(15, 23, 42, 0.7);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 14px 16px;
    height: 100%;
}

/* Chat message refinements */
div[data-testid="stChatMessage"] {
    background: rgba(15, 23, 42, 0.52);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 14px 18px;
    margin-bottom: 12px;
    animation: fadeInSlide 0.25s ease-out;
}

@keyframes fadeInSlide {
    from {
        opacity: 0;
        transform: translateY(4px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}
</style>
"""


def inject_styles() -> None:
    """Inject custom dark research theme CSS into Streamlit."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
