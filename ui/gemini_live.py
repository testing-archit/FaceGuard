"""Streamlit controls for a browser-to-Gemini Live voice session."""

from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).with_name("live_assets")
HTML = """
<div class="live-controls">
  <button class="mic" type="button" aria-pressed="false" disabled>Turn on microphone</button>
  <button class="end" type="button" disabled>End session</button>
  <span class="status" role="status"></span>
</div>
<p class="transcript" aria-label="Gemini's reply" hidden></p>
"""
CSS = """
.live-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.55rem 0.75rem; }
button { font: inherit; color: var(--st-text-color); background: var(--st-background-color);
  border: 1px solid var(--st-border-color, #cbd5e1); border-radius: 6px;
  min-height: 2.5rem; padding: 0.35rem 0.8rem; cursor: pointer; }
button:focus-visible { outline: 2px solid var(--st-primary-color); outline-offset: 2px; }
button:disabled { opacity: 0.55; cursor: default; }
.mic[aria-pressed=true] { border-color: #dc2626; }
.mic[aria-pressed=true]::before { content: ""; display: inline-block; background: #dc2626;
  width: 0.55rem; height: 0.55rem; border-radius: 50%; margin-right: 0.45rem; }
.status { font-size: 0.9rem; }
.transcript { border-left: 2px solid var(--st-primary-color); margin: 0.75rem 0 0;
  padding-left: 0.75rem; max-height: 12rem; overflow: auto; white-space: pre-wrap; }
"""

_live = st.components.v2.component(
    "faceguard_gemini_live",
    html=HTML,
    css=CSS,
    js=(ASSETS / "session.js").read_text(),
)


def live_session(token: str, model: str, session_id: int) -> None:
    _live(key=f"gemini-live-{session_id}", data={"token": token, "model": model})
