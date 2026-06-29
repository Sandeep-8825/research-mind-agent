import streamlit as st
from agents import build_search_agent, build_reader_agent, writer_chain, critic_chain
from langchain_core.messages import ToolMessage

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ResearchMind",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Inter:wght@300;400;500&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0d0f14;
    color: #e2e8f0;
  }
  .stApp { background-color: #0d0f14; }

  .hero {
    text-align: center;
    padding: 3.5rem 1rem 2rem;
  }
  .hero-badge {
    display: inline-block;
    background: rgba(99,102,241,.15);
    border: 1px solid rgba(99,102,241,.35);
    color: #a5b4fc;
    font-size: .75rem;
    font-weight: 600;
    letter-spacing: .12em;
    text-transform: uppercase;
    border-radius: 999px;
    padding: .3rem .85rem;
    margin-bottom: 1.1rem;
  }
  .hero h1 {
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(2.2rem, 5vw, 3.5rem);
    font-weight: 700;
    letter-spacing: -.03em;
    line-height: 1.1;
    margin: 0 0 .75rem;
    background: linear-gradient(135deg, #e2e8f0 0%, #818cf8 60%, #6366f1 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
  }
  .hero p {
    color: #94a3b8;
    font-size: 1.05rem;
    font-weight: 300;
    max-width: 520px;
    margin: 0 auto;
    line-height: 1.65;
  }

  div[data-baseweb="input"] input {
    background: #161922 !important;
    border: 1.5px solid #2d3348 !important;
    border-radius: 12px !important;
    color: #e2e8f0 !important;
    font-size: 1rem !important;
    padding: .85rem 1.1rem !important;
    transition: border-color .2s;
  }
  div[data-baseweb="input"] input:focus {
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 3px rgba(99,102,241,.18) !important;
  }

  .stButton > button {
    background: linear-gradient(135deg, #6366f1, #818cf8) !important;
    color: #fff !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    border: none !important;
    border-radius: 12px !important;
    padding: .75rem 2.2rem !important;
    cursor: pointer !important;
    transition: opacity .2s, transform .15s !important;
    width: 100% !important;
  }
  .stButton > button:hover { opacity: .88 !important; transform: translateY(-1px) !important; }

  .step-card {
    background: #161922;
    border: 1px solid #2d3348;
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
    transition: border-color .3s;
  }
  .step-card.active  { border-color: #6366f1; box-shadow: 0 0 0 2px rgba(99,102,241,.15); }
  .step-card.done    { border-color: #22c55e; }
  .step-card.waiting { opacity: .45; }

  .step-header {
    display: flex;
    align-items: center;
    gap: .75rem;
    margin-bottom: .3rem;
  }
  .step-number {
    width: 28px; height: 28px;
    border-radius: 50%;
    background: #1e2333;
    border: 1.5px solid #2d3348;
    display: flex; align-items: center; justify-content: center;
    font-family: 'Space Grotesk', sans-serif;
    font-size: .8rem;
    font-weight: 700;
    color: #94a3b8;
    flex-shrink: 0;
  }
  .step-number.active  { background: rgba(99,102,241,.2); border-color:#6366f1; color:#818cf8; }
  .step-number.done    { background: rgba(34,197,94,.15);  border-color:#22c55e; color:#4ade80; }

  .step-title {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 600;
    font-size: .95rem;
    color: #e2e8f0;
  }
  .step-subtitle { color: #64748b; font-size: .82rem; margin-top: .1rem; }

  .result-panel {
    background: #161922;
    border: 1px solid #2d3348;
    border-radius: 16px;
    padding: 1.6rem;
    margin-top: 1.5rem;
  }
  .result-panel h3 {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.1rem;
    font-weight: 600;
    color: #e2e8f0;
    margin: 0 0 1rem;
  }
  .result-panel pre {
    color: #94a3b8;
    font-size: .88rem;
    line-height: 1.75;
    white-space: pre-wrap;
    word-break: break-word;
    margin: 0;
  }
  .empty-note {
    color: #475569;
    font-size: .85rem;
    font-style: italic;
  }
  .feedback-label {
    display: inline-block;
    background: rgba(251,191,36,.12);
    border: 1px solid rgba(251,191,36,.3);
    color: #fbbf24;
    font-size: .75rem;
    font-weight: 600;
    letter-spacing: .08em;
    text-transform: uppercase;
    border-radius: 6px;
    padding: .18rem .55rem;
    margin-bottom: .75rem;
  }
  .divider { border: none; border-top: 1px solid #1e2333; margin: 2rem 0; }

  #MainMenu, footer, header { visibility: hidden; }
  .block-container { padding-top: 1rem !important; }
</style>
""", unsafe_allow_html=True)

# ── Helpers ───────────────────────────────────────────────────────────────────
STEPS = [
    ("Search Agent",  "Crawling the web for relevant sources"),
    ("Reader Agent",  "Scraping top URLs for deeper content"),
    ("Writer Chain",  "Drafting the research report"),
    ("Critic Chain",  "Reviewing & scoring the report"),
]

def extract_tool_output(result: dict) -> str:
    """Extract ToolMessage content from agent result — mirrors updated pipeline.py logic."""
    for message in result["messages"]:
        if isinstance(message, ToolMessage):
            return message.content
    return ""

def step_card(idx, title, subtitle, status):
    icon = {"waiting": "○", "active": "◉", "done": "✓"}[status]
    st.markdown(f"""
    <div class="step-card {status}">
      <div class="step-header">
        <div class="step-number {status}">{icon}</div>
        <div>
          <div class="step-title">Step {idx+1} — {title}</div>
          <div class="step-subtitle">{subtitle}</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

def render_steps(placeholders, current: int):
    for i, (title, sub) in enumerate(STEPS):
        status = "done" if i < current else ("active" if i == current else "waiting")
        with placeholders[i]:
            step_card(i, title, sub, status)

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-badge">Multi-Agent AI</div>
  <h1>ResearchMind</h1>
  <p>Enter any topic and watch four specialized agents collaborate — searching, reading, writing, and critiquing — to produce a polished research report.</p>
</div>
""", unsafe_allow_html=True)

col_l, col_c, col_r = st.columns([1, 3, 1])
with col_c:
    topic = st.text_input(
        "",
        placeholder="e.g.  Quantum computing breakthroughs in 2025",
        label_visibility="collapsed",
        key="topic_input",
    )
    run_btn = st.button("Run Research Pipeline →", use_container_width=True)

st.markdown("<hr class='divider'>", unsafe_allow_html=True)

# ── Idle state ────────────────────────────────────────────────────────────────
if not run_btn:
    col_l2, col_c2, col_r2 = st.columns([1, 3, 1])
    with col_c2:
        for i, (title, sub) in enumerate(STEPS):
            step_card(i, title, sub, "waiting")
    st.stop()

# ── Validation ────────────────────────────────────────────────────────────────
if not topic.strip():
    st.warning("Please enter a research topic first.")
    st.stop()

# ── Pipeline ──────────────────────────────────────────────────────────────────
main_col, side_col = st.columns([3, 1], gap="large")

with side_col:
    st.markdown("#### Pipeline Progress")
    step_placeholders = [st.empty() for _ in STEPS]
    render_steps(step_placeholders, 0)

with main_col:

    # ── Step 1: Search ────────────────────────────────────────────────────────
    with st.spinner("Search agent is scouring the web…"):
        search_agent = build_search_agent()
        search_result = search_agent.invoke({
            "messages": [("user", f"find recent, reliable and detailed information about {topic}")]
        })
        search_text = extract_tool_output(search_result)

    render_steps(step_placeholders, 1)

    st.markdown(f"""
    <div class="result-panel">
      <h3>🔍 Search Results</h3>
      {"<pre>" + search_text + "</pre>" if search_text else '<p class="empty-note">No tool output captured from search agent.</p>'}
    </div>
    """, unsafe_allow_html=True)

    # ── Step 2: Reader ────────────────────────────────────────────────────────
    with st.spinner("Reader agent extracting deep content…"):
        reader_agent = build_reader_agent()
        reader_result = reader_agent.invoke({
            "messages": [("user",
                f"Based on the following search results about '{topic}', "
                f"pick the most relevant URL and scrape it for deeper content.\n\n"
                f"Search Results:\n{search_text[:800]}"
            )]
        })
        scraped_text = extract_tool_output(reader_result)

    render_steps(step_placeholders, 2)

    st.markdown(f"""
    <div class="result-panel">
      <h3>📄 Scraped Content</h3>
      {"<pre>" + scraped_text + "</pre>" if scraped_text else '<p class="empty-note">No tool output captured from reader agent.</p>'}
    </div>
    """, unsafe_allow_html=True)

    # ── Step 3: Writer ────────────────────────────────────────────────────────
    with st.spinner("Writer chain drafting your report…"):
        combined = (
            f"SEARCH RESULTS:\n{search_text}\n\n"
            f"SCRAPED RESULT:\n{scraped_text}"
        )
        report = writer_chain.invoke({"topic": topic, "research": combined})

    render_steps(step_placeholders, 3)

    st.markdown(f"""
    <div class="result-panel">
      <h3>📝 Research Report</h3>
      <pre>{report}</pre>
    </div>
    """, unsafe_allow_html=True)

    # ── Step 4: Critic ────────────────────────────────────────────────────────
    with st.spinner("Critic reviewing the report…"):
        feedback = critic_chain.invoke({"report": report})

    # All done
    for i, (title, sub) in enumerate(STEPS):
        with step_placeholders[i]:
            step_card(i, title, sub, "done")

    st.markdown(f"""
    <div class="result-panel">
      <h3>⚖️ Critic Feedback</h3>
      <div class="feedback-label">Quality Review</div>
      <pre>{feedback}</pre>
    </div>
    """, unsafe_allow_html=True)

    st.success("✅ Pipeline complete! Your research report is ready.")