"""Fake News Detector + Summarizer: simple web interface.

Run from the project root:
    streamlit run app/streamlit_app.py      (or: python run.py app)
"""
import html
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app.examples import EXAMPLES  # noqa: E402
from src.fetch import fetch_article  # noqa: E402
from src.pipeline import analyze, build_report_markdown  # noqa: E402
from src.predict import (FakeNewsPredictor, available_backends,  # noqa: E402
                         load_model_meta, verdict_from_prob)
from src.summarize import abstractive_available, extractive_summary  # noqa: E402

st.set_page_config(page_title="Fake News Checker", page_icon="📰", layout="wide")

CSS = """
<style>
.block-container {max-width: 1100px; padding-top: 2rem; padding-bottom: 4rem;}
header[data-testid="stHeader"] {background: transparent;}
.hero h1 {font-size: 2.3rem; margin: 0 0 .2rem 0; color:#111827;}
.hero p {font-size: 1.1rem; color:#4b5563; margin: 0 0 1.2rem 0;}
.steps {display:flex; gap:14px; margin: 0 0 1.4rem 0; flex-wrap: wrap;}
.step {flex:1; min-width:200px; background:#fff; border:1px solid #e5e7eb; border-radius:14px;
       padding:14px 16px; color:#1f2937;}
.step .n {display:inline-block; width:26px; height:26px; line-height:26px; text-align:center;
          border-radius:50%; background:#2563eb; color:#fff; font-weight:700; margin-right:8px;}
.step span {color:#6b7280; font-size:.92rem; display:block; margin-top:4px;}
.card {background:#fff; border:1px solid #e5e7eb; border-radius:16px; padding:20px 24px;
       box-shadow:0 1px 3px rgba(16,24,40,.06); color:#1f2937; height:100%;}
.card h3 {margin:0 0 .6rem 0; font-size:1.15rem; color:#111827;}
.verdict {border-radius:18px; padding:24px 28px; margin: .6rem 0 1.2rem 0; color:#1f2937;}
.verdict .top {display:flex; gap:18px; align-items:center;}
.verdict .icon {font-size:3rem; line-height:1;}
.verdict .title {font-size:2rem; font-weight:800; line-height:1.1;}
.verdict .sub {font-size:1.05rem; margin-top:4px;}
.verdict.fake  {background:#fef2f2; border:2px solid #fca5a5;} .verdict.fake .title {color:#b91c1c;}
.verdict.real  {background:#f0fdf4; border:2px solid #86efac;} .verdict.real .title {color:#15803d;}
.verdict.unsure{background:#fffbeb; border:2px solid #fcd34d;} .verdict.unsure .title {color:#b45309;}
.meter-wrap {margin-top:22px;}
.meter {position:relative; height:14px; border-radius:99px;
        background:linear-gradient(90deg,#22c55e 0%,#facc15 50%,#ef4444 100%);}
.marker {position:absolute; top:-6px; width:6px; height:26px; background:#111827;
         border-radius:3px; transform:translateX(-50%); box-shadow:0 0 0 2px #fff;}
.meter-labels {display:flex; justify-content:space-between; font-size:.85rem; color:#6b7280; margin-top:8px;}
.meaning {margin-top:14px; font-size:.98rem; color:#374151;}
.chip {display:inline-block; padding:4px 12px; border-radius:99px; margin:3px 5px 3px 0; font-size:.95rem;}
.chip.f {background:#fee2e2; color:#991b1b;} .chip.r {background:#dcfce7; color:#166534;}
.small {color:#6b7280; font-size:.88rem;}
.kp {margin: 0; padding-left: 1.1rem;} .kp li {margin-bottom:.45rem;}
div.stButton > button[kind="primary"] {font-size:1.1rem; padding:.65rem 2rem; border-radius:12px;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the model...")
def load_predictor(backend: str) -> FakeNewsPredictor:
    return FakeNewsPredictor(backend)


def highlight(text: str, weights) -> str:
    """Colour influential words in the article (red = fake, green = real)."""
    wmap = {w.lower(): v for w, v in weights}
    if not wmap:
        return html.escape(text)
    max_abs = max(abs(v) for v in wmap.values()) or 1.0
    out = []
    for part in re.split(r"(\W+)", text):
        v = wmap.get(part.lower())
        if v is None or not part.strip():
            out.append(html.escape(part))
            continue
        alpha = 0.25 + 0.6 * abs(v) / max_abs
        rgb = "239,68,68" if v > 0 else "34,197,94"
        out.append(f'<span style="background:rgba({rgb},{alpha:.2f});'
                   f'padding:1px 3px;border-radius:4px">{html.escape(part)}</span>')
    return "".join(out)


def set_example(name: str) -> None:
    title, body = EXAMPLES[name]
    st.session_state["article_text"] = f"{title}. {body}"
    st.session_state["mode"] = "Paste text"


VERDICT_UI = {
    "likely fake": ("fake", "🚩", "Looks FAKE",
                    "The writing style is very similar to articles labelled fake in the training data."),
    "likely real": ("real", "✅", "Looks REAL",
                    "The writing style is similar to normal, professional news reporting."),
    "uncertain": ("unsure", "🤔", "Not sure",
                  "The model cannot decide. The article has features of both kinds."),
}


def verdict_card(res) -> str:
    cls, icon, title, sub = VERDICT_UI[res["verdict"]]
    p = res["prob_fake"]
    score = f"{p:.0%} chance of being fake" if p >= 0.5 else f"{1 - p:.0%} chance of being real"
    return f"""
<div class="verdict {cls}">
  <div class="top"><div class="icon">{icon}</div>
    <div><div class="title">{title}</div>
         <div class="sub">{sub}<br><b>Model score: {score}</b></div></div></div>
  <div class="meter-wrap">
    <div class="meter"><div class="marker" style="left:{min(max(p, 0.02), 0.98) * 100:.1f}%"></div></div>
    <div class="meter-labels"><span>Real</span><span>Not sure</span><span>Fake</span></div>
  </div>
  <div class="meaning">⚠️ This is a guess based on <b>how the article is written</b>. It does
  <b>not</b> check whether the facts are true. Verify important claims with trusted sources.</div>
</div>"""


def chips(pairs, cls) -> str:
    if not pairs:
        return "<span class='small'>None found.</span>"
    return "".join(f"<span class='chip {cls}'>{html.escape(w)}</span>" for w, _ in pairs)


# =============================================================== header
st.markdown("""
<div class="hero"><h1>📰 Fake News Checker</h1>
<p>Paste a news article. Get a quick verdict, a short summary, and the reasons behind it.</p></div>
<div class="steps">
  <div class="step"><span class="n">1</span><b>Add an article</b><span>Paste the text or a web link</span></div>
  <div class="step"><span class="n">2</span><b>Press “Check article”</b><span>Takes a few seconds</span></div>
  <div class="step"><span class="n">3</span><b>Read the result</b><span>Verdict, summary and key words</span></div>
</div>
""", unsafe_allow_html=True)

backends = available_backends()
if not backends:
    st.error("No trained model found yet. In the terminal, run: `python run.py data` and then "
             "`python run.py train`. (For a quick demo only: `python run.py demo`.)")
    st.stop()

# =============================================================== sidebar
with st.sidebar:
    st.header("Options")
    num_sentences = st.slider("Summary length (sentences)", 1, 6, 3)
    explain_on = st.toggle("Show which words influenced the result", value=True)
    with st.expander("Advanced settings"):
        backend = st.selectbox("Model", backends, help=(
            "baseline = fast, classic model. transformer = DistilBERT. "
            "ensemble = both combined."))
        sum_options = ["extractive"] + (["abstractive"] if abstractive_available() else [])
        sum_backend = st.selectbox("Summary type", sum_options, help=(
            "extractive = picks the most important sentences (instant, never invents facts). "
            "abstractive = writes new text (needs a big one-time download)."))
        num_samples = st.slider("Explanation detail", 100, 1000, 300, step=100,
                                disabled=not explain_on,
                                help="Higher = more stable explanation but slower.")
    meta = load_model_meta(backend)
    demo_model = bool(meta.get("demo"))
    st.divider()
    st.subheader("About this model")
    if demo_model:
        st.warning("Demo model trained on fake sample data. Results are meaningless.")
    else:
        t = meta.get("test", {})
        if t:
            st.write(f"Score on its own test data: **{t.get('accuracy', 0):.0%} accurate**")
        st.caption("This score is optimistic. On articles from other websites the model "
                   "usually does worse. English news only.")

tab_single, tab_batch, tab_help = st.tabs(["🔍 Check an article", "📄 Check many (CSV)", "❓ Help"])

# =============================================================== single article
with tab_single:
    st.markdown("#### Step 1: Add an article")
    st.radio("How do you want to add it?", ["Paste text", "Paste a web link"],
             horizontal=True, key="mode", label_visibility="collapsed")
    if st.session_state["mode"] == "Paste text":
        c1, c2, _ = st.columns([1.3, 1.3, 3])
        names = list(EXAMPLES)
        c1.button("📘 Example: calm news style", on_click=set_example, args=(names[0],))
        c2.button("🚩 Example: sensational style", on_click=set_example, args=(names[1],))
        st.text_area("Article text", height=220, key="article_text", label_visibility="collapsed",
                     placeholder="Paste the headline and the full article here...")
    else:
        st.text_input("Link", key="article_url", label_visibility="collapsed",
                      placeholder="https://www.example.com/news/story")
        st.caption("Works for most news sites. If it fails, open the article and paste the text instead.")

    st.markdown("#### Step 2: Check it")
    if st.button("🔎 Check article", type="primary"):
        title, text = None, ""
        try:
            if st.session_state["mode"] == "Paste a web link":
                with st.spinner("Downloading the article..."):
                    art = fetch_article(st.session_state.get("article_url", ""))
                title, text = art["title"], f"{art['title']}. {art['text']}"
            else:
                text = st.session_state.get("article_text", "")
            if len(text.strip()) < 50:
                st.warning("Please add a longer text (at least a few sentences).")
            else:
                predictor = load_predictor(backend)
                with st.spinner("Reading the article..."):
                    st.session_state["result"] = analyze(
                        text, predictor, summary_backend=sum_backend,
                        num_sentences=num_sentences, explain=explain_on,
                        num_samples=num_samples, demo_model=demo_model, title=title)
                    st.session_state["result_text"] = text
        except ValueError as exc:
            st.error(str(exc))

    res = st.session_state.get("result")
    if res:
        st.markdown("#### Step 3: Your result")
        for w in res["warnings"]:
            st.warning(w, icon="⚠️")
        st.markdown(verdict_card(res), unsafe_allow_html=True)

        left, right = st.columns([1.15, 1])
        with left:
            s = res["summary"]
            kp = "".join(f"<li>{html.escape(p)}</li>" for p in s["key_points"])
            st.markdown(f"""<div class="card"><h3>📝 Short summary</h3>
<div>{html.escape(s['summary'])}</div>
{'<h3 style="margin-top:1rem">📌 Key points</h3><ul class="kp">' + kp + '</ul>' if kp else ''}
<div class="small" style="margin-top:.8rem">Summary type: {s['backend']}</div></div>""",
                        unsafe_allow_html=True)
            if s["note"]:
                st.info(s["note"])
        with right:
            fake_w = sorted([x for x in res["weights"] if x[1] > 0], key=lambda x: -x[1])[:7]
            real_w = sorted([x for x in res["weights"] if x[1] < 0], key=lambda x: x[1])[:7]
            if res["weights"]:
                st.markdown(f"""<div class="card"><h3>🔑 Why this result?</h3>
<div class="small">Words that pushed the model towards each side:</div>
<p style="margin:.7rem 0 .2rem 0"><b>🔴 Towards FAKE</b></p>{chips(fake_w, 'f')}
<p style="margin:.9rem 0 .2rem 0"><b>🟢 Towards REAL</b></p>{chips(real_w, 'r')}
<div class="small" style="margin-top:.9rem">A word is only a clue. The model looks at the
whole writing style, not single words.</div></div>""", unsafe_allow_html=True)
            else:
                st.markdown("""<div class="card"><h3>🔑 Why this result?</h3>
<div class="small">Word explanation is switched off (see the sidebar).</div></div>""",
                            unsafe_allow_html=True)

        if res["weights"]:
            with st.expander("📖 Read the article with highlighted words"):
                st.markdown("🔴 red = pushes towards fake &nbsp;&nbsp; 🟢 green = pushes towards real")
                st.markdown(highlight(st.session_state["result_text"], res["weights"]),
                            unsafe_allow_html=True)

        d1, d2, _ = st.columns([1.2, 1.2, 3])
        d1.download_button("⬇️ Save report", build_report_markdown(res),
                           "news_report.md", "text/markdown")
        d2.download_button("⬇️ Save as JSON", json.dumps(res, indent=2, default=list),
                           "news_report.json", "application/json")

# =============================================================== batch
with tab_batch:
    st.markdown("#### Check many articles at once")
    st.write("Upload a CSV file that has a column called **text** (a column called **title** is "
             "optional). You get a verdict and a short summary for every row.")
    template = "title,text\nExample headline,Paste the full article text here\n"
    st.download_button("⬇️ Download an empty template", template, "template.csv", "text/csv")
    up = st.file_uploader("Upload your CSV", type="csv")
    if up is not None:
        df = pd.read_csv(up)
        if "text" not in df.columns:
            st.error("The CSV needs a column called `text`.")
        else:
            limit = 500
            if len(df) > limit:
                st.info(f"Only the first {limit} rows are checked in the app.")
                df = df.head(limit)
            st.write(f"**{len(df)} articles** ready.")
            if st.button("🔎 Check all articles", type="primary"):
                predictor = load_predictor(backend)
                title = df["title"].fillna("") if "title" in df.columns else ""
                content = (title + ". " + df["text"].fillna("").astype(str)) \
                    if isinstance(title, pd.Series) else df["text"].fillna("").astype(str)
                with st.spinner("Checking..."):
                    probs = predictor.predict_proba(content.tolist())[:, 1]
                out = df.copy()
                out["fake_score"] = (probs * 100).round(1)
                out["verdict"] = [verdict_from_prob(p) for p in probs]
                out["summary"] = [" ".join(extractive_summary(t, 2)) for t in content]
                st.session_state["batch"] = out

    if "batch" in st.session_state:
        out = st.session_state["batch"]
        counts = out["verdict"].value_counts()
        c = st.columns(3)
        c[0].metric("🚩 Likely fake", int(counts.get("likely fake", 0)))
        c[1].metric("🤔 Not sure", int(counts.get("uncertain", 0)))
        c[2].metric("✅ Likely real", int(counts.get("likely real", 0)))
        st.dataframe(out, hide_index=True)
        st.download_button("⬇️ Download results (.csv)", out.to_csv(index=False),
                           "batch_results.csv", "text/csv")

# =============================================================== help
with tab_help:
    st.markdown("""
### How to read the result
- **Looks REAL / Looks FAKE** means the writing style matches real or fake news the model learned from.
- **Not sure** means the score is close to the middle. Do not rely on it.
- The coloured bar shows where the article sits between *real* (left) and *fake* (right).

### What this tool cannot do
- It does **not** check facts, sources or photos. A well-written lie can look "real", and a true
  but emotional article can look "fake".
- It only understands **English news**. Urdu / Roman Urdu text gives meaningless results.
- Opinion pieces, satire and very short texts are hard for it.
- It always gives an answer, even for text that is not news, so only paste real articles.

### Good habits
- Check who published the story and whether other trusted outlets report it.
- Treat this tool as a **second opinion**, never as the final answer.

### Summaries
The default summary picks the most important sentences from the article, so it never invents
facts. The optional "abstractive" summary writes new sentences and can occasionally make
mistakes.
""")
