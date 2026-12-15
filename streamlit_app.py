"""Hosted demo of the HydraDB "Prove It" entry: an adverse-media screening desk on HydraDB + SelfGraph.

Everything shown is read from files written by the main repo (github.com/antcybersec/hydradb-graphrag):
the answer files `make eval` writes, its generated reports, and a snapshot of the screening desk's live graph
reads. Streamlit Cloud cannot run the HydraDB server, so the desk replays those reads; `make app` runs it live.
Article text is fetched at runtime from the MultiHop-RAG dataset on Hugging Face, not shipped here.
"""
from __future__ import annotations

import datetime as dt
import io
import json
import re
import statistics
import urllib.request
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

HERE = Path(__file__).resolve().parent
DATA, ASSETS = HERE / "data", HERE / "assets"
REPO = "https://github.com/antcybersec/hydradb-graphrag"
CORPUS_URL = ("https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/refs%2Fconvert%2Fparquet/"
              "corpus/train/0000.parquet")
TYPES = ("comparison_query", "inference_query", "temporal_query", "null_query")
SHORT = {t: t.split("_")[0] for t in TYPES}
POP = {"comparison_query": 856, "inference_query": 816, "temporal_query": 583, "null_query": 301}  # full 2,556
NAME = {"rag": "vector RAG", "graphrag": "SelfGraph GraphRAG", "agent": "ours (graph-routed agent)"}
COLOR = {"rag": "#8a8f98", "graphrag": "#d9a441", "agent": "#2e7d5b"}

st.set_page_config(page_title="Adverse-media screening on HydraDB", page_icon="🔎", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;600&family=Caveat:wght@600&display=swap');
html, body, [class*="css"], .stMarkdown, p, li { font-family: 'Inter', system-ui, sans-serif; }
h1, h2, h3, h4 { font-family: 'Space Grotesk', 'Inter', sans-serif !important; letter-spacing: -0.01em; }
.eyebrow { color: #c2410c; font-family: 'Space Grotesk', sans-serif; font-weight: 700; letter-spacing: 0.08em;
           font-size: 0.85rem; text-transform: uppercase; margin-bottom: -0.6rem; }
.hand { color: #c2410c; font-family: 'Caveat', cursive; font-size: 1.55rem; line-height: 1.25; }
.block-container { padding-top: 3.6rem; max-width: 1300px; }
</style>""", unsafe_allow_html=True)


@st.cache_data
def answers(folder: str, system: str) -> dict[str, dict]:
    p = DATA / folder / f"{system}_eval.jsonl"
    return {r["qid"]: r for r in map(json.loads, p.read_text().splitlines())} if p.exists() else {}


@st.cache_data
def svg(name: str) -> str:
    return (ASSETS / f"{name}.svg").read_text()


@st.cache_data(show_spinner="Fetching the MultiHop-RAG articles from Hugging Face…", ttl=None)
def corpus_chunks() -> dict[str, dict]:
    """The same 200-word / 40-overlap chunks, with the same ids, as hp/corpus.py in the main repo."""
    raw = urllib.request.urlopen(CORPUS_URL, timeout=60).read()
    df = pd.read_parquet(io.BytesIO(raw))
    out = {}
    for i, r in enumerate(df.itertuples(index=False)):
        toks = r.body.split()
        if not toks:
            continue
        for j, k in enumerate(range(0, max(len(toks) - 40, 1), 160)):
            out[f"a{i:04d}:c{j:02d}"] = {"text": " ".join(toks[k:k + 200]), "source": r.source, "title": r.title,
                                         "date": pd.Timestamp(r.published_at).date().isoformat()}
    return out


def chunk_text():
    try:
        return corpus_chunks()
    except Exception as e:  # the page still works without article text
        st.warning(f"Could not fetch the article text from Hugging Face ({e}); showing chunk ids only.")
        return {}


def pop_weighted(recs: dict) -> float:
    by = {t: [r["strict"] for r in recs.values() if r["question_type"] == t] for t in TYPES}
    return sum(POP[t] * statistics.mean(v) for t, v in by.items() if v) / sum(POP[t] for t, v in by.items() if v)


def interval(report: str, other: str) -> str:
    m = re.search(rf"Agent minus {other}, pop-weighted strict: \*\*([+\-\d.]+) points\*\*, 95% paired bootstrap "
                  rf"interval ([+\-\d.]+) to ([+\-\d.]+)", report)
    return f"{m.group(1)} pts (95% interval {m.group(2)} to {m.group(3)})" if m else ""


EV = {s: answers("eval", s) for s in ("rag", "graphrag", "agent")}
REPORT = (DATA / "eval" / "report_eval.md").read_text()
acc = {s: 100 * pop_weighted(v) for s, v in EV.items()}
tok = {s: statistics.mean(r["tokens_in"] + r["tokens_out"] for r in v.values()) for s, v in EV.items()}

# ---------------- header ----------------
st.markdown('<div class="eyebrow">HydraDB · Prove It · KYC / AML adverse media</div>', unsafe_allow_html=True)
st.title("The graph decides where to look. The model writes one answer.")
st.markdown("An adverse-media desk a compliance analyst can audit: every answer shows its path and its sources. "
            "Built on **HydraDB 0.5.0**, with **SelfGraph 0.3.0** turning 609 news articles into the graph, and "
            "measured on **MultiHop-RAG** against vector RAG on the same text, with the same model and prompt.")
c = st.columns(5)
c[0].metric("ours · strict accuracy", f"{acc['agent']:.1f}%", f"{acc['agent'] - acc['rag']:+.1f} pts vs vector RAG")
c[1].metric("vector RAG", f"{acc['rag']:.1f}%")
c[2].metric("SelfGraph GraphRAG", f"{acc['graphrag']:.1f}%")
c[3].metric("tokens per answer", f"{tok['agent']:,.0f}", f"{tok['agent'] - tok['rag']:+,.0f} vs vector RAG",
            delta_color="inverse")
c[4].metric("graph time per answer", "9–24 ms", help="Two runs of the same code: 24 ms recorded during the eval, 9 ms on the clean-clone rerun.")
st.caption(f"300 questions (75 per type, reweighted to the full 2,556), gemini-3.5-flash-lite for every system, strict "
           f"exact match, no LLM judge. Ours minus vector RAG: {interval(REPORT, 'rag')}. Source: [{REPO}]({REPO})")

tabs = st.tabs(["What's different", "Screening desk", "Every answer's path", "Scores", "Rerun every number"])

# ---------------- 1. what's different ----------------
with tabs[0]:
    st.markdown('<div class="hand">Same question, same 609 articles, same model, same prompt. The only thing that '
                'differs is how the evidence is chosen.</div>', unsafe_allow_html=True)
    st.subheader("1 · Same question, two paths")
    st.image(svg("two-paths"), width="stretch")
    st.caption("Question q0308 from the eval sample. Every box on the right is a line in that answer's trace; open "
               "it in “Every answer's path”.")
    st.subheader("2 · The screening desk is a two-hop walk over typed edges")
    st.image(svg("desk"), width="stretch")
    st.caption("Real reads from the graph: subject ← MENTIONS ← articles → MENTIONS → people and organizations. "
               "Try any name in the “Screening desk” tab.")
    st.subheader("3 · “No source” is decided in code, before any model call")
    st.image(svg("refuse"), width="stretch")
    st.caption("The refusal rule was tuned by looking at the type labels of all 2,556 questions, the eval sample "
               "included: read its refusal rates as in-sample (README, “The benchmark, and what it does not have”).")
    st.subheader("4 · What is in HydraDB, and who reads it")
    st.image(svg("graph-map"), width="stretch")
    st.markdown('<div class="hand">A graph alone is not enough: SelfGraph’s generic retrieve() over the same graph '
                'found less evidence than vector search (50.3% vs 62.3%). The gain comes from planning the lookup '
                'in code, then asking the graph for exactly the relation the question names.</div>',
                unsafe_allow_html=True)

# ---------------- 2. screening desk ----------------
with tabs[1]:
    snap = json.loads((DATA / "desk_snapshot.json").read_text())
    st.markdown("Type or pick a customer, counterparty or beneficial owner: every article that names them, by outlet "
                "and date, as the record stood on any day, and who else those articles name.")
    st.info(f"Streamlit Cloud can't run the HydraDB server, so this tab replays a snapshot of the live graph reads "
            f"(taken {snap['made_at'].replace('T', ' ')}, {len(snap['subjects'])} most-mentioned people and "
            f"organizations). `make app` in the repo runs the same screen live against HydraDB.", icon="ℹ️")
    names = sorted(snap["subjects"], key=str.lower)
    name = st.selectbox("subject", names, index=names.index("Sam Bankman-Fried"))
    for i, e in enumerate(snap["subjects"][name]):
        if not e["articles"]:
            continue
        df = pd.DataFrame(e["articles"]).sort_values("date")
        with st.expander(f"{e['name']} · {e['type']} · match {e['score']:.2f} · {len(df)} articles · "
                         f"{df['outlet'].nunique()} outlets", expanded=(i == 0)):
            lo, hi = dt.date.fromisoformat(df["date"].min()), dt.date.fromisoformat(df["date"].max())
            asof = st.slider("as the record stood on", lo, hi, hi, key=f"asof{name}{i}") if lo < hi else hi
            seen = df[df["date"] <= asof.isoformat()]
            a, b = st.columns([2, 1])
            a.dataframe(seen[["date", "outlet", "title", "url"]], hide_index=True, width="stretch",
                        column_config={"url": st.column_config.LinkColumn("source")})
            b.bar_chart(seen.groupby("outlet").size().sort_values(ascending=False), horizontal=True)
            if e["associates"]:
                st.markdown("**named alongside them** (people and organizations in the same articles; spaCy "
                            "extraction, so a short name like “Ellison” is not yet merged with its full form)")
                st.dataframe(pd.DataFrame(e["associates"]), hide_index=True, width="stretch")
            st.caption(f"graph reads: entities.find → relations.list(type=MENTIONS, to_entity={e['id']}) → "
                       f"entities.get × {len(df)} → relations.list(type=MENTIONS, from_entity=each article). "
                       "Dates come from Article nodes, not from a model.")

# ---------------- 3. every answer's path ----------------
with tabs[2]:
    agent = EV["agent"]
    text = chunk_text()
    t = st.radio("question type", [SHORT[x] for x in TYPES], index=2, horizontal=True)
    ids = [q for q, r in agent.items() if SHORT[r["question_type"]] == t]
    qid = st.selectbox("question", ids, index=ids.index("q0308") if "q0308" in ids else 0,
                       format_func=lambda q: f"{q} · {agent[q]['query'][:115]}…")
    r = agent[qid]
    st.markdown(f"#### {r['query']}")
    cols = st.columns(3)
    for col, s in zip(cols, ("agent", "rag", "graphrag")):
        x = EV[s].get(qid)
        if x:
            col.metric(NAME[s], x["answer"][:40], help=x.get("reasoning", ""))
            rec = "n/a" if x["evidence_recall"] is None else f"{100 * x['evidence_recall']:.0f}%"
            col.caption(f"{'✅' if x['strict'] else '❌'} gold: {x['gold']} · evidence recall {rec} · "
                        f"{x['tokens_in'] + x['tokens_out']:,} tokens · {x['llm_calls']} model call(s)")
    st.markdown("**The path** (every graph call by name, with its rows and time)")
    for step in r["trace"]:
        n = step["call"]
        if n == "plan":
            st.markdown(f"- **plan, in code, no model:** outlets named → `{step['publishers']}` · dates → "
                        f"`{step['dates']}` · outlets with no Publisher node → `{step['absent']}`")
        elif "ms" in step:
            st.markdown(f"- **HydraDB · `{n}`** ({', '.join(step['args'])}) → {step['rows']} rows in {step['ms']} ms")
        elif n == "selected":
            st.markdown(f"- **selected articles:** `{step['articles']}`")
        elif n == "refuse":
            st.markdown(f"- **refused in code:** {step['reason']} → `{step['names']}` · no model call")
    st.markdown(f"**composer (one model call):** {r.get('reasoning') or '—'}")
    cited = r.get("citations", [])
    st.markdown("**Evidence the model saw**, cited chunks first")
    for cid in sorted(r.get("selected_chunks", []), key=lambda c: c not in cited):
        ch = text.get(cid, {})
        with st.expander(("✅ cited · " if cid in cited else "") + f"{cid} · {ch.get('source', '')} · "
                         f"{ch.get('date', '')} · {ch.get('title', '')[:90]}"):
            st.write(ch.get("text", "(article text not loaded)"))
    rag = EV["rag"].get(qid)
    if rag:
        with st.expander("What vector RAG saw for the same question (its top 10 chunks)"):
            for cid in rag.get("selected_chunks", []):
                ch = text.get(cid, {})
                st.markdown(f"- `{cid}` · {ch.get('source', '')} · {ch.get('date', '')} · {ch.get('title', '')[:100]}")
    case = {"question": r["query"], "answer": r["answer"], "gold": r["gold"], "reasoning": r.get("reasoning"),
            "citations": cited, "path": r["trace"], "evidence": r.get("selected_chunks", []),
            "evidence_text": {c: text.get(c, {}).get("text") for c in r.get("selected_chunks", [])},
            "model": "gemini-3.5-flash-lite", "tokens": r["tokens_in"] + r["tokens_out"], "graph_ms": r["graph_ms"],
            "exported_at": dt.datetime.now().isoformat(timespec="seconds")}
    st.download_button("Export case file (JSON audit trail)", json.dumps(case, indent=2, default=str),
                       file_name=f"case-{qid}.json", type="primary")

# ---------------- 4. scores ----------------
with tabs[3]:
    fig = go.Figure()
    for s in ("rag", "graphrag", "agent"):
        ys = [100 * statistics.mean(r["strict"] for r in EV[s].values() if r["question_type"] == x) for x in TYPES]
        fig.add_bar(name=NAME[s], x=[SHORT[x] for x in TYPES] + ["pop-weighted"], y=ys + [acc[s]],
                    marker_color=COLOR[s], text=[f"{y:.0f}%" for y in ys + [acc[s]]], textposition="outside")
    fig.update_layout(barmode="group", yaxis_title="strict accuracy (%)", yaxis_range=[0, 112], height=420,
                      margin=dict(t=10, b=10), plot_bgcolor="#faf9f5", paper_bgcolor="#faf9f5",
                      legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, width="stretch")
    st.markdown("The gain is in **comparison** and **temporal** questions, the ones that name outlets and dates. "
                "Inference questions barely move, and every system answers the unanswerable ones.")
    st.markdown(REPORT)
    st.markdown("#### Same frozen code, second model (gemini-3.1-flash-lite)")
    st.markdown((DATA / "second" / "report_eval.md").read_text().split("\n", 2)[2])
    st.markdown((DATA / "recall_full.md").read_text())
    b = json.loads((DATA / "graph_build.json").read_text())
    st.caption(f"The graph: {b['articles']} articles · {b['entities']:,} entities · {b['mentions']:,} MENTIONS edges · "
               f"{b['relations']:,} other relations · extraction: {b['extraction']} · {b['llm_calls']} model calls to "
               f"build · {b['seconds'] / 60:.0f} min on a 16 GB Mac mini.")

# ---------------- 5. rerun ----------------
with tabs[4]:
    st.markdown(f"Every number on this site is read from files that one command rewrites. Repo: [{REPO}]({REPO})")
    st.code("""git clone https://github.com/antcybersec/hydradb-graphrag && cd hydradb-graphrag
make setup      # venv (Python 3.12 via uv), pinned deps, spaCy model
make data       # download MultiHop-RAG, write the seeded samples
make index      # on-device BGE embeddings
make graph      # start HydraDB (local filesystem store), build the graph: zero LLM calls
make eval       # three systems on the eval sample, evidence recall on all 2,556, report
make app        # the screening desk, live on HydraDB""", language="bash")
    st.markdown("""
Every model answer is cached under `cache/llm/`, keyed by model, prompt and schema, so `make eval` replays every
figure **at zero cost, with no API key**. `FRESH=1 make eval` re-asks the model.

**Checked from a clean clone (2026-12-14):** no `.env`, the committed answer files deleted. Embeddings came back
bit-identical, the graph rebuilt with the same counts, and **all 1,498 answers across both models matched field
for field**. Only timings moved (agent graph time 24 → 9 ms a question).

#### What it does not prove, stated before you find it
- **MultiHop-RAG has no official test split.** We tuned on a seeded 80-question dev slice and report on a disjoint
  seeded 300-question slice. Accuracy covers those 300 (free-tier quota), and evidence recall covers all 2,556.
- **One rule saw every question's type label.** The in-code refusal was tuned on all 2,556 type labels, the eval
  sample included. It refuses 1 of the 225 answerable eval questions; null accuracy is 100% for every system.
- **The gain is concentrated** in comparison (+20 pts) and temporal (+27 pts) questions. Inference: +2.7 pts on
  one model, 0 on the other.
- **The GraphRAG baseline's latency** (≈16 s) comes from a SelfGraph 0.3.0 entity scan that is fixed upstream but
  not yet released. Its accuracy and recall stand, but its latency doesn't represent current SelfGraph.
- **Failed runs are kept**, in `results/runs/`, with what changed in each.
""")
