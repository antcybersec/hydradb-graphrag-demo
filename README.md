# Adverse-media screening on HydraDB: hosted demo

The hosted view of [hydradb-graphrag](https://github.com/antcybersec/hydradb-graphrag), an entry to HydraDB's
"Prove It" hackathon: an adverse-media screening desk for KYC/AML analysts on **HydraDB 0.5.0**, with
**SelfGraph 0.3.0** turning 609 news articles into the graph. It is measured on MultiHop-RAG against vector RAG on
the same text, with the same model and the same prompt.

| | strict accuracy (300 questions, pop-weighted) |
|---|---|
| ours: graph-routed agent | **73.5%** |
| SelfGraph GraphRAG, same graph | 60.4% |
| vector RAG, same chunks | 59.9% |

Ours minus vector RAG: +13.6 points, 95% paired-bootstrap interval +8.1 to +19.2.

## What this page shows, and where each part comes from

- **What's different:** four diagrams of how an answer is chosen, all drawn from real traces.
- **Screening desk:** a *snapshot* of the live desk's graph reads (`make app` in the main repo), for the 139
  most-mentioned people and organizations. Streamlit Cloud can't run the HydraDB server, so this tab replays those reads.
- **Every answer's path:** the committed answer files from `make eval` (`data/eval/`, `data/second/`), each with
  its trace of graph calls, the evidence the model saw, and a case-file export.
- **Scores:** the reports `make report` generates, copied verbatim.

Article text is **not** stored here. It is fetched at runtime from the MultiHop-RAG dataset on Hugging Face
(`yixuantt/MultiHopRAG`) and chunked exactly as the main repo chunks it: all 6,790 chunk ids and texts match.

## Run locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

To rerun every number from scratch, or to run the desk live against HydraDB, use the main repo:
`make setup data index graph eval app`.
