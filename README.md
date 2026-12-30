---
title: GraphWiz Ireland
emoji: 🍀
colorFrom: green
colorTo: yellow
sdk: streamlit
sdk_version: "1.36.0"
app_file: src/app.py
python_version: "3.11"
pinned: false
license: mit
---

# GraphWiz Ireland

MSc Computer Science (Data Science) dissertation at **Trinity College Dublin**, supervised by Prof. Declan O'Sullivan and Dr Alex Randles.

A five-agent pipeline that classifies a natural-language question, generates CIDOC-CRM SPARQL over the **Virtual Record Treasury of Ireland (VRTI)** knowledge graph, runs hybrid HNSW + BM25 retrieval alongside it, and returns a cited answer.

## Evaluation Results (22-Query Benchmark)

| Grading Method | Passed | Assessable | Pass Rate |
| --- | ---: | ---: | ---: |
| Automated keyword grader | 14 | 17 | **82%** |
| Manual review of every transcript | 8 | 18 | **44%** |

- **Median end-to-end latency:** 7.5 s
- *Note: Small self-authored benchmark set — read the direction (automated eval inflation vs. manual transcript grading), not the exact percentage.*

## What the Automated Grader Missed
- **"Who was W.B. Yeats?"** — The graph returned other individuals named Yeats rather than the poet. The system honestly stated this, and the keyword grader still marked it a pass because `"Yeats"` appeared in the response.
- **"Tell me about the history of Dublin."** — The response discussed Galway while repeating `"Dublin"` from the question, and the keyword check passed it.

## Stack
Python · LangGraph / Multi-Agent Orchestration · CIDOC-CRM SPARQL · Hybrid HNSW + BM25 · Streamlit
