#!/usr/bin/env python3
"""
GraphWiz Ireland — RAG Quality Test Suite
==========================================
Run from the project root with your conda env active:

    cd /Users/hirthickraj/Projects/graphwiz-ireland
    python3 test_rag_quality.py

Results are printed to the terminal AND saved to test_results.json
"""

import os, sys, json, time, re
from pathlib import Path
from datetime import datetime

# ── Project path setup ───────────────────────────────────────────────────────
ROOT = Path(__file__).parent
SRC  = ROOT / "src"
sys.path.insert(0, str(SRC))
os.chdir(ROOT)   # so relative dataset paths resolve correctly

# ── Load .env ────────────────────────────────────────────────────────────────
env_file = ROOT / ".env"
if env_file.exists():
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

# ── Validate prerequisites ───────────────────────────────────────────────────
def check_prereqs():
    errors = []
    if not os.environ.get("GROQ_API_KEY"):
        errors.append("GROQ_API_KEY not set — add it to .env or export it")
    ds = ROOT / "dataset" / "wikipedia_ireland"
    for f in ["chunks.json", "graphrag_index.json"]:
        if not (ds / f).exists():
            errors.append(f"Missing dataset file: dataset/wikipedia_ireland/{f}")
    if errors:
        print("Prerequisites not met:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)

check_prereqs()

# ── Lazy engine import (after path is set) ───────────────────────────────────
print("Loading RAG engine modules…")
try:
    from hybrid_retriever import HybridRetriever
    from groq_llm import GroqLLM
    from vrti_kg_retriever import VRTIKGRetriever
    from wikidata_reverse_search import WikidataReverseSearch
    from multi_agent_graphrag import GraphRAGOrchestrator
except ImportError as e:
    print(f"Import error: {e}")
    print("Make sure you are running from the project root with your GraphWiz conda env active.")
    sys.exit(1)

# ── Build engine directly (no Streamlit, no HuggingFace Hub) ─────────────────
def build_engine():
    groq_key = os.environ["GROQ_API_KEY"]
    MODEL_CLASSIFIER = "llama-3.1-8b-instant"
    MODEL_SPARQL     = "qwen-qwq-32b"
    MODEL_SYNTHESIS  = "llama-3.3-70b-versatile"

    print("  Building hybrid retriever…")
    retriever = HybridRetriever(
        chunks_file="dataset/wikipedia_ireland/chunks.json",
        graphrag_index_file="dataset/wikipedia_ireland/graphrag_index.json",
    )
    try:
        retriever.load_indexes()
        print("  Loaded pre-built HNSW/BM25 indexes")
    except Exception:
        print("  Building indexes from scratch (slow first run)…")
        retriever.build_semantic_index()
        retriever.build_keyword_index()
        retriever.save_indexes()

    print("  Connecting to Groq LLM…")
    llm_classifier = GroqLLM(api_key=groq_key, model=MODEL_CLASSIFIER)
    llm_sparql     = GroqLLM(api_key=groq_key, model=MODEL_SPARQL)
    llm_synthesis  = GroqLLM(api_key=groq_key, model=MODEL_SYNTHESIS)

    print("  Connecting to VRTI-KG…")
    try:
        vrti_retriever = VRTIKGRetriever(cache_ttl=3600)
        reverse_search = WikidataReverseSearch()
        vrti_ok = True
        print("  VRTI-KG ready")
    except Exception as exc:
        print(f"  VRTI-KG failed: {exc}")
        vrti_ok = False

    if not vrti_ok:
        print("ERROR: VRTI-KG required for testing")
        sys.exit(1)

    orchestrator = GraphRAGOrchestrator(
        retriever=retriever,
        vrti_retriever=vrti_retriever,
        reverse_search=reverse_search,
        classifier_llm=llm_classifier,
        sparql_llm=llm_sparql,
        synthesis_llm=llm_synthesis,
    )
    return orchestrator, retriever

# ── Test questions ────────────────────────────────────────────────────────────
TESTS = [
    # (category, question, expect_vrti_used, must_contain_words)
    ("BIO-person",   "Who was Michael Collins?",                   True,  ["Collins", "independence", "Cork"]),
    ("BIO-person",   "Tell me about Daniel O'Connell",             True,  ["O'Connell", "Catholic", "emancipation"]),
    ("BIO-person",   "Who was Grace O'Malley?",                    True,  ["O'Malley", "Mayo", "pirate"]),
    ("BIO-person",   "Who was W.B. Yeats?",                        True,  ["Yeats", "poet", "Nobel"]),
    ("BIO-person",   "Describe the life of Patrick Pearse",        True,  ["Pearse", "1916"]),
    ("BIO-person",   "Who was Countess Markievicz?",               True,  ["Markievicz"]),
    ("BIO-person",   "Tell me about Robert Emmet",                 True,  ["Emmet", "rebellion"]),
    ("BIO-person",   "Who was Wolfe Tone?",                        True,  ["Tone", "rebellion", "French"]),
    ("BIO-person",   "Who was Jonathan Swift?",                    True,  ["Swift", "Gulliver"]),
    ("BIO-person",   "Tell me about Oscar Wilde",                  True,  ["Wilde", "Dorian"]),
    ("TEMPORAL",     "Who were the most notable Irish writers of the 19th century?",  True,  ["century", "writer"]),
    ("TEMPORAL",     "Name Irish political figures from 1880 to 1922",                True,  ["1880", "1922"]),
    ("OCCUPATION",   "Who were the great Irish poets and playwrights?",               True,  ["poet", "playwright"]),
    ("OCCUPATION",   "Famous Irish revolutionaries",               True,  ["revolution", "republic"]),
    ("REVERSE-born", "Who was born in Cork?",                      True,  ["Cork"]),
    ("REVERSE-lived","Famous people from Dublin",                  True,  ["Dublin"]),
    ("GENDER",       "Name famous Irish women from history",       True,  ["women", "Ireland"]),
    ("EVENT",        "What was the Easter Rising of 1916?",        False, ["Easter", "1916", "rebellion"]),
    ("EVENT",        "Explain the Great Famine in Ireland",        False, ["famine", "potato", "emigration"]),
    ("EVENT",        "What was the Celtic Tiger economy?",         False, ["economy", "growth", "boom"]),
    ("EVENT+PERSON", "What was Michael Collins' role in the War of Independence?", True, ["Collins", "independence"]),
    ("PLACE",        "Tell me about the history of Dublin",        False, ["Dublin", "city"]),
]

# ── Helpers ───────────────────────────────────────────────────────────────────
def kw_check(answer: str, words: list) -> tuple:
    a = answer.lower()
    found = [w for w in words if w.lower() in a]
    return len(found), len(words), found

def run_query(orchestrator, retriever, question, use_vrti=True, top_k=5):
    return orchestrator.run(
        question=question,
        top_k=top_k,
        use_vrti_kg=use_vrti,
        use_wikipedia=True,
        semantic_weight=0.7,
        keyword_weight=0.3,
        use_community_context=False,
    )

# ── Main test loop ────────────────────────────────────────────────────────────
def main():
    print("\n" + "="*80)
    print("GraphWiz Ireland — RAG Quality Test Suite")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)

    orchestrator, retriever = build_engine()
    print("\nEngine ready. Starting tests…\n")

    log = []
    summary = {"PASS": 0, "PARTIAL": 0, "FAIL": 0, "ERROR": 0}

    for idx, (cat, question, expect_vrti, must_words) in enumerate(TESTS, 1):
        print(f"{'─'*80}")
        print(f"[{idx:02d}/{len(TESTS)}]  [{cat}]  {question}")

        try:
            t0 = time.time()
            result = run_query(orchestrator, retriever, question)
            elapsed = time.time() - t0

            answer  = result.get("answer", "")
            ctxs    = result.get("retrieved_contexts", [])
            intent  = result.get("query_intent", {})
            vrti_used = result.get("vrti_used", False)

            vrti_srcs = [c for c in ctxs if "vrti" in c.get("source_type","")]
            wiki_srcs = [c for c in ctxs if "wiki" in c.get("source_type","")]

            kw_n, kw_t, kw_found = kw_check(answer, must_words)
            vrti_ok = (vrti_used == expect_vrti)
            kw_ok   = kw_n >= max(1, kw_t // 2)

            if vrti_ok and kw_ok:
                grade = "PASS";    summary["PASS"] += 1
            elif vrti_ok or kw_ok:
                grade = "PARTIAL"; summary["PARTIAL"] += 1
            else:
                grade = "FAIL";    summary["FAIL"] += 1

            print(f"  Grade   : {grade}")
            print(f"  VRTI    : used={vrti_used} (expect={expect_vrti}) {'✓' if vrti_ok else '✗'}")
            print(f"  Keywords: {kw_n}/{kw_t} {kw_found} {'✓' if kw_ok else '✗'}")
            print(f"  Sources : VRTI={len(vrti_srcs)}, Wikipedia={len(wiki_srcs)}")
            print(f"  Intent  : type={intent.get('type','?')}  entities={intent.get('entity_names',[])}  loc={intent.get('location','')}")
            print(f"  Time    : {elapsed:.2f}s")
            print(f"\n  === ANSWER (first 700 chars) ===")
            snippet = answer[:700].replace("\n", "\n  ")
            print(f"  {snippet}")
            if len(answer) > 700:
                print(f"  … [{len(answer)-700} more chars]")

            sparql = result.get("sparql_query", "")
            if sparql and vrti_used:
                print(f"\n  SPARQL used: {sparql[:150].replace(chr(10),' ')}…")

            entry = {
                "idx": idx, "category": cat, "question": question,
                "grade": grade,
                "vrti_used": vrti_used, "expect_vrti": expect_vrti, "vrti_ok": vrti_ok,
                "vrti_src_count": len(vrti_srcs), "wiki_src_count": len(wiki_srcs),
                "kw_found": kw_n, "kw_total": kw_t, "kw_list": kw_found, "kw_ok": kw_ok,
                "intent": intent,
                "answer": answer,
                "sparql_query": sparql,
                "elapsed": round(elapsed, 2),
            }
            log.append(entry)

        except Exception as exc:
            import traceback
            print(f"  ERROR: {exc}")
            traceback.print_exc()
            summary["ERROR"] += 1
            log.append({"idx": idx, "category": cat, "question": question,
                        "grade": "ERROR", "error": str(exc)})

        print()

    # ── Summary ───────────────────────────────────────────────────────────────
    total = len(TESTS)
    print("="*80)
    print("RESULTS SUMMARY")
    print("="*80)
    for g in ("PASS","PARTIAL","FAIL","ERROR"):
        bar = "█" * summary[g]
        print(f"  {g:8s}: {summary[g]:3d}/{total}  {bar}")

    failed = [e for e in log if e.get("grade") in ("FAIL","PARTIAL","ERROR")]
    if failed:
        print("\nFAILED / PARTIAL:")
        for e in failed:
            print(f"  [{e['grade']}] [{e['category']}] {e['question']}")
            if e.get("grade") == "ERROR":
                print(f"    → {e.get('error','?')}")
            else:
                vi = "✓" if e.get("vrti_ok") else f"✗ (got {e.get('vrti_used')} expect {e.get('expect_vrti')})"
                ki = f"✓" if e.get("kw_ok") else f"✗ {e.get('kw_found')}/{e.get('kw_total')} {e.get('kw_list')}"
                print(f"    VRTI:{vi}  Keywords:{ki}")

    # ── Save ──────────────────────────────────────────────────────────────────
    out = ROOT / "test_results.json"
    out.write_text(json.dumps({
        "timestamp": datetime.now().isoformat(),
        "summary": summary,
        "results": log,
    }, indent=2))
    print(f"\nFull results → {out}")
    print("Share test_results.json to diagnose failures.\n")

if __name__ == "__main__":
    main()
