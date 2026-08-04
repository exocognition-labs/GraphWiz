"""
Ireland RAG Engine — Multi-Agent GraphRAG
==========================================
Orchestrates hybrid Wikipedia retrieval, VRTI-KG SPARQL queries,
and Groq LLM inference via a 5-agent pipeline.

Agent model assignment (Groq free tier — 14,400 req/day):
  Classifier  → llama-3.1-8b-instant    (fastest, query intent parsing)
  SPARQL Gen  → qwen-qwq-32b            (reasoning model, best SPARQL quality)
  Synthesis   → llama-3.3-70b-versatile (highest answer quality)
"""

import time
import hashlib
from typing import Dict, Optional

from hybrid_retriever import HybridRetriever
from groq_llm import GroqLLM
from vrti_kg_retriever import VRTIKGRetriever
from wikidata_reverse_search import WikidataReverseSearch
from multi_agent_graphrag import GraphRAGOrchestrator


MODEL_CLASSIFIER = "llama-3.1-8b-instant"
MODEL_SPARQL     = "llama-3.3-70b-versatile"   # was qwen-qwq-32b — 30-90s reasoning model
MODEL_SYNTHESIS  = "llama-3.3-70b-versatile"


class IrelandRAGEngine:
    """
    Full RAG engine for the Ireland knowledge base.

    Exposes a single answer_question() method; internally routes through
    the multi-agent GraphRAG orchestrator with task-specific LLMs.
    """

    def __init__(
        self,
        chunks_file: str = "dataset/wikipedia_ireland/chunks.json",
        graphrag_index_file: str = "dataset/wikipedia_ireland/graphrag_index.json",
        groq_api_key: Optional[str] = None,
        groq_model: str = MODEL_SYNTHESIS,
        use_cache: bool = True,
    ):
        print("[INFO] Initialising Ireland RAG Engine…")

        # ── Wikipedia hybrid retriever ────────────────────────
        self.retriever = HybridRetriever(
            chunks_file=chunks_file,
            graphrag_index_file=graphrag_index_file,
        )
        try:
            self.retriever.load_indexes()
        except Exception:
            print("[INFO] Pre-built indexes not found — building now…")
            self.retriever.build_semantic_index()
            self.retriever.build_keyword_index()
            self.retriever.save_indexes()

        # ── Task-specific LLM instances ───────────────────────
        self.llm_classifier = self._make_llm(groq_api_key, MODEL_CLASSIFIER)
        self.llm_sparql     = self._make_llm(groq_api_key, MODEL_SPARQL)
        self.llm_synthesis  = self._make_llm(groq_api_key, groq_model)
        self.llm            = self.llm_synthesis   # convenience alias

        # ── VRTI-KG components ────────────────────────────────
        try:
            self.vrti_retriever = VRTIKGRetriever(cache_ttl=3600)
            self.reverse_search = WikidataReverseSearch()
            self.vrti_enabled   = True
            print("[INFO] VRTI-KG retriever ready")
        except Exception as exc:
            print(f"[WARN] VRTI-KG init failed: {exc} — continuing Wikipedia-only")
            self.vrti_retriever = None
            self.reverse_search = None
            self.vrti_enabled   = False

        # ── Multi-agent orchestrator ──────────────────────────
        if self.vrti_enabled:
            self.orchestrator = GraphRAGOrchestrator(
                retriever=self.retriever,
                vrti_retriever=self.vrti_retriever,
                reverse_search=self.reverse_search,
                classifier_llm=self.llm_classifier,
                sparql_llm=self.llm_sparql,
                synthesis_llm=self.llm_synthesis,
            )
            print("[INFO] Multi-Agent GraphRAG orchestrator ready")
            print(f"  Classifier : {MODEL_CLASSIFIER}")
            print(f"  SPARQL     : {MODEL_SPARQL}")
            print(f"  Synthesis  : {groq_model}")
        else:
            self.orchestrator = None

        # ── Cache ─────────────────────────────────────────────
        self.use_cache    = use_cache
        self.cache: Dict  = {}
        self.cache_hits   = 0
        self.cache_misses = 0

        # ── Stats ─────────────────────────────────────────────
        self.vrti_queries_count = 0
        self.vrti_hits_count    = 0

        print("[SUCCESS] RAG Engine ready!")

    # ── Public API ────────────────────────────────────────────────────────────

    def answer_question(
        self,
        question: str,
        top_k: int = 5,
        semantic_weight: float = 0.7,
        keyword_weight: float = 0.3,
        use_community_context: bool = True,
        use_vrti_kg: bool = True,
        use_wikipedia: bool = True,
        return_debug_info: bool = False,
    ) -> Dict:
        """Answer a question about Ireland using Multi-Agent GraphRAG."""
        start = time.time()

        query_hash = self._hash_query(
            question,
            use_vrti_kg=use_vrti_kg,
            use_wikipedia=use_wikipedia,
            use_community_context=use_community_context,
        )
        if self.use_cache and query_hash in self.cache:
            self.cache_hits += 1
            cached = self.cache[query_hash].copy()
            cached["cached"] = True
            cached["response_time"] = time.time() - start
            return cached

        self.cache_misses += 1

        if self.orchestrator and (use_vrti_kg or use_wikipedia):
            response = self.orchestrator.run(
                question=question,
                top_k=top_k,
                use_vrti_kg=use_vrti_kg and self.vrti_enabled,
                use_wikipedia=use_wikipedia,
                semantic_weight=semantic_weight,
                keyword_weight=keyword_weight,
                use_community_context=use_community_context,
            )
        else:
            response = self._wikipedia_only_answer(
                question, top_k, semantic_weight, keyword_weight, use_community_context
            )

        if response.get("vrti_used"):
            self.vrti_hits_count += 1
        self.vrti_queries_count += 1

        if return_debug_info:
            response["debug"] = {
                "cache_stats":   self.get_cache_stats(),
                "agent_results": response.get("agent_results", {}),
                "query_intent":  response.get("query_intent", {}),
            }

        if self.use_cache:
            self.cache[query_hash] = response.copy()

        return response

    def get_cache_stats(self) -> Dict:
        total = self.cache_hits + self.cache_misses
        rate  = (self.cache_hits / total * 100) if total else 0
        return {
            "cache_size":    len(self.cache),
            "cache_hits":    self.cache_hits,
            "cache_misses":  self.cache_misses,
            "total_queries": total,
            "hit_rate":      f"{rate:.1f}%",
        }

    def clear_cache(self):
        self.cache.clear()
        self.cache_hits = self.cache_misses = 0
        print("[INFO] Cache cleared")

    def get_stats(self) -> Dict:
        stats = {
            "total_chunks":      len(self.retriever.chunks),
            "total_communities": len(self.retriever.graphrag_index.get("communities", {})),
            "cache_stats":       self.get_cache_stats(),
            "model_assignment": {
                "classifier": MODEL_CLASSIFIER,
                "sparql_gen": MODEL_SPARQL,
                "synthesis":  MODEL_SYNTHESIS,
            },
        }
        if self.vrti_enabled:
            stats["vrti_stats"] = {
                "total_queries":   self.vrti_queries_count,
                "successful_hits": self.vrti_hits_count,
                "hit_rate": (
                    f"{self.vrti_hits_count / self.vrti_queries_count * 100:.1f}%"
                    if self.vrti_queries_count else "0%"
                ),
            }
        return stats

    # ── Private helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _make_llm(api_key: Optional[str], model: str) -> GroqLLM:
        try:
            return GroqLLM(api_key=api_key, model=model)
        except Exception:
            print(f"[WARN] Could not initialise model '{model}', using synthesis fallback")
            return GroqLLM(api_key=api_key, model=MODEL_SYNTHESIS)

    @staticmethod
    def _hash_query(query: str, **settings) -> str:
        key = query.lower().strip() + str(sorted(settings.items()))
        return hashlib.md5(key.encode()).hexdigest()

    def _wikipedia_only_answer(
        self,
        question: str,
        top_k: int,
        semantic_weight: float,
        keyword_weight: float,
        use_community_context: bool,
    ) -> Dict:
        """Pure Wikipedia path — used when VRTI is disabled or unavailable."""
        start = time.time()

        chunks = self.retriever.hybrid_search(
            query=question,
            top_k=top_k,
            semantic_weight=semantic_weight,
            keyword_weight=keyword_weight,
        )

        contexts = [
            {
                "text":           r.text,
                "source_title":   r.source_title,
                "source_url":     r.source_url,
                "combined_score": r.combined_score,
                "semantic_score": r.semantic_score,
                "keyword_score":  r.keyword_score,
                "community_id":   r.community_id,
                "source_type":    getattr(r, "source_type", "wikipedia"),
            }
            for r in chunks
        ]

        community_summaries = []
        if use_community_context:
            seen = list({r.community_id for r in chunks if r.community_id >= 0})[:2]
            for cid in seen:
                cc = self.retriever.get_community_context(cid)
                if cc:
                    community_summaries.append({
                        "community_id": cid,
                        "top_entities": [e["entity"] for e in cc.get("top_entities", [])[:5]],
                        "sources":      cc.get("sources", [])[:3],
                    })

        gen_start  = time.time()
        llm_result = self.llm.generate_with_citations(
            question=question, contexts=contexts, max_contexts=top_k
        )
        gen_time = time.time() - gen_start

        return {
            "question":           question,
            "answer":             llm_result["answer"],
            "citations":          llm_result["citations"],
            "num_contexts_used":  llm_result["num_contexts_used"],
            "communities":        community_summaries,
            "cached":             False,
            "response_time":      time.time() - start,
            "retrieval_time":     gen_start - start,
            "generation_time":    gen_time,
            "vrti_used":          False,
            "vrti_results_count": 0,
            "sparql_query":       None,
            "retrieved_contexts": contexts,
        }
