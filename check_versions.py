#!/usr/bin/env python3
"""
Post-build package version and import checker.
Called by src/app.py on HuggingFace Space startup to confirm the environment is healthy.
"""
import sys
import subprocess
import importlib


def check_package_version(package_name: str) -> str:
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "show", package_name],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            for line in result.stdout.split("\n"):
                if line.startswith("Version:"):
                    return line.split(":", 1)[1].strip()
        return "NOT FOUND"
    except Exception as e:
        return f"ERROR: {e}"


def test_import(module_name: str, from_name: str = None) -> str:
    try:
        module = importlib.import_module(module_name)
        if from_name:
            getattr(module, from_name)
        return "OK"
    except ImportError as e:
        return f"FAIL: {e}"
    except AttributeError as e:
        return f"FAIL: {e}"
    except Exception as e:
        return f"ERROR: {e}"


def main():
    print("=" * 70)
    print("GraphWiz Ireland — Environment Check")
    print("=" * 70)

    packages = [
        "sentence-transformers",
        "transformers",
        "torch",
        "numpy",
        "huggingface-hub",
        "streamlit",
        "hnswlib",
        "networkx",
        "rank-bm25",
        "openai",
        "scikit-learn",
        "scipy",
        "SPARQLWrapper",
    ]

    print("\nInstalled packages:")
    for pkg in packages:
        version = check_package_version(pkg)
        ok = version not in ("NOT FOUND",) and not version.startswith("ERROR")
        print(f"  {'OK' if ok else 'MISSING':6s}  {pkg:30s}  {version}")

    print("\nCritical imports:")
    lib_imports = [
        ("streamlit",             None),
        ("sentence_transformers", "SentenceTransformer"),
        ("huggingface_hub",       "hf_hub_download"),
        ("hnswlib",               None),
        ("openai",                "OpenAI"),
        ("networkx",              None),
        ("SPARQLWrapper",         None),
    ]
    all_passed = True
    for module, from_name in lib_imports:
        label  = f"from {module} import {from_name}" if from_name else f"import {module}"
        result = test_import(module, from_name)
        print(f"  {result:6s}  {label}")
        if not result.startswith("OK"):
            all_passed = False

    print("\nApplication modules:")
    sys.path.insert(0, "/app/src")
    app_imports = [
        ("groq_llm",        "GroqLLM"),
        ("hybrid_retriever","HybridRetriever"),
        ("vrti_kg_retriever","VRTIKGRetriever"),
        ("multi_agent_graphrag", "GraphRAGOrchestrator"),
        ("rag_engine",      "IrelandRAGEngine"),
    ]
    for module, from_name in app_imports:
        label  = f"from {module} import {from_name}"
        result = test_import(module, from_name)
        print(f"  {result:6s}  {label}")
        if not result.startswith("OK"):
            all_passed = False
            try:
                importlib.import_module(module)
            except Exception as e:
                print(f"          {type(e).__name__}: {e}")

    print("\n" + "=" * 70)
    print("All checks passed!" if all_passed else "Some checks FAILED — see above")
    print("=" * 70)
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
