"""Unified CLI for HyperHierarchicalRAG v2.0 Agent Plugin (`hyper-rag`)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from hyperhierarchical_rag.engine import RAGEngine


async def _run_async(args: argparse.Namespace) -> dict[str, Any]:
    engine = RAGEngine.from_env()
    await engine.initialize()

    if args.command == "health":
        return await engine.get_health()
    if args.command == "ingest":
        text = Path(args.file).read_text(encoding="utf-8") if args.file else args.text
        if not text:
            raise ValueError("Provide --text or --file")
        return await engine.ingest(text, doc_id=args.doc_id)
    if args.command == "recall":
        res = await engine.recall(
            query=args.query,
            mode=args.mode,
            top_k=args.top_k,
            max_hops=args.max_hops,
            hop_policy=args.hop_policy,
            session_id=args.session_id,
            synthesize=args.synthesize,
        )
        return res.to_dict()
    if args.command == "remember":
        objs = [o.strip() for o in (args.objects or "").split(",") if o.strip()]
        return await engine.remember(
            description=args.text,
            involved_objects=objs,
            session_id=args.session_id,
            confidence=args.confidence,
        )
    if args.command == "consolidate":
        rep = await engine.consolidate(session_id=args.session_id)
        return rep.to_dict()
    if args.command == "visualize":
        return await engine.visualize_graph(fmt=args.format, max_nodes=args.max_nodes)
    raise ValueError(f"Unknown command: {args.command}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="hyper-rag",
        description="HyperHierarchicalRAG v2.1 — 4-Tier Cognitive Memory & Adaptive Multi-Hop CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    serve_p = sub.add_parser("serve", help="Start the MCP server (stdio or streamable-http)")
    serve_p.add_argument("--transport", choices=("stdio", "streamable-http", "sse"), default="stdio")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8765)

    ing_p = sub.add_parser("ingest", help="Ingest text or a file into L0+L1 memory")
    ing_p.add_argument("--text", default=None)
    ing_p.add_argument("--file", default=None)
    ing_p.add_argument("--doc-id", default=None)

    rec_p = sub.add_parser("recall", help="Run Retrieval-First 4-tier hybrid recall")
    rec_p.add_argument("query")
    rec_p.add_argument("--mode", default="hybrid", choices=("hybrid", "local", "global", "naive", "mix", "bypass"))
    rec_p.add_argument("--top-k", type=int, default=8)
    rec_p.add_argument("--hop-policy", default="adaptive", choices=("adaptive", "fixed"))
    rec_p.add_argument("--max-hops", type=int, default=6)
    rec_p.add_argument("--session-id", default="default")
    rec_p.add_argument("--synthesize", action="store_true")

    rem_p = sub.add_parser("remember", help="Record an L2 working memory point")
    rem_p.add_argument("--text", required=True)
    rem_p.add_argument("--objects", default="", help="Comma-separated entity names")
    rem_p.add_argument("--session-id", default="default")
    rem_p.add_argument("--confidence", type=float, default=0.85)

    con_p = sub.add_parser("consolidate", help="Consolidate L2 memories into L1 hypergraph")
    con_p.add_argument("--session-id", default=None)

    sub.add_parser("health", help="Show 4-tier memory & L3 calibration health")

    viz_p = sub.add_parser("visualize", help="Render live hypergraph as mermaid, html, or json")
    viz_p.add_argument("--format", choices=("mermaid", "html", "json"), default="mermaid")
    viz_p.add_argument("--max-nodes", type=int, default=60)

    args = parser.parse_args(argv)
    if args.command == "serve":
        from hyperhierarchical_rag.mcp_server import main as mcp_main

        mcp_main(["--transport", args.transport, "--host", args.host, "--port", str(args.port)])
        return 0

    output = asyncio.run(_run_async(args))
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
