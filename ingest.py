import json
import os
from pathlib import Path

from dotenv import load_dotenv

from sources.stackexchange import collect_stackexchange
from sources.tavily import collect_tavily
from sources.tourism import collect_tourism
from sources.unesco import collect_heritage
from sources.wikivoyage import collect_guides


def main():
    load_dotenv()
    if not os.environ.get("PINECONE_API_KEY"):
        raise SystemExit("PINECONE_API_KEY is missing")
    if not os.environ.get("TAVILY_API_KEY"):
        raise SystemExit("TAVILY_API_KEY is missing (free key at https://app.tavily.com)")
    print("[ingest] starting", flush=True)
    guides, centers = collect_guides()
    print("[ingest] fetching UNESCO sites", flush=True)
    heritage = collect_heritage(centers)
    print(f"[ingest] unesco returned {len(heritage)} chunks", flush=True)
    print("[ingest] fetching tourism board pages", flush=True)
    board = collect_tourism()
    print(f"[ingest] tourism returned {len(board)} chunks", flush=True)
    print("[ingest] fetching Travel Stack Exchange questions", flush=True)
    answers = collect_stackexchange(centers)
    print("[ingest] searching trusted travel sites with Tavily", flush=True)
    web = collect_tavily(centers)
    chunks = guides + heritage + board + answers + web
    path = Path("data/chunks.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [chunk.model_dump(exclude_none=True) for chunk in chunks]
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(f"[ingest] wrote {len(chunks)} chunks to {path}", flush=True)
    print(f"[ingest] upserting {len(chunks)} chunks", flush=True)
    from core.store import upsert_chunks

    upsert_chunks(chunks)
    print(f"[ingest] done: {len(chunks)} chunks in Pinecone", flush=True)
    from core.destinations import add_destination_records

    print("[ingest] updating destination temperatures, cost, and transit", flush=True)
    add_destination_records(centers)


if __name__ == "__main__":
    main()
