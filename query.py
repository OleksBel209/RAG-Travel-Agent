import argparse
import os

from dotenv import load_dotenv

from core.schema import ENTITY_TYPES, SOURCES
from core.store import search
from sources.chunking import PRICE_BANDS, TOPIC_LABELS


def main():
    print("[query] searching", flush=True)
    load_dotenv()
    if not os.environ.get("PINECONE_API_KEY"):
        raise SystemExit("PINECONE_API_KEY is missing")
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--destination")
    parser.add_argument("--entity-type")
    parser.add_argument("--topic")
    parser.add_argument("--price-band")
    parser.add_argument("--source")
    args = parser.parse_args()
    check("entity type", args.entity_type, set(ENTITY_TYPES))
    check("topic", args.topic, {value for value, _label in TOPIC_LABELS})
    check("price band", args.price_band, {value for value, _label in PRICE_BANDS})
    check("source", args.source, set(SOURCES))
    response = search(
        args.query,
        destination=args.destination,
        entity_type=args.entity_type,
        topic=args.topic,
        price_band=args.price_band,
        source=args.source,
    )
    hits = response.result.hits
    if not hits:
        print("no results")
        return
    for rank, hit in enumerate(hits, start=1):
        fields = hit.fields
        print(
            f"{rank}. {hit.score:.4f}  {fields.get('destination')}  {fields.get('name')}  "
            f"{fields.get('section')}  {fields.get('topic')}  {fields.get('price_band') or '-'}  "
            f"{fields.get('entity_type')}  {fields.get('source')}"
        )
        print(fields.get("chunk_text", ""))
        print()


def check(name, value, allowed):
    if value and value not in allowed:
        raise SystemExit(f"unknown {name}: {value}")


if __name__ == "__main__":
    main()
