import hashlib
import os
import time
from urllib.parse import quote

from pinecone import Pinecone
from pinecone.errors.exceptions import RateLimitError

INDEX = "travel-guides"
NAMESPACE = "guides"
BATCH = 96
FIELDS = (
    "chunk_text",
    "parent_id",
    "name",
    "destination",
    "region",
    "country",
    "entity_type",
    "source",
    "section",
    "topic",
    "price_band",
    "source_url",
)


def upsert_chunks(chunks):
    index = connect()
    records = {}
    for record in (record_for(chunk) for chunk in chunks):
        records[record["_id"]] = record
    existing = existing_hashes(index) if namespace_present(index) else {}
    stale = [record_id for record_id in existing if record_id not in records]
    changed = [
        record
        for record_id, record in records.items()
        if existing.get(record_id) != content_hash(record)
    ]
    print(
        f"[store] {len(records) - len(changed)} current, {len(changed)} to upsert, {len(stale)} to delete",
        flush=True,
    )
    for start in range(0, len(stale), BATCH):
        index.delete(ids=stale[start : start + BATCH], namespace=NAMESPACE)
        print(f"[store] deleted {min(start + BATCH, len(stale))}/{len(stale)}", flush=True)
    for start in range(0, len(changed), BATCH):
        batch = changed[start : start + BATCH]
        upsert_batch(index, batch)
        print(f"[store] upserted {min(start + BATCH, len(changed))}/{len(changed)}", flush=True)


def search(query, destination=None, entity_type=None, topic=None, price_band=None, source=None, top_k=5):
    index = connect()
    filt = {}
    if destination:
        filt["destination"] = {"$eq": destination}
    if entity_type:
        filt["entity_type"] = {"$eq": entity_type}
    else:
        filt["entity_type"] = {"$nin": ["destination_card"]}
    if topic:
        filt["topic"] = {"$eq": topic}
    if price_band:
        filt["price_band"] = {"$eq": price_band}
    if source:
        filt["source"] = {"$eq": source}
    print(
        f"[store] destination={destination or 'any'} type={entity_type or 'guides'} topic={topic or 'any'} "
        f"price_band={price_band or 'any'} source={source or 'any'}",
        flush=True,
    )
    kwargs = {
        "namespace": NAMESPACE,
        "top_k": top_k,
        "inputs": {"text": query},
    }
    if filt:
        kwargs["filter"] = filt
    return index.search(**kwargs)


def connect():
    print(f"[store] connecting to {INDEX}", flush=True)
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    if not pc.has_index(INDEX):
        print(f"[store] creating index {INDEX}", flush=True)
        pc.create_index_for_model(
            name=INDEX,
            cloud="aws",
            region="us-east-1",
            embed={
                "model": "llama-text-embed-v2",
                "field_map": {"text": "chunk_text"},
            },
        )
        print(f"[store] index {INDEX} ready", flush=True)
    else:
        print(f"[store] using index {INDEX}", flush=True)
    return pc.index(INDEX)


def namespace_present(index):
    for page in index.list_namespaces():
        for ns in page.namespaces:
            if ns.name == NAMESPACE:
                return True
    return False


def record_for(chunk):
    data = chunk.model_dump(exclude_none=True)
    text = data.pop("text")
    data.pop("id")
    data["_id"] = chunk.id
    data["chunk_text"] = text
    return data


def content_hash(fields):
    payload = "\n".join(str(fields.get(key) or "") for key in FIELDS)
    return hashlib.sha256(payload.encode()).hexdigest()


def existing_hashes(index):
    ids = []
    for page in index.list(namespace=NAMESPACE, limit=100):
        ids.extend(item.id for item in page.vectors)
    print(f"[store] found {len(ids)} chunks already in {NAMESPACE}", flush=True)
    hashes = {}
    for start in range(0, len(ids), BATCH):
        for record_id, metadata in fetch_metadata(index, ids[start : start + BATCH]).items():
            hashes[record_id] = content_hash(metadata)
    return hashes


def fetch_metadata(index, ids):
    # The client encodes spaces as '+', and Pinecone then misses those ids.
    query = "&".join(f"ids={quote(record_id, safe='')}" for record_id in ids)
    query += f"&namespace={quote(NAMESPACE, safe='')}"
    response = index._http.get(f"/vectors/fetch?{query}")
    vectors = response.json().get("vectors") or {}
    return {record_id: vector.get("metadata") or {} for record_id, vector in vectors.items()}


def upsert_batch(index, records):
    delay = 60
    for attempt in range(8):
        try:
            index.upsert_records(records=records, namespace=NAMESPACE)
            return
        except RateLimitError as error:
            if attempt == 7:
                raise
            wait = max(int(error.retry_after or 0), delay)
            print(f"[store] embedding limit reached, waiting {wait}s", flush=True)
            time.sleep(wait)
            delay = min(delay * 2, 180)
