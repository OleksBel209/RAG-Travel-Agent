import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from dotenv import load_dotenv

from core.places import CITIES
from core.schema import ENTITY_TYPES, SOURCES
from core.store import search
from sources.chunking import PRICE_BANDS, TOPIC_LABELS

HOST = "127.0.0.1"
PAGE = Path(__file__).with_name("web") / "index.html"
ENTITY_LABELS = {
    "city": "City page",
    "borough": "Borough",
    "district": "District",
    "heritage_site": "Heritage site",
    "destination_card": "Destination summary",
}
SOURCE_LABELS = {
    "wikivoyage": "Wikivoyage",
    "unesco": "UNESCO",
    "tourism": "Tourism board",
    "stackexchange": "Travel Stack Exchange",
    "tavily": "Trusted travel sites",
}


def main():
    load_dotenv()
    if not os.environ.get("PINECONE_API_KEY"):
        raise SystemExit("PINECONE_API_KEY is missing")
    if not PAGE.exists():
        raise SystemExit(f"missing {PAGE}")
    server = ThreadingHTTPServer((HOST, 0), Handler)
    host, port = server.server_address
    print(f"[serve] click to open the search page: http://{host}:{port}", flush=True)
    server.serve_forever()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.split("?", 1)[0] == "/":
            body = PAGE.read_bytes()
            self.respond(200, "text/html; charset=utf-8", body)
            return
        if self.path.split("?", 1)[0] == "/api/options":
            payload = {
                "cities": [city["name"] for city in CITIES],
                "entity_types": [
                    {"value": value, "label": ENTITY_LABELS[value]} for value in ENTITY_TYPES
                ],
                "topics": [{"value": value, "label": label} for value, label in TOPIC_LABELS],
                "price_bands": [{"value": value, "label": label} for value, label in PRICE_BANDS],
                "sources": [
                    {"value": value, "label": SOURCE_LABELS[value]} for value in SOURCES
                ],
            }
            self.respond(200, "application/json", json.dumps(payload).encode())
            return
        self.respond(404, "text/plain; charset=utf-8", b"not found")

    def do_POST(self):
        if self.path.split("?", 1)[0] != "/api/search":
            self.respond(404, "text/plain; charset=utf-8", b"not found")
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            incoming = json.loads(self.rfile.read(length) or b"{}")
            query = str(incoming.get("query") or "").strip()
            if not query:
                raise ValueError("Enter a question first.")
            city = str(incoming.get("city") or "").strip() or None
            entity_type = str(incoming.get("entity_type") or "").strip() or None
            topic = str(incoming.get("topic") or "").strip() or None
            price_band = str(incoming.get("price_band") or "").strip() or None
            source = str(incoming.get("source") or "").strip() or None
            if entity_type and entity_type not in ENTITY_LABELS:
                raise ValueError("That place type is not in the index.")
            topics = {value for value, _label in TOPIC_LABELS}
            if topic and topic not in topics:
                raise ValueError("That topic is not in the index.")
            bands = {value for value, _label in PRICE_BANDS}
            if price_band and price_band not in bands:
                raise ValueError("That price band is not in the index.")
            if source and source not in SOURCE_LABELS:
                raise ValueError("That source is not in the index.")
            cities = {item["name"] for item in CITIES}
            if city and city not in cities:
                raise ValueError("That city is not in the index.")
            print(
                f"[serve] search {query!r} city={city} type={entity_type} topic={topic} "
                f"price_band={price_band} source={source}",
                flush=True,
            )
            response = search(
                query,
                destination=city,
                entity_type=entity_type,
                topic=topic,
                price_band=price_band,
                source=source,
                top_k=8,
            )
            hits = [hit_payload(hit) for hit in response.result.hits]
            body = json.dumps(
                {"hits": hits, "mode": "cards" if entity_type == "destination_card" else "guides"}
            ).encode()
            self.respond(200, "application/json", body)
        except ValueError as error:
            self.respond(400, "application/json", json.dumps({"error": str(error)}).encode())
        except Exception as error:
            print(f"[serve] search failed: {error}", flush=True)
            self.respond(
                500,
                "application/json",
                json.dumps({"error": "The search did not finish. Check the server log."}).encode(),
            )

    def respond(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        return


def hit_payload(hit):
    fields = dict(hit.fields)
    return {
        "score": hit.score,
        "city": fields.get("destination") or "",
        "name": fields.get("name") or "",
        "section": fields.get("section") or "",
        "topic": fields.get("topic") or "",
        "price_band": fields.get("price_band") or "",
        "entity_type": fields.get("entity_type") or "",
        "source": fields.get("source") or "",
        "source_url": fields.get("source_url") or "",
        "text": passage(fields),
    }


def passage(fields):
    text = fields.get("chunk_text") or ""
    prefix = f"{fields.get('destination')} — {fields.get('name')} — {fields.get('section')}\n\n"
    if text.startswith(prefix):
        return text[len(prefix) :]
    return text


if __name__ == "__main__":
    main()
