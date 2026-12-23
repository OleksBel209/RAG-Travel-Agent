from pydantic import BaseModel


print("[schema] loaded Chunk", flush=True)


ENTITY_TYPES = ("city", "borough", "district", "heritage_site", "destination_card")
SOURCES = ("wikivoyage", "unesco", "tourism", "stackexchange", "tavily")


class Chunk(BaseModel):
    id: str
    parent_id: str
    name: str
    destination: str
    region: str
    country: str
    entity_type: str
    source: str
    section: str
    topic: str
    price_band: str | None = None
    source_url: str | None = None
    text: str
