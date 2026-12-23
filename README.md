# RAG Travel Agent

A chat in the terminal that plans a trip to one city or several. It reads travel guides stored in Pinecone, asks
Groq to write the plan from them, checks the plan against Google and the weather, and changes it when something
goes wrong (a storm, a closed museum, new dates). The chat is a LangGraph graph, and LangChain makes the Groq calls.

Built by Ella Schneyer, Lance Entrekin, and OleksBel209 as the final project for Cornell's CS 4701.

## Setup

1. `pip install -r requirements.txt`
2. Put the keys in a `.env` file in the project folder. `.env` is in `.gitignore`. Never commit it.

| Key | Used for |
|---|---|
| `PINECONE_API_KEY` | the travel guides and city records |
| `GROQ_API_KEY` | reading messages and writing plans (model `openai/gpt-oss-120b`, or set `GROQ_MODEL`) |
| `TAVILY_API_KEY` | one of the guide sources, during ingest, and flights, trains, and buses between cities |
| `GOOGLE_PLACES_API_KEY` | finding each stop on Google Maps, and opening hours. Needs the Places API (New) |
| `GOOGLE_ROUTES_API_KEY` | travel times between stops and between cities. Needs the Routes API |
| `LITEAPI_KEY` | hotel prices for the trip's dates |

## Build the database

`python ingest.py` downloads and stores the guides for the 20 cities in `core/places.py`. The sources are Wikivoyage,
UNESCO, city tourism boards, Travel Stack Exchange, and trusted travel sites found with Tavily. Its last step
writes one record per city with cost, transit, and monthly temperature and rain averages (2015–2024, from
Open-Meteo), which the city filter uses. The first run takes about half an hour. Later runs reuse the caches in
`data/`. A GitHub Action (`.github/workflows/refresh.yml`) runs it every Monday until 2026-12-18.

- `python -m core.destinations` only rewrites the city records, without downloading guides.
- `python main.py` runs the ingest and then opens a search page that shows which passages come back for a query.

## Plan a trip

Run `python -m planner.orchestrate` and type normally.

- **A new trip**, such as "3 days in Chicago from Dec 20 to Dec 22, art museums and good food". Each preference is
  searched on its own, and they share the passages equally. After the plan is written, each stop is
  matched to a preference and counted. If one has far fewer stops than another, the plan is written again with more
  passages for it, up to 2 times.
- **Several cities**, such as "Chicago and New York from Dec 27 to Jan 1". Each city gets its own itinerary with
  matching dates, and the ways to get from one to the next: flight, train, bus, and car, fastest first, with typical
  fares.
- **Several people**, such as "Alex wants art in Chicago, Jordan wants live music there". Their requests are merged
  into one plan that ends with what each person got. If they cannot be merged, the chat says why.
- **A change**, such as "it's going to snow on Dec 21" or "stay in Chicago a day longer". You get a revised plan as a
  proposal. Nothing is saved until you say yes. One message can change several cities, such as "one more day in Chicago
  and one less in New York". If one city gets longer, the cities after it move along. You can also go back to an
  earlier version.
- **A question** about the weather, opening hours, or how long it takes to get somewhere, for one city or several. Groq
  picks which live lookups to run and answers from what they return.
- **An earlier plan**, such as "open my Madrid trip". Groq looks through your past chats, at the latest plan of each
  one first, and carries on in the chat it finds.

Under each plan come the travel times between a day's stops, for every way there is, fastest first. Transit is timed
for around midday on the trip day. A short paragraph then covers the weather, hotel prices for the trip's own dates,
and anything that could not be checked. For days past the 16-day forecast, it uses the weather on the same days in the
last 5 years, and says so.

Every start is a new chat, saved as its own file in `chats/`. The folder is in `.gitignore`, so chats stay on your
computer.

`python ask.py "cheap, warm in March, historic"` prints one plan without the chat.

## How the code fits together

Every message goes through this graph once. While a changed plan waits for a yes, the graph is paused at `wait`, and
the next message picks it up from there.

```mermaid
graph LR
    message([message]) --> read
    read --> new_trip & revise --> check --> close --> record
    read --> question & recall & approve & reject --> record
    read -- anything else --> record
    record --> done([reply])
    record -- a change needs a yes --> wait -- next message --> read
```

| File | What it does |
|---|---|
| `planner/orchestrate.py` | the chat as a LangGraph graph, one function per step. Run it with `python -m planner.orchestrate` |
| `planner/chats.py` | saves each chat to its own file, and finds an earlier plan |
| `planner/parse.py` | Groq reads a request into its cities, dates, budget, and preferences, and reads chat messages |
| `core/contract.py` | the shared types, including `Trip`, one city's plan |
| `planner/consensus.py` | merges people who travel together, and checks that the cities' dates line up |
| `planner/retrieve.py`, `core/destinations.py` | pick the city and search its guides, with an equal share per preference |
| `planner/answer.py` | writes the plan, and checks that it covers every preference |
| `planner/agents.py` | `verify` (map and weather), `budget` (hotels), `disrupt` (changes), and the paragraph under the plan |
| `planner/tools.py` | answers questions: weather, opening hours, and travel time as LangChain tools that Groq can call |
| `planner/travel.py` | travel times between stops and between cities |
| `planner/live.py` | the live lookups: Open-Meteo, Google Places, Google Routes, Tavily, LiteAPI |
| `planner/groq.py` | the one place that connects to Groq, through LangChain |
| `ingest.py` and `sources/` | build the database. `core/` also holds the city list and the Pinecone index |

`python tests.py` runs offline checks with fake APIs and should print `all checks passed`.

## Limits

- Groq's free tier allows 8,000 tokens a minute and 200,000 a day. One city uses about 6 calls, so a trip to several
  cities can take a minute or two while the chat waits for the limit. When the daily limit is hit, the chat says so.
- Fares between cities are typical prices from travel websites, not live quotes. No free service has live fares.
- Google has transit timetables for up to 100 days ahead. For later trips, the same weekday in the coming week stands in.
- Hotel prices need exact dates.
- Only the 20 cities in `core/places.py` can be planned.
