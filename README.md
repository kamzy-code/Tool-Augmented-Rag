# Tool-Augmented RAG Agent

A LangChain agent that combines tool use with retrieval-augmented generation and
long-term memory. It reasons with an OpenRouter-hosted LLM, embeds text with a
HuggingFace sentence-transformer, and persists both indexed documents and
conversation history in ChromaDB.

## Features

- **Four tools available to the agent**:
  - `get_flight_schedule` — mock flight duration/price lookup between two cities
  - `get_hotel_schedule` — mock hotel options/pricing for a city
  - `convert_currency` — mock currency conversion
  - `search_knowledge_base` — retrieval over documents indexed from `data/`
- **RAG ingestion**: every file placed in `data/` is chunked and embedded into a
  Chroma collection on startup.
- **Long-term memory**: conversation turns (not raw tool-call traces) are
  persisted through a LangGraph `BaseStore` backed by Chroma, so history
  survives across separate CLI invocations and can be recalled later.
- No web server — output goes straight to stdout.

## Prerequisites

- Node.js 22+
- A running local ChromaDB server
- An [OpenRouter](https://openrouter.ai) API key
- A [HuggingFace](https://huggingface.co/settings/tokens) API key

## Setup

```bash
npm install
cp .env-example .env
```

Fill in `OPENROUTER_API_KEY` and `HF_API_KEY` in `.env`. Every other variable
has a sensible default (see `.env-example`) and only needs overriding if you
want to change models, ports, or chunk size.

Start a local Chroma server (defaults to `localhost:8000`):

```bash
npx chroma run
```

## Usage

```bash
node main.ts "What is the weather in Jos?"
```

Each run loads the prior conversation for the configured thread from Chroma,
invokes the agent with the new prompt appended, prints the full conversation
history plus the final response, and saves the new turn back to Chroma.

## Environment variables

| Variable             | Required | Default                                        |
| --------------------- | -------- | ----------------------------------------------- |
| `OPENROUTER_API_KEY`  | yes      | —                                                |
| `HF_API_KEY`          | yes      | —                                                |
| `MODEL_NAME`          | no       | `nvidia/nemotron-3-nano-30b-a3b:free`            |
| `EMBED_MODEL_NAME`    | no       | `sentence-transformers/all-MiniLM-L6-v2`         |
| `CHROMA_DB_HOST`      | no       | `localhost`                                      |
| `CHROMA_DB_PORT`      | no       | `8000`                                           |
| `CHUNK_LENGTH`        | no       | `500`                                            |
| `THREAD_ID`           | no       | `default`                                        |

## Project structure

```
main.ts                    Entry point — CLI arg parsing, agent invocation, I/O
services/chroma.ts          Chroma client/collections + HuggingFace embeddings
services/rag.ts              Document ingestion and knowledge-base search
services/tools.ts            Agent tool definitions
services/memory.ts           LangGraph BaseStore implementation (long-term memory)
services/conversation.ts     Conversation history load/save helpers
data/                        Source documents indexed into the RAG collection
```
