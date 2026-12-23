# rag — RAG Service

Retrieval-Augmented Generation service backed by ChromaDB and
`all-MiniLM-L6-v2` sentence embeddings.

**Port:** `8004`

## Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/rag-svc/ping` | Health check |
| `POST` | `/api/rag-svc/ingest` | Ingest plain text |
| `POST` | `/api/rag-svc/ingest/file` | Ingest PDF or .txt file |
| `POST` | `/api/rag-svc/search` | Semantic search |
| `GET` | `/api/rag-svc/documents` | List all documents |
| `DELETE` | `/api/rag-svc/document/{doc_id}` | Delete document |

## Development

```bash
make env
make run    # hot reload on :8004
make test
make lint
```

## Key files

```
package/app/
├── handlers/
│   ├── rag_handlers.py          # Router (all endpoints wired)
│   ├── rag_ingest.py            # POST /ingest
│   ├── rag_ingest_file.py       # POST /ingest/file
│   ├── rag_search.py            # POST /search
│   ├── rag_document_get_all.py  # GET /documents
│   └── rag_document_delete.py   # DELETE /document/{id}
├── managers/
│   ├── vector_store.py  # ChromaDB client + embed()
│   ├── ingest.py        # chunk + embed + store
│   └── retriever.py     # semantic search
└── settings.py
```

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `CHROMA_PATH` | `/opt/app/chroma_data` | ChromaDB persistence path |
| `CHROMA_COLLECTION` | `nexesis_docs` | Collection name |
| `EMBED_MODEL` | `all-MiniLM-L6-v2` | Sentence transformer model |
| `RAG_TOP_K` | `3` | Results returned per search |
| `RAG_CHUNK_SIZE` | `500` | Words per chunk |
| `RAG_CHUNK_OVERLAP` | `50` | Overlap between chunks |

## RAG contamination prevention

The chat service only calls RAG when explicit knowledge signals are detected
(`policy`, `procedure`, `handbook`, `our company`, etc.).
General questions go directly to the LLM with no RAG context.
