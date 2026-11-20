# DinoGPT

A free, local-first dinosaur expert: a Streamlit chat app over a 299-topic
Wikipedia corpus with retrieval-augmented generation (RAG), powered by free
Gemini or Groq tiers and a fully offline RAG-only fallback.

## Features

- **299 topics** — true dinosaurs plus pterosaurs, marine reptiles, synapsids,
  prehistoric mammals, formations, fossil sites, and extinction events.
- **Grounded answers** — replies are built from retrieved passages and end with
  a `Sources:` line naming the source files used.
- **Local retrieval** — `sentence-transformers/all-MiniLM-L6-v2` embeddings by
  default, with a scikit-learn TF-IDF fallback when the model can't be fetched.
- **Free-first LLMs** — Gemini (`gemini-2.0-flash`) primary, Groq
  (`llama-3.3-70b-versatile`) fallback.
- **Offline mode** — with no API key the app still runs and answers from
  retrieved context only.
- **Myth correction** — the system prompt explicitly handles the
  mosasaur / pterosaur / Dimetrodon / mammoth "not a dinosaur" cases.
- **Chat history** — the last six turns are included in the prompt.

## Layout

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit UI: provider picker, context slider, chat |
| `llm.py` | System prompt, Gemini/Groq clients, RAG-only fallback |
| `rag.py` | Corpus loading, cleaning, chunking, embedding, retrieval |
| `build_index.py` | One-shot index builder (`python build_index.py [--force]`) |
| `dino_cache/` | Runtime corpus: 299 cleaned Wikipedia article files (required) |
| `dinosaurs.txt` | Raw combined corpus dump, kept for provenance |
| `.env.example` | Template for API keys and model overrides |

Generated locally and gitignored: `dino_index.npz`, `dino_index_meta.json`,
`__pycache__/`, `.ruff_cache/`, `.venv/`.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# edit .env and add at least one of GEMINI_API_KEY / GROQ_API_KEY
python build_index.py
streamlit run app.py
```

The first `build_index.py` run downloads the MiniLM embedding model (~90 MB).
If that fails, retrieval automatically falls back to TF-IDF and still works
offline. Re-run with `--force` after changing the corpus.

### Environment

| Variable | Required | Default |
| --- | --- | --- |
| `GEMINI_API_KEY` | one of these | — |
| `GROQ_API_KEY` | one of these | — |
| `DINOGPT_GEMINI_MODEL` | no | `gemini-2.0-flash` |
| `DINOGPT_GROQ_MODEL` | no | `llama-3.3-70b-versatile` |

## License

MIT. Corpus text is derived from Wikipedia and remains subject to
[CC BY-SA](https://creativecommons.org/licenses/by-sa/4.0/).
