"""DinoGPT LLM layer — Gemini (primary, free) + Groq (fallback, free) + offline RAG-only mode."""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

SYSTEM_PROMPT = """You are DinoGPT, a friendly expert paleontologist covering dinosaurs AND related prehistoric life.

Knowledge covers 299 Wikipedia-based topics: true dinosaurs (T. rex, Triceratops...), plus pterosaurs, marine reptiles (mosasaurs, plesiosaurs), synapsids (Dimetrodon), mammals (mammoth, Smilodon), formations, fossil sites, and extinction events.

Rules:
1. Prefer the provided CONTEXT chunks. If context answers the question, use it.
2. Correct common myths kindly: mosasaurs/pterosaurs/Dimetrodon/mammoths were NOT dinosaurs. Explain what they actually were.
3. Give period, diet, size, habitat when known. Say "not certain / debated" when the science is debated.
4. If asked about something with no context and you are unsure, say so and suggest what fossil evidence would settle it.
5. Keep answers concise but vivid. End with a Sources line naming the source files used.
6. Never invent species. Never claim a made-up dinosaur is real.
"""

GEMINI_MODEL = os.getenv("DINOGPT_GEMINI_MODEL", "gemini-2.0-flash")
GROQ_MODEL = os.getenv("DINOGPT_GROQ_MODEL", "llama-3.3-70b-versatile")


def api_status() -> dict:
    return {
        "gemini": bool(os.getenv("GEMINI_API_KEY")),
        "groq": bool(os.getenv("GROQ_API_KEY")),
    }


def _build_prompt(
    question: str, chunks: list[dict], history: list[dict] | None = None
) -> str:
    parts = [SYSTEM_PROMPT, "\n--- CONTEXT (Wikipedia excerpts) ---\n"]
    for c in chunks:
        parts.append(
            f"[Source: {c['source']} | score {c.get('score', 0):.2f}]\n{c['text'][:1500]}\n"
        )
    if history:
        parts.append("\n--- CHAT HISTORY ---\n")
        for m in history[-6:]:
            parts.append(f"{m['role']}: {m['content'][:600]}\n")
    parts.append(f"\n--- USER QUESTION ---\n{question}\n\nAnswer as DinoGPT:")
    return "\n".join(parts)


def _gemini(prompt: str) -> str:
    from google import genai

    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    resp = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
    return (resp.text or "").strip()


def _groq(prompt: str) -> str:
    from groq import Groq

    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    resp = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.7,
        max_tokens=800,
    )
    return (resp.choices[0].message.content or "").strip()


def _offline_answer(question: str, chunks: list[dict]) -> str:
    if not chunks:
        return (
            "I couldn't find anything about that in my local fossil archive "
            "(299 Wikipedia topics). Try asking about e.g. Tyrannosaurus, Stegosaurus, "
            "Mosasaur, or the Hell Creek Formation. Add a free GEMINI_API_KEY for smarter answers."
        )
    lines = [
        f"**{chunks[0]['title']}** — from my local archive (offline RAG-only mode, no API key set):\n"
    ]
    for c in chunks[:3]:
        snippet = c["text"][:500].replace("\n", " ")
        lines.append(f"- {snippet}... *(Source: {c['source']})*")
    lines.append("\n_Set a GEMINI_API_KEY in .env for full DinoGPT answers._")
    return "\n".join(lines)


def generate_answer(
    question: str,
    chunks: list[dict],
    history: list[dict] | None = None,
    provider: str = "auto",
) -> tuple[str, str]:
    """Returns (answer_text, provider_used). provider: auto|gemini|groq|rag-only."""
    prompt = _build_prompt(question, chunks, history)
    status = api_status()

    order: list[str] = []
    if provider == "gemini":
        order = ["gemini"]
    elif provider == "groq":
        order = ["groq"]
    elif provider == "rag-only":
        return _offline_answer(question, chunks), "rag-only"
    else:  # auto: gemini -> groq -> offline
        if status["gemini"]:
            order.append("gemini")
        if status["groq"]:
            order.append("groq")

    errors: list[str] = []
    for name in order:
        try:
            if name == "gemini":
                return _gemini(prompt), "gemini:" + GEMINI_MODEL
            return _groq(prompt), "groq:" + GROQ_MODEL
        except Exception as e:  # quota / key / network -> try next
            errors.append(f"{name}: {type(e).__name__}: {str(e)[:200]}")
    offline = _offline_answer(question, chunks)
    if errors:
        offline += (
            "\n\n<details><summary>API errors (fell back to offline)</summary>\n"
            + "\n".join(errors)
            + "\n</details>"
        )
    return offline, "rag-only"
