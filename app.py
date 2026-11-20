"""DinoGPT — free Streamlit chat UI over dino_cache/ + Gemini/Groq free tiers."""

from __future__ import annotations

import streamlit as st

from llm import api_status, generate_answer
from rag import index_stats, retrieve

st.set_page_config(page_title="DinoGPT", page_icon="🦕", layout="wide")
st.title("🦕 DinoGPT — your free prehistoric expert")
st.caption(
    "299 Wikipedia topics (dinosaurs + marine reptiles, pterosaurs, mammals, formations). Free Gemini/Groq APIs + local RAG."
)

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    status = api_status()
    st.write(f"Gemini key: {'✅' if status['gemini'] else '❌ missing'}")
    st.write(f"Groq key: {'✅' if status['groq'] else '❌ missing (optional)'}")
    if not (status["gemini"] or status["groq"]):
        st.info(
            "No API key in `.env` — running in offline RAG-only mode. Add GEMINI_API_KEY for full answers (free at aistudio.google.com)."
        )
    provider = st.selectbox("Provider", ["auto", "gemini", "groq", "rag-only"], index=0)
    top_k = st.slider("Context chunks", 1, 8, 4)
    stats = index_stats()
    if stats.get("indexed"):
        st.success(f"Index ready: {stats['files']} files, {stats['chunks']} chunks")
    else:
        st.warning(
            f"Index not built yet ({stats.get('files', 0)} files found). First question will build it (~2-5 min)."
        )
    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    st.markdown(
        "**Try:**\n- How big was T. rex?\n- Was Mosasaurus a dinosaur?\n- Tell me about Zuul\n- What lived in the Hell Creek Formation?"
    )

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Rawr! 🦖 I'm DinoGPT. Ask me about any dinosaur — or test me with *'was the woolly mammoth a dinosaur?'*",
        }
    ]

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

q = st.chat_input("Ask about dinosaurs, fossils, formations...")
if q:
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        with st.spinner("Digging up fossils..."):
            chunks = retrieve(q, k=top_k)
            history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages[:-1]
            ]
            answer, used = generate_answer(q, chunks, history, provider=provider)
            st.markdown(answer)
            st.caption(f"_Provider: {used}_")
            if chunks:
                with st.expander(f"📚 Sources ({len(chunks)})"):
                    for c in chunks:
                        st.markdown(
                            f"**{c['title']}** — `{c['source']}` (score {c['score']:.2f})"
                        )
                        st.text(
                            c["text"][:600] + ("..." if len(c["text"]) > 600 else "")
                        )
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.rerun()

st.divider()
st.caption(
    "Text excerpts from Wikipedia (CC BY-SA) in dino_cache/ + Paleobiology Database (CC BY 4.0) for enrichment. Not a substitute for peer-reviewed literature."
)
