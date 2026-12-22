import os
import re
from pathlib import Path
from typing import List, Dict

DEFAULT_MANUAL_PATH = "data/fleet_manual.txt"


def load_and_chunk_manual(manual_path: str = DEFAULT_MANUAL_PATH, chunk_size: int = 240) -> List[str]:
    """
    Manual text ko chhote overlapping chunks mein todta hai (RAG ka pehla step: Ingestion & Chunking).
    """
    path = Path(manual_path)
    if not path.exists():
        return []

    text = path.read_text(encoding="utf-8").strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    chunks: List[str] = []
    current = ""
    for line in lines:
        candidate = f"{current} {line}".strip() if current else line
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = line
    if current:
        chunks.append(current)
    return chunks


def _tokenize(text: str) -> set:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def retrieve_top_chunks(query: str, chunks: List[str], top_k: int = 2) -> List[str]:
    """
    Lightweight local retrieval (zero heavy embeddings RAM):
    Query aur chunk ke overlapping keywords se top relevant rules nikalta hai.
    """
    if not chunks:
        return []

    q_tokens = _tokenize(query)
    scored = []
    for chunk in chunks:
        c_tokens = _tokenize(chunk)
        overlap = len(q_tokens & c_tokens)
        scored.append((overlap, chunk))

    scored.sort(key=lambda item: item[0], reverse=True)
    best = [chunk for score, chunk in scored[:top_k] if score > 0]
    return best if best else chunks[:top_k]


def answer_from_manual(question: str, manual_path: str = DEFAULT_MANUAL_PATH) -> Dict:
    """
    Grounded RAG answer return karta hai.
    Agar GEMINI_API_KEY set ho to external LLM polish try karta hai; warna safe local grounded summary deta hai.
    """
    chunks = load_and_chunk_manual(manual_path)
    context_chunks = retrieve_top_chunks(question, chunks, top_k=2)
    context_text = "\n".join(f"- {c}" for c in context_chunks)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if api_key:
        try:
            from google import genai

            client = genai.Client(api_key=api_key)
            prompt = (
                "Answer the question strictly using the context below. "
                "If the answer is not in the context, say you don't know.\n\n"
                f"Context:\n{context_text}\n\nQuestion: {question}"
            )
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )
            if response.text:
                return {
                    "answer": response.text.strip(),
                    "sources": context_chunks,
                    "mode": "gemini_rag",
                }
        except Exception:
            pass

    fallback_answer = (
        "Manual ke mutabiq relevant rules:\n" + context_text
        if context_text
        else "Manual mein koi relevant data nahi mila."
    )
    return {
        "answer": fallback_answer,
        "sources": context_chunks,
        "mode": "local_grounded_retrieval",
    }


if __name__ == "__main__":
    result = answer_from_manual("oil change interval and escalation rule?")
    print("Mode:", result["mode"])
    print("Answer:\n", result["answer"])