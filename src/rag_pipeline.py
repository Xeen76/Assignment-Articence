"""
Zero-Latency Voice RAG prototype.
Implements speculative retrieval, hybrid search, reranking, filler TTS, and voice-friendly post-processing.
Uses only standard library to keep setup simple.
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple


# ------------------------------ Utilities ------------------------------

def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def cosine_similarity(a: Dict[str, float], b: Dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    common = set(a) & set(b)
    num = sum(a[t] * b[t] for t in common)
    denom = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    if denom == 0:
        return 0.0
    return num / denom


# ------------------------------ Data classes ------------------------------

@dataclass
class Chunk:
    id: int
    text: str
    section: str
    tokens: List[str]


# ------------------------------ Indexing ------------------------------

class ManualIndex:
    def __init__(self, chunks: List[Chunk]):
        self.chunks = chunks
        self.avg_len = sum(len(c.tokens) for c in chunks) / max(len(chunks), 1)
        self.doc_freq = self._build_doc_freq(chunks)
        self.idf = self._build_idf(self.doc_freq, len(chunks))
        self.embeddings = {c.id: self._build_vector(c.tokens) for c in chunks}

    @staticmethod
    def _build_doc_freq(chunks: List[Chunk]) -> Dict[str, int]:
        df: Dict[str, int] = defaultdict(int)
        for c in chunks:
            for tok in set(c.tokens):
                df[tok] += 1
        return df

    @staticmethod
    def _build_idf(df: Dict[str, int], n_docs: int) -> Dict[str, float]:
        return {t: math.log((n_docs + 1) / (freq + 0.5)) + 1 for t, freq in df.items()}

    @staticmethod
    def _build_vector(tokens: List[str]) -> Dict[str, float]:
        counts = Counter(tokens)
        total = sum(counts.values()) or 1
        return {t: c / total for t, c in counts.items()}

    def bm25(self, query_tokens: List[str], chunk: Chunk, k1: float = 1.6, b: float = 0.75) -> float:
        score = 0.0
        doc_len = len(chunk.tokens)
        counts = Counter(chunk.tokens)
        for tok in query_tokens:
            if tok not in counts:
                continue
            idf = self.idf.get(tok, 0.0)
            tf = counts[tok]
            denom = tf + k1 * (1 - b + b * doc_len / self.avg_len)
            score += idf * (tf * (k1 + 1)) / denom
        return score

    def embed(self, tokens: List[str]) -> Dict[str, float]:
        return self._build_vector(tokens)


# ------------------------------ Retrieval ------------------------------

class HybridRetriever:
    def __init__(self, index: ManualIndex):
        self.index = index

    def search(self, query: str, k: int = 6) -> List[Tuple[Chunk, float]]:
        tokens = tokenize(query)
        query_vec = self.index.embed(tokens)
        scores: List[Tuple[Chunk, float]] = []
        for c in self.index.chunks:
            bm25_score = self.index.bm25(tokens, c)
            vec_score = cosine_similarity(query_vec, self.index.embeddings[c.id])
            combined = 0.6 * bm25_score + 0.4 * vec_score
            scores.append((c, combined))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]


# ------------------------------ Reranking ------------------------------

class CrossEncoderReranker:
    def __init__(self, latency_ms: int = 300):
        self.latency_ms = latency_ms

    def rerank(self, query: str, candidates: List[Tuple[Chunk, float]], k: int = 4) -> List[Tuple[Chunk, float]]:
        # Simulate heavier model
        time.sleep(self.latency_ms / 1000.0)
        tokens = set(tokenize(query))
        rescored: List[Tuple[Chunk, float]] = []
        for chunk, base in candidates:
            overlap = len(tokens & set(chunk.tokens))
            rescored.append((chunk, base + 0.1 * overlap))
        rescored.sort(key=lambda x: x[1], reverse=True)
        return rescored[:k]


# ------------------------------ Conversation ------------------------------

class ConversationState:
    def __init__(self):
        self.history: List[str] = []
        self.last_entities: List[str] = []

    def add_turn(self, user_text: str, answer_text: str, referenced_chunks: List[Chunk]):
        self.history.append(user_text)
        # Capture simple referents from chunk sections
        self.last_entities = [c.section for c in referenced_chunks[:3]]

    def rewrite_query(self, user_text: str) -> str:
        text = user_text.strip()
        lowered = text.lower()
        if "second" in lowered or "one" in lowered:
            if self.last_entities:
                ref = self.last_entities[1] if len(self.last_entities) > 1 else self.last_entities[0]
                return f"{text} (refers to {ref} from prior answer)"
        return text


# ------------------------------ TTS simulation ------------------------------

class TTSSynthesizer:
    def __init__(self, chunk_latency_ms: int = 120):
        self.chunk_latency_ms = chunk_latency_ms

    def stream(self, text: str) -> Iterable[str]:
        sentences = [s.strip() for s in re.split(r"[.!?]", text) if s.strip()]
        for s in sentences:
            time.sleep(self.chunk_latency_ms / 1000.0)
            yield s


# ------------------------------ Post-processing ------------------------------

PHONETIC_MAP = {
    "sfp": "S-F-P",
    "dc": "D-C",
    "cpu": "C-P-U",
}


def postprocess_for_voice(text: str, max_words: int = 22) -> str:
    sentences = [s.strip() for s in re.split(r"[.!?]", text) if s.strip()]
    spoken: List[str] = []
    for s in sentences:
        words = s.split()
        short = " ".join(words[:max_words])
        short = simplify_terms(short)
        spoken.append(short)
    return ". ".join(spoken)


def simplify_terms(text: str) -> str:
    tokens = text.split()
    out: List[str] = []
    for t in tokens:
        key = t.lower().strip(",;:")
        out.append(PHONETIC_MAP.get(key, t))
    return " ".join(out)


# ------------------------------ RAG Pipeline ------------------------------

class RAGPipeline:
    def __init__(self, chunks: List[Chunk]):
        self.index = ManualIndex(chunks)
        self.retriever = HybridRetriever(self.index)
        self.reranker = CrossEncoderReranker(latency_ms=320)
        self.tts = TTSSynthesizer(chunk_latency_ms=90)
        self.state = ConversationState()
        self.executor = ThreadPoolExecutor(max_workers=2)

    def answer_from_audio_partials(
        self,
        partials: List[str],
        filler_text: str = "Let me check that for you. Pulling the right steps now.",
        ttfb_target_ms: float | None = 800.0,
    ) -> Dict[str, object]:
        start_time = time.perf_counter()
        prefetch_candidates: List[Tuple[Chunk, float]] = []
        for partial in partials:
            prefetch_candidates = self.retriever.search(partial)
        final_query = partials[-1]
        rewritten_query = self.state.rewrite_query(final_query)

        # Start reranker in background
        rerank_future = self.executor.submit(self.reranker.rerank, rewritten_query, prefetch_candidates)

        audio_chunks: List[Tuple[str, str]] = []
        first_audio_at = None

        # Stream filler while reranker works
        filler_stream = self.tts.stream(filler_text)
        while not rerank_future.done():
            try:
                chunk = next(filler_stream)
                if first_audio_at is None:
                    first_audio_at = time.perf_counter()
                audio_chunks.append(("filler", chunk))
            except StopIteration:
                break

        reranked = rerank_future.result()
        answer_text = self._generate_answer(rewritten_query, reranked[:2])
        spoken = postprocess_for_voice(answer_text)

        for chunk in self.tts.stream(spoken):
            if first_audio_at is None:
                first_audio_at = time.perf_counter()
            audio_chunks.append(("content", chunk))

        ttfb_ms = (first_audio_at - start_time) * 1000 if first_audio_at else None
        self.state.add_turn(final_query, spoken, [c for c, _ in reranked[:2]])

        return {
            "query": final_query,
            "rewritten_query": rewritten_query,
            "ttfb_ms": round(ttfb_ms, 2) if ttfb_ms else None,
            "ttfb_ok": (ttfb_ms <= ttfb_target_ms) if (ttfb_ms is not None and ttfb_target_ms is not None) else None,
            "audio_chunks": audio_chunks,
            "answer": spoken,
            "prefetch_top": [(c.section, score) for c, score in prefetch_candidates[:3]],
            "reranked_top": [(c.section, score) for c, score in reranked[:3]],
        }

    @staticmethod
    def _generate_answer(query: str, top_chunks: List[Tuple[Chunk, float]]) -> str:
        if not top_chunks:
            return "I could not find that. Check the manual for details."
        parts = []
        for chunk, _ in top_chunks:
            parts.append(f"From {chunk.section}: {chunk.text}")
        return " ".join(parts)


# ------------------------------ Loader ------------------------------

def load_chunks_from_file(path: str, max_chars: int = 450) -> List[Chunk]:
    chunks: List[Chunk] = []
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    sections = re.split(r"\n\n", text)
    idx = 0
    for block in sections:
        block = block.strip()
        if not block or block.startswith("#"):
            continue
        lines = block.split("\n")
        section = lines[0].strip("[]") if lines[0].startswith("[") else "General"
        payload = " ".join(lines[1:]) if len(lines) > 1 else lines[0]
        # naive chunking
        for piece in chunk_text(payload, max_chars):
            tokens = tokenize(piece)
            chunks.append(Chunk(id=idx, text=piece, section=section, tokens=tokens))
            idx += 1
    return chunks


def chunk_text(text: str, max_chars: int) -> List[str]:
    words = text.split()
    pieces: List[str] = []
    current: List[str] = []
    for w in words:
        if sum(len(x) for x in current) + len(current) + len(w) > max_chars:
            pieces.append(" ".join(current))
            current = [w]
        else:
            current.append(w)
    if current:
        pieces.append(" ".join(current))
    return pieces


if __name__ == "__main__":
    # Simple smoke test
    chunks = load_chunks_from_file("../data/manual_samples.txt")
    pipeline = RAGPipeline(chunks)
    partials = [
        "And what about the",
        "And what about the second one?",
    ]
    result = pipeline.answer_from_audio_partials(partials)
    print("TTFB ms", result["ttfb_ms"])
    print("Answer", result["answer"])
    print("Audio chunks", result["audio_chunks"])
