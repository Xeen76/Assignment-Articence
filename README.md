# Zero-Latency Voice RAG (Speculative)

Goal: demonstrate a voice-first RAG pipeline with <800ms time-to-first-byte (TTFB) for audio by racing models and streaming filler audio while heavy reranking runs.

## What’s here
- `data/manual_samples.txt` — sample 1k-page-style manual excerpts (shortened for the demo).
- `src/rag_pipeline.py` — hybrid retrieval, speculative reranking, filler TTS, voice-friendly post-processing, and a smoke test.
- No external dependencies beyond Python 3.10+.

## Quickstart
1) Baseline smoke test (from project root):
  ```bash
  python src/rag_pipeline.py
  ```
  Shows TTFB, spoken answer, and streamed audio chunks.

2) Zero-latency conversation sim + latency stress (+ optional local audio):
  ```bash
  python src/zero_latency_app.py
  ```
  Streams ASR-like partials, reports TTFB min/avg/max, and will play audio via pyttsx3 if installed (set `enable_audio` in the script).

3) Try your own phrases: edit the `utterances` list inside `src/zero_latency_app.py` or the `partials` list in `src/rag_pipeline.py`.

4) Tests (TTFB budget + query rewrite):
  ```bash
  python -m unittest tests/test_pipeline.py
  ```

## Architecture
- **Speculative flow**: as soon as ASR yields a partial transcript, the retriever prefetches. When the final transcript lands, the reranker starts in a background thread while TTS streams a short filler line to keep TTFB low.
- **Query rewriting**: `ConversationState.rewrite_query` resolves referents like “second one” using conversation history.
- **Hybrid retrieval**: BM25 + cosine over normalized token vectors; combines scores and keeps top-K.
- **Cross-encoder reranker (simulated)**: adds latency (~320ms) and rescoring; runs in parallel to TTS filler.
- **Voice post-processing**: short sentences, capped word count, and phonetic spellings for terms (e.g., SFP → S-F-P).
- **TTFB target**: the first audio chunk is emitted during filler, typically <800ms after query end on modest hardware.

## How to extend
- Swap the simulated components with real ones:
  - ASR: streaming Whisper/Deepgram → feed partials into `answer_from_audio_partials`.
  - Retriever: plug a vector DB and BM25 (e.g., FAISS + Elasticsearch); keep the same interface.
  - Reranker: replace with a cross-encoder (e.g., bge-reranker) and keep the background thread.
  - TTS: stream from a low-latency TTS (e.g., CosyVoice, Piper) via the `TTSSynthesizer.stream` interface.
- Enrich `PHONETIC_MAP` and tune `max_words` in `postprocess_for_voice` for your voices.
 - Swap in real ASR/LLM/TTS components by preserving the same interfaces used in `RAGPipeline.answer_from_audio_partials`.

## Latency notes
- Filler audio starts immediately while reranking completes; even if reranking is slow, users hear progress.
- Chunked TTS yields partial audio; if using a real engine, ensure it streams the first chunk <800ms.
- Keep `CrossEncoderReranker.latency_ms` high in tests to stress the speculative path.

## Testing ideas
- Add unit tests for query rewriting edge cases (“second one”, “that port”).
- Stress with long partial lists and verify `ttfb_ms` stays <800ms.
- Validate post-processing keeps sentences short enough for pleasant speech.
