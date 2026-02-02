"""
Zero-Latency voice RAG runner.
Simulates ASR partials, runs the speculative pipeline, and reports TTFB and chunked audio.
"""
from __future__ import annotations

import statistics
from pathlib import Path
from typing import Iterable, List
import sys

try:
    import pyttsx3  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    pyttsx3 = None

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
if str(PARENT) not in sys.path:
    sys.path.append(str(PARENT))

from rag_pipeline import RAGPipeline, load_chunks_from_file


def text_to_partials(text: str, words_per_partial: int = 4) -> List[str]:
    words = text.split()
    partials = []
    for i in range(1, len(words) + 1, words_per_partial):
        partials.append(" ".join(words[:i]))
    return partials or [text]


def speak_audio(chunks, enable_audio: bool = True) -> None:
    if not enable_audio:
        return
    if pyttsx3 is None:
        print("[audio] pyttsx3 not installed; skipping audible playback.")
        return
    engine = pyttsx3.init()
    for kind, text in chunks:
        engine.say(text)
    engine.runAndWait()


def run_call(pipeline: RAGPipeline, user_utterance: str, enable_audio: bool = False) -> None:
    partials = text_to_partials(user_utterance)
    result = pipeline.answer_from_audio_partials(partials)
    print(f"\nUser: {user_utterance}")
    print(f"Rewritten: {result['rewritten_query']}")
    print(f"TTFB ms: {result['ttfb_ms']} (ok={result['ttfb_ok']})")
    print("Audio stream (filler then content):")
    for kind, chunk in result["audio_chunks"]:
        print(f"  [{kind}] {chunk}")
    print("Answer (spoken-friendly):", result["answer"])
    speak_audio(result["audio_chunks"], enable_audio=enable_audio)


def stress_latency(chunks_path: Path, utterance: str, runs: int = 5) -> None:
    ttfb: List[float] = []
    for _ in range(runs):
        pipeline = RAGPipeline(load_chunks_from_file(str(chunks_path)))
        partials = text_to_partials(utterance)
        res = pipeline.answer_from_audio_partials(partials)
        if res["ttfb_ms"] is not None:
            ttfb.append(res["ttfb_ms"])
    if not ttfb:
        print("No TTFB measurements captured.")
        return
    print("\nLatency summary (ms):")
    print(f"  min={min(ttfb):.1f} avg={statistics.mean(ttfb):.1f} max={max(ttfb):.1f}")


def main():
    project_root = Path(__file__).resolve().parent.parent
    chunks_path = project_root / "data" / "manual_samples.txt"
    chunks = load_chunks_from_file(str(chunks_path))
    pipeline = RAGPipeline(chunks)

    enable_audio = True  # set False to disable local speaker output

    # Conversation simulation
    utterances = [
        "I saw fault F12 on the power module",
        "And what about the second one?",
        "How do I fix link flap on the second port?",
    ]
    for utt in utterances:
        run_call(pipeline, utt, enable_audio=enable_audio)

    # Quick latency stress
    stress_latency(chunks_path, "And what about the second one?", runs=6)


if __name__ == "__main__":
    main()
