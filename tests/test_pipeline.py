import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from rag_pipeline import RAGPipeline, load_chunks_from_file  # noqa: E402


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chunks_path = ROOT / "data" / "manual_samples.txt"

    def setUp(self):
        chunks = load_chunks_from_file(str(self.chunks_path))
        self.pipeline = RAGPipeline(chunks)

    def test_query_rewrite_second_one(self):
        first = ["Tell me about sensors"]
        _ = self.pipeline.answer_from_audio_partials(first)
        rewritten = self.pipeline.state.rewrite_query("What about the second one?")
        self.assertIn("refers to", rewritten)

    def test_ttfb_under_budget(self):
        partials = ["I saw fault F12", "And what about the second one?"]
        res = self.pipeline.answer_from_audio_partials(partials)
        self.assertIsNotNone(res["ttfb_ms"])
        self.assertLessEqual(res["ttfb_ms"], 800.0)
        self.assertTrue(res["ttfb_ok"])


if __name__ == "__main__":
    unittest.main()
