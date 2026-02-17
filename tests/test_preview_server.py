from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import app.preview_server as preview


class DummyResponse:
    def __init__(self, html: str, content_type: str = "text/html") -> None:
        self._html = html.encode("utf-8")
        self.headers = {"Content-Type": content_type}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self) -> bytes:
        return self._html


class PreviewServerTests(unittest.TestCase):
    def test_load_rows_falls_back_to_sample_when_processed_empty(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            processed = root / "data/processed/hotel_trust_scores.csv"
            sample = root / "data/examples/sample_hotel_trust_scores.csv"
            processed.parent.mkdir(parents=True, exist_ok=True)
            sample.parent.mkdir(parents=True, exist_ok=True)

            processed.write_text("hotel_name,location\n", encoding="utf-8")
            sample.write_text("hotel_name,location,trust_score\nHotel A,Delhi,80\n", encoding="utf-8")

            with patch.object(preview, "ROOT", root), patch.object(preview, "PROCESSED", processed), patch.object(preview, "SAMPLE", sample):
                rows, source = preview.load_rows()

            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["hotel_name"], "Hotel A")
            self.assertEqual(source, "data/examples/sample_hotel_trust_scores.csv")

    def test_fetch_public_page_info_extracts_fields(self) -> None:
        html = """
        <html>
          <head>
            <title>Demo Title</title>
            <meta name='description' content='Demo description'>
          </head>
          <body>
            <h1>Main Heading</h1>
            <h2>Sub Heading</h2>
            <p>Paragraph one.</p>
            <a href='https://example.org/a'>A</a>
            <img src='https://example.org/img.jpg' />
          </body>
        </html>
        """

        with patch.object(preview, "urlopen", return_value=DummyResponse(html)):
            result = preview.fetch_public_page_info("https://example.org")

        self.assertEqual(result["title"], "Demo Title")
        self.assertIn("Main Heading", result["h1_headings"])
        self.assertEqual(result["links_total"], 1)
        self.assertEqual(result["images_total"], 1)

    def test_render_html_contains_dynamic_api_calls(self) -> None:
        html = preview.render_html("data/examples/sample_hotel_trust_scores.csv")
        self.assertIn("/api/data", html)
        self.assertIn("/api/fetch", html)
        self.assertIn("setInterval(loadDashboardData, 10000)", html)


if __name__ == "__main__":
    unittest.main()
