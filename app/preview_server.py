from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from html import unescape
from html.parser import HTMLParser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data/examples/sample_hotel_trust_scores.csv"
PROCESSED = ROOT / "data/processed/hotel_trust_scores.csv"


@dataclass
class PublicPageSnapshot:
    url: str
    content_type: str
    title: str = ""
    meta_description: str = ""
    h1_headings: list[str] = field(default_factory=list)
    h2_headings: list[str] = field(default_factory=list)
    paragraph_samples: list[str] = field(default_factory=list)
    links_total: int = 0
    images_total: int = 0
    links_sample: list[str] = field(default_factory=list)
    images_sample: list[str] = field(default_factory=list)
    note: str = "Fetched only publicly accessible content without login."


class PublicPageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._in_title = False
        self._active_heading: str | None = None
        self._in_paragraph = False

        self.title_parts: list[str] = []
        self.meta_description = ""
        self.h1_headings: list[str] = []
        self.h2_headings: list[str] = []
        self.paragraphs: list[str] = []
        self.links: list[str] = []
        self.images: list[str] = []

        self._current_heading_parts: list[str] = []
        self._current_paragraph_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attrs_dict = {k.lower(): (v or "") for k, v in attrs}
        tag = tag.lower()

        if tag == "title":
            self._in_title = True
        elif tag in {"h1", "h2"}:
            self._active_heading = tag
            self._current_heading_parts = []
        elif tag == "p":
            self._in_paragraph = True
            self._current_paragraph_parts = []

        if tag == "meta" and attrs_dict.get("name", "").lower() == "description" and not self.meta_description:
            self.meta_description = attrs_dict.get("content", "").strip()

        if tag == "a" and attrs_dict.get("href"):
            self.links.append(attrs_dict["href"])

        if tag == "img" and attrs_dict.get("src"):
            self.images.append(attrs_dict["src"])

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "title":
            self._in_title = False

        if tag in {"h1", "h2"} and self._active_heading == tag:
            text = _clean_text(" ".join(self._current_heading_parts))
            if text:
                if tag == "h1":
                    self.h1_headings.append(text)
                else:
                    self.h2_headings.append(text)
            self._active_heading = None

        if tag == "p" and self._in_paragraph:
            text = _clean_text(" ".join(self._current_paragraph_parts))
            if text:
                self.paragraphs.append(text)
            self._in_paragraph = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        if self._active_heading:
            self._current_heading_parts.append(data)
        if self._in_paragraph:
            self._current_paragraph_parts.append(data)


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", unescape(text)).strip()


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    try:
        with path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
            return [r for r in rows if any((v or "").strip() for v in r.values())]
    except Exception:
        return []


def load_rows() -> tuple[list[dict[str, str]], str]:
    processed_rows = _read_csv(PROCESSED)
    if processed_rows:
        return processed_rows, str(PROCESSED.relative_to(ROOT))

    sample_rows = _read_csv(SAMPLE)
    if sample_rows:
        return sample_rows, str(SAMPLE.relative_to(ROOT))

    return [], "no data source found"


def fetch_public_page_info(url: str) -> dict:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return {"error": "Only http/https URLs are allowed."}

    req = Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
        },
    )

    try:
        with urlopen(req, timeout=25) as resp:
            content_type = resp.headers.get("Content-Type", "")
            html = resp.read().decode("utf-8", errors="replace")
    except Exception as exc:
        return {"error": f"Unable to fetch URL: {exc}"}

    parser = PublicPageParser()
    parser.feed(html)

    snapshot = PublicPageSnapshot(
        url=url,
        content_type=content_type,
        title=_clean_text(" ".join(parser.title_parts)),
        meta_description=parser.meta_description,
        h1_headings=parser.h1_headings[:10],
        h2_headings=parser.h2_headings[:10],
        paragraph_samples=parser.paragraphs[:10],
        links_total=len(parser.links),
        images_total=len(parser.images),
        links_sample=parser.links[:20],
        images_sample=parser.images[:20],
    )
    return snapshot.__dict__


def _json_response(handler: BaseHTTPRequestHandler, payload: dict | list, status: int = 200) -> None:
    body = json.dumps(payload, indent=2).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def render_html(source_label: str) -> str:
    return f"""<!doctype html>
<html>
<head>
  <meta charset=\"utf-8\" />
  <meta name=\"viewport\" content=\"width=device-width,initial-scale=1\" />
  <title>Hotel Trust Dashboard Preview</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; background:#f8fafc; color:#111827; }}
    .grid {{ display:grid; grid-template-columns: repeat(3, minmax(150px,1fr)); gap:12px; margin: 14px 0 20px; }}
    .card {{ background:white; border:1px solid #e5e7eb; border-radius:12px; padding:14px; }}
    .label {{ font-size:12px; color:#6b7280; }}
    .value {{ font-size:22px; font-weight:700; }}
    table {{ width:100%; border-collapse:collapse; background:white; border-radius:12px; overflow:hidden; }}
    th, td {{ border-bottom:1px solid #eee; padding:10px; text-align:left; font-size:14px; }}
    th {{ background:#111827; color:white; }}
    .hint {{ color:#6b7280; font-size:13px; margin:8px 0 18px; }}
    .section {{ margin-top: 28px; background:white; border:1px solid #e5e7eb; border-radius:12px; padding:16px; }}
    input {{ width: 70%; padding: 10px; border:1px solid #d1d5db; border-radius:8px; }}
    button {{ padding:10px 14px; border:0; border-radius:8px; background:#111827; color:white; cursor:pointer; }}
    pre {{ white-space: pre-wrap; word-wrap: break-word; background:#0b1020; color:#e5e7eb; padding:12px; border-radius:8px; max-height: 360px; overflow:auto; }}
  </style>
</head>
<body>
  <h1>AI-Based Hotel Authenticity and Customer Trust Analysis</h1>
  <div class=\"hint\">Preview source: <code>{source_label}</code>. Dynamic data refresh enabled every 10 seconds.</div>

  <div class=\"grid\">
    <div class=\"card\"><div class=\"label\">Hotels</div><div class=\"value\" id=\"kpi-hotels\">0</div></div>
    <div class=\"card\"><div class=\"label\">Average Trust Score</div><div class=\"value\" id=\"kpi-avg\">0</div></div>
    <div class=\"card\"><div class=\"label\">Top Trust Score</div><div class=\"value\" id=\"kpi-top\">0</div></div>
  </div>

  <button onclick=\"loadDashboardData()\">Refresh Data</button>
  <table>
    <thead>
      <tr>
        <th>Hotel</th><th>Location</th><th>Rating</th><th>Reviews</th><th>Sentiment</th><th>Image Similarity</th><th>Trust Score</th>
      </tr>
    </thead>
    <tbody id=\"rows\"></tbody>
  </table>

  <div class=\"section\">
    <h2>Paste URL and Fetch Public Information (No Login)</h2>
    <p class=\"hint\">Fetches only publicly accessible page data: title, headings, text samples, links and image references.</p>
    <input id=\"url\" placeholder=\"https://example.com\" />
    <button onclick=\"runFetch()\">Fetch</button>
    <pre id=\"out\">Waiting for URL...</pre>
  </div>

  <script>
    function setKpis(rows) {{
      const trust = rows.map(r => Number(r.trust_score || 0));
      const avg = trust.length ? trust.reduce((a,b)=>a+b,0)/trust.length : 0;
      const top = trust.length ? Math.max(...trust) : 0;
      document.getElementById('kpi-hotels').textContent = String(rows.length);
      document.getElementById('kpi-avg').textContent = avg.toFixed(2);
      document.getElementById('kpi-top').textContent = top.toFixed(2);
    }}

    function renderRows(rows) {{
      rows.sort((a,b) => Number(b.trust_score||0)-Number(a.trust_score||0));
      const tbody = document.getElementById('rows');
      tbody.innerHTML = rows.map(r => `
        <tr>
          <td>${{r.hotel_name||''}}</td>
          <td>${{r.location||''}}</td>
          <td>${{r.rating||''}}</td>
          <td>${{r.review_volume||''}}</td>
          <td>${{r.sentiment_index||''}}</td>
          <td>${{r.image_similarity_index||''}}</td>
          <td><b>${{r.trust_score||''}}</b></td>
        </tr>
      `).join('');
    }}

    async function loadDashboardData() {{
      try {{
        const res = await fetch('/api/data');
        const payload = await res.json();
        const rows = payload.rows || [];
        setKpis(rows);
        renderRows(rows);
      }} catch (e) {{
        document.getElementById('rows').innerHTML = `<tr><td colspan=\"7\">Unable to load dashboard data: ${{e}}</td></tr>`;
      }}
    }}

    async function runFetch() {{
      const url = document.getElementById('url').value.trim();
      if (!url) {{
        document.getElementById('out').textContent = 'Please paste a URL first.';
        return;
      }}
      document.getElementById('out').textContent = 'Fetching...';
      try {{
        const res = await fetch('/api/fetch?url=' + encodeURIComponent(url));
        const data = await res.json();
        document.getElementById('out').textContent = JSON.stringify(data, null, 2);
      }} catch (e) {{
        document.getElementById('out').textContent = 'Fetch failed: ' + e;
      }}
    }}

    loadDashboardData();
    setInterval(loadDashboardData, 10000);
  </script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)

        if parsed.path in {"/", "/index.html"}:
            rows, source = load_rows()
            html = render_html(source).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if parsed.path == "/api/data":
            rows, source = load_rows()
            _json_response(self, {"rows": rows, "source": source})
            return

        if parsed.path == "/api/fetch":
            params = parse_qs(parsed.query)
            url = (params.get("url") or [""])[0]
            result = fetch_public_page_info(url)
            _json_response(self, result)
            return

        _json_response(self, {"error": "Not found"}, status=404)


def main() -> None:
    host, port = "0.0.0.0", 8765
    server = HTTPServer((host, port), Handler)
    print(f"Preview server running at http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
