# AI-Based Hotel Authenticity and Customer Trust Analysis Using Multimodal Analytics

This repository provides a production-oriented, Google Colab-compatible workflow for an MBA-level project that analyzes hotel authenticity and customer trust using public MakeMyTrip pages.

## 1) Step-by-step workflow

1. **Scrape public hotel listing + detail pages** with Selenium + BeautifulSoup.
2. **Extract structured fields**:
   - hotel name, location, rating, review text
   - official hotel images
   - user-uploaded/review images
3. **Run multimodal analytics**:
   - CLIP-based image similarity (official vs user images)
   - sentiment analysis from review text
   - BERTopic topic modeling for review themes
4. **Compute Hotel Trust Score** using normalized weighted features.
5. **Export scores** for dashboarding (CSV + Streamlit app).

---

## 2) Folder structure

```text
.
├── app/
│   └── streamlit_app.py
├── data/
│   ├── examples/
│   │   └── sample_hotel_trust_scores.csv
│   ├── raw/
│   │   ├── hotel_reviews_raw.csv
│   │   ├── image_manifest.json
│   │   └── images/
│   │       ├── official/
│   │       └── user/
│   ├── processed/
│   │   └── hotel_trust_scores.csv
│   └── reports/
│       └── topic_summary.csv
├── src/
│   ├── analysis/
│   │   ├── image_similarity.py
│   │   ├── sentiment.py
│   │   └── topic_modeling.py
│   ├── scraper/
│   │   └── selenium_scraper.py
│   ├── scoring/
│   │   └── trust_score.py
│   ├── config.py
│   └── pipeline.py
└── requirements.txt
```

---

## 3) Google Colab usage

```python
!pip install -r requirements.txt

# Optional (if running scraper in Colab runtime):
!apt-get update -y
!apt-get install -y chromium-chromedriver
```

Then run:

```python
from src.scraper.selenium_scraper import MakeMyTripHotelScraper
from src.pipeline import run_pipeline

scraper = MakeMyTripHotelScraper()
# Replace with a valid public city search URL (public pages only)
scraper.scrape_city(city_search_url="https://www.makemytrip.com/hotels/", max_pages=2, max_hotels=10)

df = run_pipeline()
print(df.head())
```

---

## 4) Dynamic scroll + pagination handling

- **Dynamic scroll** is implemented by repeatedly scrolling to bottom and checking page height change.
- **Pagination** is implemented by searching/clicking `Next` button until unavailable or page limit reached.
- Both are in `src/scraper/selenium_scraper.py` methods:
  - `_scroll_dynamic_content(...)`
  - `_next_page(...)`

---

## 5) Image extraction strategy (official vs user)

- Collect image URLs using HTML parsing and CSS rules.
- Separate by URL patterns (e.g., contains `hotel` vs contains `review`) and tune selectors for current DOM.
- Download and save to:
  - `data/raw/images/official/`
  - `data/raw/images/user/`
- Save mapping per hotel page in `data/raw/image_manifest.json`.

---

## 6) Trust Score formula

Let:
- \(S\) = sentiment index in [0,1]
- \(I\) = image similarity index in [0,1]
- \(V\) = normalized review volume in [0,1]
- \(R\) = normalized rating in [0,1]

Then:

\[
\text{Trust Score} = 100 \times (0.35S + 0.30I + 0.15V + 0.20R)
\]

You can adjust weights per business priorities.

---

## 7) Normalization details

- **Image similarity**: cosine similarity from CLIP embeddings, then min-max clipped to [0,1].
- **Sentiment**: model returns positive/negative score; mapped to signed [-1,1], then shifted to [0,1].
- **Review volume**: log-saturation normalization using `log1p(review_count)` to avoid bias to very high-volume hotels.
- **Rating**: min-max from 1–5 to [0,1].

---

## 8) Model performance evaluation

### Sentiment model
- Create a manually labeled validation subset (e.g., 500 reviews).
- Report accuracy, precision, recall, F1.
- Track per-topic sentiment error patterns.

### Topic model (BERTopic)
- Use coherence proxy (outlier ratio) and manual semantic coherence checks.
- Review top terms + representative docs per topic.

### Image similarity
- Build a small benchmark with known matching/non-matching image pairs.
- Evaluate using ROC-AUC, precision@k, threshold analysis.

### Trust score
- Sensitivity analysis on weights.
- Compare Trust Score against independent proxies (refund requests, complaints, return bookings if available).

---

## 9) MBA research hypotheses

1. **H1:** Hotels with higher image similarity index have significantly higher customer trust scores.
2. **H2:** Positive sentiment significantly mediates the relationship between star rating and trust score.
3. **H3:** Topic prevalence related to hygiene/service quality has stronger trust impact than location topics.
4. **H4:** Review volume moderates trust confidence: high-volume hotels show lower variance in trust score stability.
5. **H5:** Multimodal trust scoring predicts booking intent better than star rating alone.

---

### Quick frontend preview

If Streamlit is available:

```bash
streamlit run app/streamlit_app.py
```

If Streamlit is not available in your environment, run the dependency-free preview server:

```bash
python app/preview_server.py
```

Then open `http://localhost:8765`.

You can also paste any public website URL in the **"Paste URL and Fetch Public Information (No Login)"** section to extract accessible metadata/content snapshots without authentication.

The dependency-free preview is now dynamic: it reloads dashboard rows from `/api/data` every 10 seconds and supports manual refresh.

For local testability:

```bash
python -m unittest tests/test_preview_server.py -v
```

---

## 10) Suggested Streamlit dashboard design

- **Page 1: Overview**
  - KPI cards: avg trust score, top 10 hotels, high-risk hotels.
  - scatter: sentiment vs image similarity (bubble = review volume).
- **Page 2: Hotel Deep Dive**
  - trend of review sentiment over time.
  - topic distribution and representative reviews.
  - side-by-side official/user images + similarity metrics.
- **Page 3: Governance**
  - data freshness, scraping health, model drift indicators.
  - ethical compliance logs (public pages only, request rate limits).

---

## 11) Ethical and legal scraping considerations

- Scrape **only publicly accessible pages**.
- Respect platform Terms of Service and robots directives.
- Use polite request pacing (randomized delays, low rate).
- Do not bypass authentication/paywalls or anti-bot controls.
- Store only necessary data; avoid collecting PII.
- Add data retention and deletion policies for compliance.
- Use model outputs as decision support, not sole truth.

---

## 12) Production-grade scaling recommendations

- Decouple into services: scraper, feature extractor, scoring engine, dashboard API.
- Use message queue (Kafka/RabbitMQ) for async processing.
- Cache embeddings and model outputs for cost/performance.
- Store raw + curated data in object storage + warehouse.
- Add schema validation, retries, dead-letter queues.
- Monitor model drift and scrape breakage via alerts.

