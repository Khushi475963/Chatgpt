"""Selenium scraper for MakeMyTrip public hotel pages.

NOTE:
- Scrape only publicly accessible pages.
- Respect robots.txt and Terms of Service.
- Selectors can change; keep them in one place for easy maintenance.
"""

from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.common.exceptions import NoSuchElementException, TimeoutException
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait
from webdriver_manager.chrome import ChromeDriverManager

from src.config import Paths, ScraperConfig


@dataclass
class HotelRecord:
    hotel_name: str
    location: str
    rating: float | None
    review_text: str
    source_page: str


class MakeMyTripHotelScraper:
    def __init__(self, cfg: ScraperConfig | None = None, paths: Paths | None = None) -> None:
        self.cfg = cfg or ScraperConfig()
        self.paths = paths or Paths()
        self._ensure_dirs()

    def _ensure_dirs(self) -> None:
        for p in [
            self.paths.raw_data,
            self.paths.images_official,
            self.paths.images_user,
            self.paths.processed_data,
            self.paths.reports,
        ]:
            p.mkdir(parents=True, exist_ok=True)

    def _build_driver(self) -> webdriver.Chrome:
        chrome_options = Options()
        chrome_options.add_argument("--headless=new")
        chrome_options.add_argument("--disable-blink-features=AutomationControlled")
        chrome_options.add_argument("--window-size=1920,1080")
        chrome_options.add_argument("--no-sandbox")
        chrome_options.add_argument("--disable-dev-shm-usage")

        service = Service(ChromeDriverManager().install())
        driver = webdriver.Chrome(service=service, options=chrome_options)
        driver.implicitly_wait(self.cfg.implicit_wait_seconds)
        driver.set_page_load_timeout(self.cfg.page_load_timeout_seconds)
        return driver

    def _human_delay(self) -> None:
        time.sleep(random.uniform(self.cfg.action_delay_min, self.cfg.action_delay_max))

    def _scroll_dynamic_content(self, driver: webdriver.Chrome, max_scrolls: int = 8) -> None:
        """Scroll until content stops increasing or max_scrolls reached."""
        last_height = driver.execute_script("return document.body.scrollHeight")
        for _ in range(max_scrolls):
            driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
            time.sleep(self.cfg.scroll_pause_seconds)
            new_height = driver.execute_script("return document.body.scrollHeight")
            if new_height == last_height:
                break
            last_height = new_height

    def _extract_hotel_links(self, soup: BeautifulSoup) -> list[str]:
        links: list[str] = []
        for a in soup.select("a[href*='/hotel/']"):
            href = a.get("href")
            if href and href.startswith("http"):
                links.append(href)
        return sorted(set(links))

    def _next_page(self, driver: webdriver.Chrome) -> bool:
        """Handle pagination by clicking next if available."""
        try:
            next_button = driver.find_element(By.CSS_SELECTOR, "a[aria-label='Next']")
            if not next_button.is_enabled():
                return False
            next_button.click()
            self._human_delay()
            return True
        except NoSuchElementException:
            return False

    def _safe_text(self, soup: BeautifulSoup, selectors: Iterable[str], default: str = "") -> str:
        for sel in selectors:
            node = soup.select_one(sel)
            if node:
                return node.get_text(" ", strip=True)
        return default

    def _extract_hotel_detail(self, driver: webdriver.Chrome, url: str) -> tuple[list[HotelRecord], list[str], list[str]]:
        driver.get(url)
        self._human_delay()
        self._scroll_dynamic_content(driver)

        soup = BeautifulSoup(driver.page_source, "lxml")
        hotel_name = self._safe_text(soup, ["h1", "h1.hotelName"], "Unknown Hotel")
        location = self._safe_text(soup, ["span.address", "[data-testid='hotelAddress']"], "Unknown")

        rating_raw = self._safe_text(soup, ["span.reviewScore", "[data-testid='ratingValue']"], "")
        try:
            rating = float(rating_raw)
        except ValueError:
            rating = None

        reviews = [r.get_text(" ", strip=True) for r in soup.select("p, span") if "review" in " ".join(r.get("class", [])).lower()]
        reviews = [r for r in reviews if len(r) > 25][:100]

        official_imgs = [img.get("src") for img in soup.select("img") if img.get("src") and "hotel" in img.get("src", "").lower()]
        user_imgs = [img.get("src") for img in soup.select("img") if img.get("src") and "review" in img.get("src", "").lower()]

        records = [
            HotelRecord(
                hotel_name=hotel_name,
                location=location,
                rating=rating,
                review_text=txt,
                source_page=url,
            )
            for txt in reviews
        ]
        return records, sorted(set(official_imgs)), sorted(set(user_imgs))

    def _download_images(self, urls: list[str], out_dir: Path, prefix: str) -> list[str]:
        saved_paths: list[str] = []
        for idx, img_url in enumerate(urls):
            try:
                response = requests.get(img_url, timeout=20)
                response.raise_for_status()
                ext = ".jpg"
                out_path = out_dir / f"{prefix}_{idx}{ext}"
                out_path.write_bytes(response.content)
                saved_paths.append(str(out_path))
                self._human_delay()
            except requests.RequestException:
                continue
        return saved_paths

    def scrape_city(self, city_search_url: str, max_pages: int = 2, max_hotels: int = 10) -> pd.DataFrame:
        all_records: list[HotelRecord] = []
        image_manifest: list[dict] = []

        driver = self._build_driver()
        try:
            driver.get(city_search_url)
            self._human_delay()
            for _ in range(max_pages):
                try:
                    WebDriverWait(driver, 20).until(EC.presence_of_element_located((By.TAG_NAME, "body")))
                except TimeoutException:
                    break

                self._scroll_dynamic_content(driver)
                soup = BeautifulSoup(driver.page_source, "lxml")
                hotel_links = self._extract_hotel_links(soup)[:max_hotels]

                for hotel_url in hotel_links:
                    records, official_imgs, user_imgs = self._extract_hotel_detail(driver, hotel_url)
                    all_records.extend(records)

                    official_paths = self._download_images(official_imgs[:20], self.paths.images_official, "official")
                    user_paths = self._download_images(user_imgs[:20], self.paths.images_user, "user")
                    image_manifest.append(
                        {
                            "source_page": hotel_url,
                            "official_image_paths": official_paths,
                            "user_image_paths": user_paths,
                        }
                    )

                if not self._next_page(driver):
                    break
        finally:
            driver.quit()

        df = pd.DataFrame([asdict(x) for x in all_records])
        df.to_csv(self.paths.raw_data / "hotel_reviews_raw.csv", index=False)
        pd.DataFrame(image_manifest).to_json(self.paths.raw_data / "image_manifest.json", orient="records", indent=2)
        return df


if __name__ == "__main__":
    scraper = MakeMyTripHotelScraper()
    # Replace with a valid public city search URL from MakeMyTrip.
    data = scraper.scrape_city(city_search_url="https://www.makemytrip.com/hotels/")
    print(data.head())
