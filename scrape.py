from playwright.sync_api import sync_playwright
from bs4 import BeautifulSoup
import pandas as pd
import time
import random
import re
import logging
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


AREAS = {
    "Αθήνα Κέντρο": "athens-center",
    "Καλλιθέα":     "kallithea",
    "Νέα Σμύρνη":   "nea-smyrni",
    "Γλυφάδα":      "glyfada",
    "Περιστέρι":    "peristeri",
    "Κηφισιά":      "kifisia",
    "Πειραιάς":     "piraeus",
    "Ζωγράφου":    "zografou",
    "Αθήνα Δυτικά": "athens-west",
    "Αθήνα Βόρεια": "athens-north",
}

MAX_PAGES_PER_AREA = 20  #για να φτάσουμε τις 5000 unique αγγελιες
OUTPUT_CSV         = f"spitogatos_rentals_{datetime.today().strftime('%Y%m%d')}.csv"
BASE_URL           = "https://www.spitogatos.gr"
HEADLESS           = False 



#PARSING


def parse_number(text):
    if not text:
        return None
    cleaned = re.sub(r"[^\d]", "", text.replace(".", "").replace(",", ""))
    try:
        return float(cleaned) if cleaned else None
    except ValueError:
        return None

def parse_listing(card, area_name):
    result = {
        "area": area_name,
        "scraped_at": datetime.now().isoformat(timespec="seconds")
    }
    try:
        #προσπερνά generic links
        property_href = None
        for a in card.find_all("a", href=True):
            if "/property/" in a["href"]:
                property_href = a["href"]
                break
                
        if not property_href:
            link_el = card.select_one("a[class*='link' i]") or card.select_one("a[href*='/property/']")
            if link_el:
                property_href = link_el["href"]

        if property_href:
            result["url"] = property_href if property_href.startswith("http") else BASE_URL + property_href
        else:
            return None  

        full_text = card.get_text(" ", strip=True)

        for sel in ["[class*='title' i]", "h3", "h4", "h2"]:
            el = card.select_one(sel)
            if el and el.get_text(strip=True):
                result["title"] = el.get_text(strip=True)
                break
        else:
            result["title"] = full_text[:80] if full_text else None

        #ελαστική εξαγωγή τιμής οπου ανθεκτική σε cloudflare noise & 2026
        price_text = None
        price_el = card.select_one("[class*='price' i]") or card.select_one("[class*='Price']")
        if price_el:
            price_text = price_el.get_text(strip=True)

        if price_text and "€" in price_text:
            price_match = re.search(r"([\d][.\d,]*)", price_text)
            result["price_eur"] = parse_number(price_match.group(1)) if price_match else None
        else:
            price_match = re.search(r"€\s*(\d{1,3}(?:\.\d{3})*)", full_text)
            if not price_match:
                price_match = re.search(r"(\d{1,3}(?:\.\d{3})*)\s*€", full_text)
            
            extracted_price = parse_number(price_match.group(1)) if price_match else None
            if extracted_price == 2026 or not extracted_price:
                return None  
            result["price_eur"] = extracted_price

        #εξαγωγή τ.μ.
        sqm_match = re.search(r"(\d+)\s*τ\.?μ\.?", full_text, re.IGNORECASE)
        if not sqm_match:
            sqm_match = re.search(r"(\d+)\s*m²", full_text, re.IGNORECASE)
        if not sqm_match:
            sqm_match = re.search(r"(\d+[\d.]*)\s*sq\.?m\.?", full_text, re.IGNORECASE)
        
        if not sqm_match and result.get("title"):
            sqm_match = re.search(r"(\d+)\s*(?:τ\.μ\.|m²|sq\.m\.)", result["title"], re.IGNORECASE)
            
        result["sqm"] = parse_number(sqm_match.group(1)) if sqm_match else None

        #υπολογισμός τιμής ανά τ.μ.
        if result.get("price_eur") is not None and result.get("sqm") is not None and result["sqm"] > 0:
            result["price_per_sqm"] = round(float(result["price_eur"]) / float(result["sqm"]), 2)
        else:
            result["price_per_sqm"] = None

        #εξαγωγή υπνοδωματίων (br)
        br_el = card.select_one('li[title="Bedrooms"]') or card.select_one('[class*="bedroom" i]')
        if br_el:
            br_match = re.search(r"(\d+)", br_el.get_text())
            result["br"] = int(br_match.group(1)) if br_match else None
        else:
            bedrooms_match = re.search(r"(\d+)\s*(?:υ/?δ|υπνοδωμάτι|bedroom|bed)", full_text, re.IGNORECASE)
            if bedrooms_match:
                result["br"] = int(bedrooms_match.group(1))
            else:
                result["br"] = 1 if "studio" in result.get("title", "").lower() else None

        #εξαγωγή μπάνιων (ba)
        ba_el = card.select_one('li[title="Bathrooms"]') or card.select_one('[class*="bathroom" i]')
        if ba_el:
            ba_match = re.search(r"(\d+)", ba_el.get_text())
            result["ba"] = int(ba_match.group(1)) if ba_match else None
        else:
            bathrooms_match = re.search(r"(\d+)\s*(?:μπάνι|bathroom|bath)", full_text, re.IGNORECASE)
            if bathrooms_match:
                result["ba"] = int(bathrooms_match.group(1))
            else:
                result["ba"] = 1 if "studio" in result.get("title", "").lower() else None

    except Exception:
        return None

    return result



def scrape_page(browser, url, area_name, accept_cookies_flag):
    context = browser.new_context(
        user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        viewport={"width": 1400, "height": 900},
        locale="el-GR",
    )
    page = context.new_page()
    listings = []

    try:
        page.goto(url, wait_until="networkidle", timeout=50000)
        page.wait_for_timeout(random.randint(3000, 5000))

        if accept_cookies_flag:
            for selector in ["button:has-text('Αποδοχή')", "button:has-text('Accept')", "button:has-text('ΑΠΟΔΟΧΗ')"]:
                try:
                    btn = page.locator(selector).first
                    if btn.is_visible(timeout=2000):
                        btn.click()
                        time.sleep(1)
                        break
                except Exception:
                    continue

        #αποτροπή κρασαρίσματος λόγω dynamic navigation
        try:
            for pct in [0.4, 0.7, 1.0]:
                page.evaluate(f"window.scrollTo(0, document.body.scrollHeight * {pct})")
                page.wait_for_timeout(1000)
        except Exception as scroll_err:
            log.debug(f"Scroll handling notice: {scroll_err}")

        html = page.content()
        soup = BeautifulSoup(html, "html.parser")

        cards = soup.find_all("article") or soup.select("[class*='tile' i]") or soup.select("[class*='card' i]") or soup.select("[data-testid*='listing']")

        if not cards:
            log.warning(f"   0 cards βρέθηκαν στη σελίδα.")
        else:
            for card in cards:
                listing = parse_listing(card, area_name)
                if listing:
                    listings.append(listing)

    except Exception as e:
        log.warning(f"  Σφάλμα κατά το page scraping: {e}")
    finally:
        context.close()

    return listings


def scrape_area(browser, area_name, area_slug):
    all_listings = []
    first_page = True

    for page_num in range(1, MAX_PAGES_PER_AREA + 1):
        if page_num == 1:
            url = f"{BASE_URL}/en/to_rent-homes/{area_slug}"
        else:
            url = f"{BASE_URL}/en/to_rent-homes/{area_slug}/page_{page_num}"

        log.info(f"{area_name} — σελίδα {page_num}/{MAX_PAGES_PER_AREA}")
        results = scrape_page(browser, url, area_name, first_page)
        first_page = False

        if not results:
            log.info(f" Δεν βρέθηκαν αποτελέσματα στη σελίδα {page_num}. Αλλαγή περιοχής...")
            break

        all_listings.extend(results)
        time.sleep(random.uniform(2.0, 4.5))

    return all_listings



#MAIN EXECUTION


def main():
    log.info(" Spitogatos Scraper ξεκινά (Pipeline για 5k Unique Real Estates)...")
    all_data = []
    checked_first_data = False  

    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=HEADLESS,
            args=["--disable-blink-features=AutomationControlled"]
        )

        for area_name, area_slug in AREAS.items():
            
            listings = scrape_area(browser, area_name, area_slug)
            log.info(f" {area_name}: Συλλέχθηκαν {len(listings)} έγκυρες αγγελίες")
            all_data.extend(listings)
            
            #ΕΛΕΓΧΟΣ ΜΟΝΟ ΣΤΗΝ ΠΡΩΤΗ ΠΕΡΙΟΧΗ
            if all_data and not checked_first_data:
                test_df = pd.DataFrame(all_data).drop_duplicates(subset=['url'])
                target_cols = ['area', 'title', 'price_eur', 'sqm', 'price_per_sqm', 'br', 'ba']
                
                for col in target_cols:
                    if col not in test_df.columns:
                        test_df[col] = None
                
                print("\n" + "="*75)
                print(" ΔΕΙΓΜΑ ΠΡΩΤΩΝ 5-10 ΕΓΓΡΑΦΩΝ ΓΙΑ ΕΛΕΓΧΟ ΟΡΘΟΤΗΤΑΣ:")
                print("="*75)
                print(test_df[target_cols].head(10).to_string(index=False))
                print("="*75 + "\n")
                
                ans = input("Φαίνονται σωστά τα δεδομένα; Θέλετε να συνεχίσει το full scraping; (yes/no): ")
                if ans.lower() not in ['yes', 'y']:
                    log.info(" Το scraping διακόπηκε από το χρήστη.")
                    browser.close()
                    return
                
                checked_first_data = True  
            
            if all_data:
                temp_df = pd.DataFrame(all_data).drop_duplicates(subset=['url'])
                log.info(f" [Πρόοδος] Τρέχον σύνολο ΜΟΝΑΔΙΚΩΝ αγγελιών: {len(temp_df)}")
                
            time.sleep(random.uniform(3.0, 5.0))

        browser.close()

    if not all_data:
        log.error(" Δεν συλλέχθηκαν δεδομένα.")
        return

    #τελική ρπεξεργασία & καθαρισμός
    df = pd.DataFrame(all_data)
    df.drop_duplicates(subset=['url'], inplace=True)
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    log.info(f"\n{'='*55}")
    log.info(f" ΤΕΛΙΚΟ ΣΥΝΟΛΟ ΜΟΝΑΔΙΚΩΝ ΑΚΙΝΗΤΩΝ: {len(df)}")
    log.info(f" Το αρχείο αποθηκεύτηκε ως: {OUTPUT_CSV}")
    log.info(f"{'='*55}\n")

if __name__ == "__main__":
    main()