import os, re, io, json, math, hashlib
from datetime import datetime, timezone
from urllib.parse import urljoin, urlparse

import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.express as px
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob

load_dotenv()
st.set_page_config(page_title="Competitor Intelligence AI", page_icon="📊", layout="wide")

DEFAULT_DB = "postgresql+psycopg2://appuser:apppassword@localhost:5432/competitor_intel"
DATABASE_URL = os.getenv("DATABASE_URL", DEFAULT_DB)
HEADERS = {"User-Agent": "Mozilla/5.0 CompetitorIntelBot/1.0 (+research use)"}

@st.cache_resource
def get_engine():
    return create_engine(DATABASE_URL, pool_pre_ping=True)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS competitors (
    competitor_id SERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    base_url TEXT UNIQUE NOT NULL,
    created_at TIMESTAMPTZ DEFAULT now()
);
CREATE TABLE IF NOT EXISTS scrape_runs (
    run_id SERIAL PRIMARY KEY,
    competitor_id INTEGER REFERENCES competitors(competitor_id),
    source_url TEXT NOT NULL,
    run_type TEXT NOT NULL,
    status TEXT NOT NULL,
    message TEXT,
    created_at TIMESTAMPTZ DEFAULT now()
);
CREATE TABLE IF NOT EXISTS products (
    product_id SERIAL PRIMARY KEY,
    competitor_id INTEGER REFERENCES competitors(competitor_id),
    product_url TEXT UNIQUE NOT NULL,
    product_name TEXT,
    brand TEXT,
    category TEXT,
    image_url TEXT,
    current_price NUMERIC,
    original_price NUMERIC,
    discount_percent NUMERIC,
    currency TEXT DEFAULT 'USD',
    rating NUMERIC,
    review_count INTEGER DEFAULT 0,
    sold_count INTEGER DEFAULT 0,
    availability TEXT,
    badges TEXT,
    sales_score NUMERIC DEFAULT 0,
    opportunity_score NUMERIC DEFAULT 0,
    last_seen_at TIMESTAMPTZ DEFAULT now(),
    created_at TIMESTAMPTZ DEFAULT now()
);
CREATE TABLE IF NOT EXISTS reviews (
    review_id SERIAL PRIMARY KEY,
    product_id INTEGER REFERENCES products(product_id),
    review_hash TEXT UNIQUE,
    review_text TEXT NOT NULL,
    rating NUMERIC,
    sentiment TEXT,
    sentiment_score NUMERIC,
    confidence NUMERIC,
    complaint_tags TEXT,
    created_at TIMESTAMPTZ DEFAULT now()
);
CREATE TABLE IF NOT EXISTS price_history (
    price_history_id SERIAL PRIMARY KEY,
    product_id INTEGER REFERENCES products(product_id),
    price NUMERIC,
    original_price NUMERIC,
    captured_at TIMESTAMPTZ DEFAULT now()
);
"""

def init_db():
    eng = get_engine()
    with eng.begin() as conn:
        for stmt in SCHEMA_SQL.split(';'):
            if stmt.strip():
                conn.execute(text(stmt))

def upsert_competitor(name, base_url):
    with get_engine().begin() as conn:
        row = conn.execute(text("""
            INSERT INTO competitors(name, base_url)
            VALUES (:name, :base_url)
            ON CONFLICT(base_url) DO UPDATE SET name=EXCLUDED.name
            RETURNING competitor_id
        """), {"name": name, "base_url": base_url}).fetchone()
        return row[0]

def save_run(competitor_id, source_url, run_type, status, message=""):
    with get_engine().begin() as conn:
        conn.execute(text("""INSERT INTO scrape_runs(competitor_id, source_url, run_type, status, message)
            VALUES(:cid,:url,:rt,:st,:msg)"""), {"cid": competitor_id, "url": source_url, "rt": run_type, "st": status, "msg": message})

def clean_text(s):
    return re.sub(r"\s+", " ", (s or "")).strip()

def parse_price(text_value):
    if not text_value:
        return None
    m = re.search(r"(?:USD|US\$|\$)?\s*([0-9]{1,3}(?:,[0-9]{3})*(?:\.\d{1,2})?|[0-9]+(?:\.\d{1,2})?)", text_value)
    return float(m.group(1).replace(',', '')) if m else None

def parse_int_signal(txt, words):
    txt = txt.lower()
    patterns = [rf"([0-9][0-9,\.]*\s*[kKmM]?)\s*(?:\+)?\s*(?:{'|'.join(words)})", rf"(?:{'|'.join(words)})\s*([0-9][0-9,\.]*\s*[kKmM]?)"]
    for p in patterns:
        m = re.search(p, txt)
        if m:
            val = m.group(1).replace(',', '').lower().strip()
            mult = 1
            if val.endswith('k'): mult, val = 1000, val[:-1]
            if val.endswith('m'): mult, val = 1000000, val[:-1]
            try: return int(float(val) * mult)
            except: pass
    return 0

def fetch_html(url):
    r = requests.get(url, headers=HEADERS, timeout=20)
    r.raise_for_status()
    return r.text

def extract_product_links(category_url, html, max_products=50):
    soup = BeautifulSoup(html, "lxml")
    links = []
    for a in soup.select("a[href]"):
        href = a.get("href")
        full = urljoin(category_url, href)
        txt = clean_text(a.get_text(" "))
        path = urlparse(full).path.lower()
        if any(k in path for k in ["product", "products", "item", "p/"]) or re.search(r"/dp/|/itm/", path):
            links.append((full.split('#')[0], txt))
    seen, result = set(), []
    for url, txt in links:
        if url not in seen and len(result) < max_products:
            seen.add(url); result.append({"url": url, "anchor_text": txt})
    return result

def jsonld_products(soup):
    results = []
    for script in soup.select('script[type="application/ld+json"]'):
        try:
            data = json.loads(script.string or '{}')
        except Exception:
            continue
        items = data if isinstance(data, list) else [data]
        for item in items:
            if isinstance(item, dict) and item.get('@graph'):
                items += item.get('@graph')
            if isinstance(item, dict) and item.get('@type') in ['Product', ['Product']]:
                results.append(item)
    return results

def extract_product(product_url, category=None):
    html = fetch_html(product_url)
    soup = BeautifulSoup(html, "lxml")
    page_text = clean_text(soup.get_text(" "))
    jd = jsonld_products(soup)
    p = jd[0] if jd else {}
    offers = p.get('offers', {}) if isinstance(p, dict) else {}
    if isinstance(offers, list): offers = offers[0] if offers else {}
    agg = p.get('aggregateRating', {}) if isinstance(p, dict) else {}
    name = clean_text(p.get('name') if isinstance(p, dict) else '') or clean_text((soup.find('h1') or soup.find('title')).get_text(" ") if (soup.find('h1') or soup.find('title')) else '')
    price = parse_price(str(offers.get('price') if isinstance(offers, dict) else '')) or parse_price(page_text[:5000])
    original_price = None
    rating = None
    review_count = 0
    try: rating = float(agg.get('ratingValue')) if agg else None
    except: rating = None
    try: review_count = int(float(str(agg.get('reviewCount', 0)).replace(',', ''))) if agg else 0
    except: review_count = 0
    if not review_count: review_count = parse_int_signal(page_text, ['reviews','ratings'])
    sold_count = parse_int_signal(page_text, ['sold','bought','purchased','orders'])
    badges = ', '.join(sorted(set(re.findall(r"\b(best\s*seller|bestseller|trending|popular|hot|new arrival|limited time)\b", page_text, flags=re.I))))
    image = p.get('image') if isinstance(p, dict) else None
    if isinstance(image, list): image = image[0] if image else None
    availability = clean_text(str(offers.get('availability', ''))).split('/')[-1] if isinstance(offers, dict) else ''
    return score_product({
        "product_url": product_url, "product_name": name[:500], "category": category, "image_url": image,
        "current_price": price, "original_price": original_price, "rating": rating, "review_count": review_count,
        "sold_count": sold_count, "availability": availability, "badges": badges, "currency": "USD"
    })

def score_product(d):
    review = d.get('review_count') or 0
    sold = d.get('sold_count') or 0
    rating = d.get('rating') or 0
    badge_bonus = 15 if d.get('badges') else 0
    sales_score = min(100, math.log1p(review)*12 + math.log1p(sold)*14 + rating*8 + badge_bonus)
    price = d.get('current_price') or 0
    price_fit = 15 if 10 <= price <= 100 else 5 if price else 8
    opportunity = min(100, sales_score*0.55 + (5-rating)*8 + price_fit + (10 if review >= 50 and rating < 4.2 else 0))
    d['sales_score'] = round(sales_score, 2)
    d['opportunity_score'] = round(opportunity, 2)
    return d

def save_product(competitor_id, d):
    with get_engine().begin() as conn:
        row = conn.execute(text("""
            INSERT INTO products(competitor_id, product_url, product_name, brand, category, image_url, current_price, original_price,
                discount_percent, currency, rating, review_count, sold_count, availability, badges, sales_score, opportunity_score, last_seen_at)
            VALUES(:competitor_id,:product_url,:product_name,:brand,:category,:image_url,:current_price,:original_price,
                :discount_percent,:currency,:rating,:review_count,:sold_count,:availability,:badges,:sales_score,:opportunity_score,now())
            ON CONFLICT(product_url) DO UPDATE SET product_name=EXCLUDED.product_name, current_price=EXCLUDED.current_price,
                rating=EXCLUDED.rating, review_count=EXCLUDED.review_count, sold_count=EXCLUDED.sold_count, badges=EXCLUDED.badges,
                sales_score=EXCLUDED.sales_score, opportunity_score=EXCLUDED.opportunity_score, last_seen_at=now()
            RETURNING product_id
        """), {**{"competitor_id": competitor_id, "brand": None, "discount_percent": None}, **d}).fetchone()
        conn.execute(text("INSERT INTO price_history(product_id, price, original_price) VALUES(:pid,:p,:op)"), {"pid": row[0], "p": d.get('current_price'), "op": d.get('original_price')})
        return row[0]

analyzer = SentimentIntensityAnalyzer()
def analyze_sentiment(review_text):
    v = analyzer.polarity_scores(review_text)['compound']
    tb = TextBlob(review_text).sentiment.polarity
    score = (v + tb) / 2
    sentiment = "Positive" if score >= 0.08 else "Negative" if score <= -0.08 else "Neutral"
    confidence = min(99, round(abs(score) * 100 + 50, 2))
    complaints = []
    tags = {"quality":"cheap|broken|poor quality|bad material|defect", "shipping":"late|delay|slow shipping|lost|arrived", "size":"small|large|size|fit", "price":"expensive|price|worth|overpriced", "service":"refund|support|response|customer service"}
    for tag, pat in tags.items():
        if re.search(pat, review_text, re.I): complaints.append(tag)
    return sentiment, round(score, 4), confidence, ','.join(complaints)

def extract_reviews(product_url, selector=None, max_reviews=200):
    html = fetch_html(product_url)
    soup = BeautifulSoup(html, 'lxml')
    candidates = []
    if selector:
        candidates.extend([clean_text(x.get_text(' ')) for x in soup.select(selector)])
    for sel in ['.review', '.reviews', '[class*=review]', '[data-testid*=review]', 'blockquote']:
        candidates.extend([clean_text(x.get_text(' ')) for x in soup.select(sel)])
    out, seen = [], set()
    for t in candidates:
        if 20 <= len(t) <= 1500 and t not in seen:
            seen.add(t); out.append(t)
        if len(out) >= max_reviews: break
    return out

def save_reviews(product_id, reviews):
    count = 0
    with get_engine().begin() as conn:
        for r in reviews:
            sentiment, score, conf, complaints = analyze_sentiment(r)
            h = hashlib.sha256((str(product_id)+r).encode()).hexdigest()
            res = conn.execute(text("""
                INSERT INTO reviews(product_id, review_hash, review_text, sentiment, sentiment_score, confidence, complaint_tags)
                VALUES(:pid,:h,:txt,:sent,:score,:conf,:tags)
                ON CONFLICT(review_hash) DO NOTHING
            """), {"pid": product_id, "h": h, "txt": r, "sent": sentiment, "score": score, "conf": conf, "tags": complaints})
            count += res.rowcount or 0
    return count

def load_df(sql, params=None):
    return pd.read_sql_query(text(sql), get_engine(), params=params or {})

st.title("📊 Competitor Intelligence AI with PostgreSQL")
st.caption("Scrape competitor products, estimate high-sales signals, analyze reviews, calculate opportunity score, and store everything in PostgreSQL.")

with st.sidebar:
    st.header("Database")
    st.code(DATABASE_URL.split('@')[-1] if '@' in DATABASE_URL else DATABASE_URL, language=None)
    if st.button("Initialize / Update PostgreSQL Schema"):
        try:
            init_db(); st.success("PostgreSQL schema is ready.")
        except Exception as e: st.error(str(e))
    page = st.radio("Module", ["Dashboard", "Find High-Sales Products", "Analyze Product Reviews", "Product Opportunity Finder", "Price Intelligence", "Exports"])

try:
    init_db()
except Exception as e:
    st.error("Cannot connect to PostgreSQL. Start PostgreSQL or update DATABASE_URL in .env.")
    st.exception(e)
    st.stop()

if page == "Find High-Sales Products":
    st.subheader("Find High-Sales Products from Competitor Category URL")
    c1, c2 = st.columns(2)
    comp_name = c1.text_input("Competitor Name", "Competitor")
    category = c2.text_input("Category", "Dresses")
    url = st.text_input("Competitor category/listing URL")
    max_products = st.slider("Max products to scan", 5, 100, 30)
    if st.button("Scrape Category and Score Products", type="primary") and url:
        cid = upsert_competitor(comp_name, urlparse(url).netloc)
        with st.spinner("Crawling category and product pages..."):
            try:
                links = extract_product_links(url, fetch_html(url), max_products)
                rows=[]
                for l in links:
                    try:
                        prod = extract_product(l['url'], category)
                        pid = save_product(cid, prod)
                        rows.append(prod)
                    except Exception as inner:
                        rows.append({"product_url": l['url'], "product_name": l.get('anchor_text'), "error": str(inner)})
                save_run(cid, url, "category_products", "success", f"{len(rows)} product links processed")
                st.success(f"Processed {len(rows)} products")
                st.dataframe(pd.DataFrame(rows).sort_values('sales_score', ascending=False), use_container_width=True)
            except Exception as e:
                save_run(cid, url, "category_products", "failed", str(e)); st.error(str(e))

elif page == "Analyze Product Reviews":
    st.subheader("Scrape Reviews and Run AI Sentiment")
    comp_name = st.text_input("Competitor Name", "Competitor")
    product_url = st.text_input("Product review page URL")
    selector = st.text_input("Optional review CSS selector", placeholder=".review-text")
    if st.button("Scrape Reviews", type="primary") and product_url:
        cid = upsert_competitor(comp_name, urlparse(product_url).netloc)
        prod = extract_product(product_url, "Review Analysis")
        pid = save_product(cid, prod)
        reviews = extract_reviews(product_url, selector or None)
        inserted = save_reviews(pid, reviews)
        save_run(cid, product_url, "reviews", "success", f"{inserted} new reviews")
        st.success(f"Collected {len(reviews)} reviews, inserted {inserted} new reviews")
        df = load_df("SELECT review_text, sentiment, sentiment_score, confidence, complaint_tags FROM reviews WHERE product_id=:pid ORDER BY review_id DESC", {"pid": pid})
        st.dataframe(df, use_container_width=True)

elif page == "Dashboard":
    st.subheader("Executive Overview")
    products = load_df("SELECT * FROM products ORDER BY last_seen_at DESC")
    reviews = load_df("SELECT * FROM reviews ORDER BY created_at DESC")
    a,b,c,d = st.columns(4)
    a.metric("Products", len(products)); b.metric("Reviews", len(reviews))
    c.metric("Avg Rating", round(products['rating'].dropna().mean(),2) if len(products) and products['rating'].notna().any() else 0)
    d.metric("Avg Sales Score", round(products['sales_score'].dropna().mean(),2) if len(products) else 0)
    if len(products):
        st.plotly_chart(px.bar(products.sort_values('sales_score', ascending=False).head(20), x='product_name', y='sales_score', title='Top High-Sales Product Signals'), use_container_width=True)
        st.dataframe(products[['product_name','current_price','rating','review_count','sold_count','badges','sales_score','opportunity_score','product_url']].sort_values('opportunity_score', ascending=False), use_container_width=True)
    if len(reviews):
        st.plotly_chart(px.pie(reviews, names='sentiment', title='Review Sentiment Distribution'), use_container_width=True)

elif page == "Product Opportunity Finder":
    st.subheader("Product Opportunity Finder")
    df = load_df("SELECT product_name, current_price, rating, review_count, sold_count, badges, sales_score, opportunity_score, product_url FROM products ORDER BY opportunity_score DESC")
    st.info("Opportunity Score favors products with demand signals, weak ratings, useful price range, and review volume.")
    st.dataframe(df, use_container_width=True)

elif page == "Price Intelligence":
    st.subheader("Price Intelligence")
    df = load_df("SELECT p.product_name, c.name competitor, p.current_price, p.original_price, p.rating, p.review_count, p.sales_score, p.product_url FROM products p LEFT JOIN competitors c ON p.competitor_id=c.competitor_id ORDER BY p.current_price NULLS LAST")
    if len(df):
        st.plotly_chart(px.histogram(df.dropna(subset=['current_price']), x='current_price', nbins=30, title='Competitor Price Distribution'), use_container_width=True)
    st.dataframe(df, use_container_width=True)

elif page == "Exports":
    st.subheader("Export Data")
    products = load_df("SELECT * FROM products ORDER BY opportunity_score DESC")
    reviews = load_df("SELECT * FROM reviews ORDER BY created_at DESC")
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        products.to_excel(writer, sheet_name='Products', index=False)
        reviews.to_excel(writer, sheet_name='Reviews', index=False)
    st.download_button("Download Excel Report", output.getvalue(), "competitor_intelligence_report.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.download_button("Download Products CSV", products.to_csv(index=False), "products.csv", "text/csv")
