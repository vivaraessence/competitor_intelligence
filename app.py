import os, re, io, json, math, hashlib
from datetime import datetime, timezone
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests
import streamlit as st
import plotly.express as px
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob

load_dotenv()
st.set_page_config(page_title="Competitor Intelligence AI", page_icon="📊", layout="wide")

DEFAULT_DB = "postgresql+psycopg2://appuser:apppassword@postgres:5432/competitor_intel"
DATABASE_URL = os.getenv("DATABASE_URL", DEFAULT_DB)
HEADERS = {"User-Agent": "Mozilla/5.0 CompetitorIntelBot/2.0 (+business research)"}

@st.cache_resource
def get_engine():
    return create_engine(DATABASE_URL, pool_pre_ping=True)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS competitors (
    competitor_id SERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    base_url TEXT UNIQUE NOT NULL,
    notes TEXT,
    created_at TIMESTAMPTZ DEFAULT now(),
    updated_at TIMESTAMPTZ DEFAULT now()
);
CREATE TABLE IF NOT EXISTS competitor_categories (
    category_id SERIAL PRIMARY KEY,
    competitor_id INTEGER REFERENCES competitors(competitor_id) ON DELETE CASCADE,
    category_name TEXT NOT NULL,
    category_url TEXT NOT NULL,
    parent_category_id INTEGER REFERENCES competitor_categories(category_id),
    created_at TIMESTAMPTZ DEFAULT now(),
    UNIQUE(competitor_id, category_url)
);
CREATE TABLE IF NOT EXISTS scrape_runs (
    run_id SERIAL PRIMARY KEY,
    competitor_id INTEGER REFERENCES competitors(competitor_id),
    category_id INTEGER REFERENCES competitor_categories(category_id),
    source_url TEXT NOT NULL,
    run_type TEXT NOT NULL,
    status TEXT NOT NULL,
    message TEXT,
    created_at TIMESTAMPTZ DEFAULT now()
);
CREATE TABLE IF NOT EXISTS products (
    product_id SERIAL PRIMARY KEY,
    competitor_id INTEGER REFERENCES competitors(competitor_id),
    category_id INTEGER REFERENCES competitor_categories(category_id),
    product_url TEXT UNIQUE NOT NULL,
    product_name TEXT,
    sku TEXT,
    brand TEXT,
    category TEXT,
    image_url TEXT,
    images TEXT,
    variations TEXT,
    availability TEXT,
    current_price NUMERIC,
    sale_price NUMERIC,
    original_price NUMERIC,
    discount_percent NUMERIC,
    currency TEXT DEFAULT 'USD',
    rating NUMERIC,
    rating_count INTEGER DEFAULT 0,
    review_count INTEGER DEFAULT 0,
    sold_count INTEGER DEFAULT 0,
    bestseller_badge BOOLEAN DEFAULT FALSE,
    trending_badge BOOLEAN DEFAULT FALSE,
    new_arrival_badge BOOLEAN DEFAULT FALSE,
    badges TEXT,
    sales_score NUMERIC DEFAULT 0,
    opportunity_score NUMERIC DEFAULT 0,
    trend_score NUMERIC DEFAULT 0,
    status TEXT DEFAULT 'active',
    last_seen_at TIMESTAMPTZ DEFAULT now(),
    created_at TIMESTAMPTZ DEFAULT now()
);
CREATE TABLE IF NOT EXISTS reviews (
    review_id SERIAL PRIMARY KEY,
    product_id INTEGER REFERENCES products(product_id) ON DELETE CASCADE,
    review_hash TEXT UNIQUE,
    review_text TEXT NOT NULL,
    rating NUMERIC,
    sentiment TEXT,
    sentiment_score NUMERIC,
    confidence NUMERIC,
    complaint_tags TEXT,
    keywords TEXT,
    created_at TIMESTAMPTZ DEFAULT now()
);
CREATE TABLE IF NOT EXISTS price_history (
    price_history_id SERIAL PRIMARY KEY,
    product_id INTEGER REFERENCES products(product_id) ON DELETE CASCADE,
    price NUMERIC,
    sale_price NUMERIC,
    original_price NUMERIC,
    discount_percent NUMERIC,
    captured_at TIMESTAMPTZ DEFAULT now()
);
CREATE TABLE IF NOT EXISTS product_snapshots (
    snapshot_id SERIAL PRIMARY KEY,
    product_id INTEGER REFERENCES products(product_id) ON DELETE CASCADE,
    review_count INTEGER,
    sold_count INTEGER,
    rating NUMERIC,
    sales_score NUMERIC,
    captured_at TIMESTAMPTZ DEFAULT now()
);
CREATE TABLE IF NOT EXISTS my_products (
    my_product_id SERIAL PRIMARY KEY,
    product_name TEXT NOT NULL,
    category TEXT,
    features TEXT,
    sizes TEXT,
    colors TEXT,
    accessories TEXT,
    price NUMERIC,
    created_at TIMESTAMPTZ DEFAULT now()
);
"""

ALTER_SQL = [
"ALTER TABLE competitors ADD COLUMN IF NOT EXISTS notes TEXT",
"ALTER TABLE competitors ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ DEFAULT now()",
"ALTER TABLE products ADD COLUMN IF NOT EXISTS category_id INTEGER REFERENCES competitor_categories(category_id)",
"ALTER TABLE products ADD COLUMN IF NOT EXISTS sku TEXT",
"ALTER TABLE products ADD COLUMN IF NOT EXISTS images TEXT",
"ALTER TABLE products ADD COLUMN IF NOT EXISTS variations TEXT",
"ALTER TABLE products ADD COLUMN IF NOT EXISTS sale_price NUMERIC",
"ALTER TABLE products ADD COLUMN IF NOT EXISTS rating_count INTEGER DEFAULT 0",
"ALTER TABLE products ADD COLUMN IF NOT EXISTS bestseller_badge BOOLEAN DEFAULT FALSE",
"ALTER TABLE products ADD COLUMN IF NOT EXISTS trending_badge BOOLEAN DEFAULT FALSE",
"ALTER TABLE products ADD COLUMN IF NOT EXISTS new_arrival_badge BOOLEAN DEFAULT FALSE",
"ALTER TABLE products ADD COLUMN IF NOT EXISTS trend_score NUMERIC DEFAULT 0",
"ALTER TABLE products ADD COLUMN IF NOT EXISTS status TEXT DEFAULT 'active'",
"ALTER TABLE reviews ADD COLUMN IF NOT EXISTS keywords TEXT",
"ALTER TABLE price_history ADD COLUMN IF NOT EXISTS sale_price NUMERIC",
"ALTER TABLE price_history ADD COLUMN IF NOT EXISTS discount_percent NUMERIC"
]

def init_db():
    with get_engine().begin() as conn:
        for stmt in SCHEMA_SQL.split(';'):
            if stmt.strip(): conn.execute(text(stmt))
        for stmt in ALTER_SQL:
            conn.execute(text(stmt))

def load_df(sql, params=None):
    return pd.read_sql_query(text(sql), get_engine(), params=params or {})

def clean_text(s):
    return re.sub(r"\s+", " ", (s or "")).strip()

def parse_price(v):
    if v is None: return None
    m = re.search(r"(?:USD|US\$|\$|EGP|GBP|EUR)?\s*([0-9]{1,3}(?:,[0-9]{3})*(?:\.\d{1,2})?|[0-9]+(?:\.\d{1,2})?)", str(v))
    return float(m.group(1).replace(',', '')) if m else None

def parse_int_signal(txt, words):
    txt = (txt or '').lower()
    word = '|'.join(words)
    for p in [rf"([0-9][0-9,\.]*\s*[km]?)\s*(?:\+)?\s*(?:{word})", rf"(?:{word})\s*([0-9][0-9,\.]*\s*[km]?)"]:
        m = re.search(p, txt)
        if m:
            val = m.group(1).replace(',', '').strip()
            mult = 1
            if val.endswith('k'): mult, val = 1000, val[:-1]
            if val.endswith('m'): mult, val = 1000000, val[:-1]
            try: return int(float(val) * mult)
            except Exception: pass
    return 0

def fetch_html(url):
    r = requests.get(url, headers=HEADERS, timeout=25)
    r.raise_for_status()
    return r.text

def upsert_competitor(name, base_url, notes=None):
    if not base_url.startswith('http'):
        base_url = 'https://' + base_url.strip('/')
    with get_engine().begin() as conn:
        row = conn.execute(text("""
            INSERT INTO competitors(name, base_url, notes, updated_at)
            VALUES (:name, :base_url, :notes, now())
            ON CONFLICT(base_url) DO UPDATE SET name=EXCLUDED.name, notes=COALESCE(EXCLUDED.notes, competitors.notes), updated_at=now()
            RETURNING competitor_id
        """), {"name": name, "base_url": base_url, "notes": notes}).fetchone()
        return row[0]

def upsert_category(competitor_id, category_name, category_url):
    with get_engine().begin() as conn:
        row = conn.execute(text("""
            INSERT INTO competitor_categories(competitor_id, category_name, category_url)
            VALUES(:cid,:name,:url)
            ON CONFLICT(competitor_id, category_url) DO UPDATE SET category_name=EXCLUDED.category_name
            RETURNING category_id
        """), {"cid": competitor_id, "name": category_name or "Category", "url": category_url}).fetchone()
        return row[0]

def save_run(competitor_id, category_id, source_url, run_type, status, message=""):
    with get_engine().begin() as conn:
        conn.execute(text("""INSERT INTO scrape_runs(competitor_id, category_id, source_url, run_type, status, message)
            VALUES(:cid,:cat,:url,:rt,:st,:msg)"""), {"cid": competitor_id, "cat": category_id, "url": source_url, "rt": run_type, "st": status, "msg": message})

def discover_categories(base_url, max_categories=100):
    html = fetch_html(base_url)
    soup = BeautifulSoup(html, "lxml")
    categories = []
    keywords = r"collection|category|categories|shop|women|men|dress|dresses|tops|bottom|shoes|bags|accessor|beauty|sale|new"
    for a in soup.select('a[href]'):
        href = a.get('href')
        full = urljoin(base_url, href).split('#')[0]
        parsed = urlparse(full)
        if parsed.netloc != urlparse(base_url).netloc: continue
        textv = clean_text(a.get_text(' '))
        path = parsed.path.lower()
        if len(textv) >= 2 and re.search(keywords, path + ' ' + textv.lower()):
            categories.append((textv[:120], full))
    seen, out = set(), []
    for name, url in categories:
        if url not in seen:
            seen.add(url); out.append({"category_name": name, "category_url": url})
        if len(out) >= max_categories: break
    return out

def extract_pagination_urls(category_url, html, max_pages=3):
    soup = BeautifulSoup(html, 'lxml')
    urls = [category_url]
    for a in soup.select('a[href]'):
        textv = clean_text(a.get_text(' ')).lower()
        href = a.get('href')
        full = urljoin(category_url, href).split('#')[0]
        if urlparse(full).netloc == urlparse(category_url).netloc and (textv in ['next','>', '›'] or re.search(r"page=|/page/", full)):
            urls.append(full)
    seen, out = set(), []
    for u in urls:
        if u not in seen:
            seen.add(u); out.append(u)
        if len(out) >= max_pages: break
    return out

def extract_product_links(category_url, html, max_products=50):
    soup = BeautifulSoup(html, "lxml")
    links = []
    for a in soup.select("a[href]"):
        href = a.get("href")
        full = urljoin(category_url, href).split('#')[0]
        txt = clean_text(a.get_text(" "))
        path = urlparse(full).path.lower()
        if any(k in path for k in ["product", "products", "item", "/p/"]) or re.search(r"/dp/|/itm/", path):
            links.append((full, txt))
    seen, result = set(), []
    for url, txt in links:
        if url not in seen:
            seen.add(url); result.append({"url": url, "anchor_text": txt})
        if len(result) >= max_products: break
    return result

def jsonld_products(soup):
    results = []
    for script in soup.select('script[type="application/ld+json"]'):
        try: data = json.loads(script.string or '{}')
        except Exception: continue
        stack = data if isinstance(data, list) else [data]
        while stack:
            item = stack.pop(0)
            if not isinstance(item, dict): continue
            if '@graph' in item and isinstance(item['@graph'], list): stack += item['@graph']
            t = item.get('@type')
            if t == 'Product' or (isinstance(t, list) and 'Product' in t): results.append(item)
    return results

def extract_images(soup, product_json):
    imgs = []
    image = product_json.get('image') if isinstance(product_json, dict) else None
    if isinstance(image, list): imgs += image
    elif image: imgs.append(image)
    for img in soup.select('img[src]')[:20]:
        src = img.get('src') or img.get('data-src')
        if src and src not in imgs: imgs.append(src)
    return imgs[:8]

def extract_variations(page_text):
    sizes = sorted(set(re.findall(r"\b(?:XS|S|M|L|XL|XXL|2XL|3XL|[0-9]{1,2})\b", page_text)))[:20]
    colors = sorted(set(re.findall(r"\b(?:black|white|red|blue|green|pink|beige|brown|gray|grey|purple|yellow|orange|gold|silver|navy)\b", page_text, re.I)))[:20]
    return json.dumps({"sizes": sizes, "colors": colors})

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
    sku = clean_text(p.get('sku') or p.get('mpn') or '') if isinstance(p, dict) else ''
    brand = p.get('brand') if isinstance(p, dict) else None
    if isinstance(brand, dict): brand = brand.get('name')
    current_price = parse_price(offers.get('price') if isinstance(offers, dict) else None) or parse_price(page_text[:6000])
    original_price = None
    prices = [parse_price(x.get_text(' ')) for x in soup.select('[class*=price], [class*=compare], [class*=was], [class*=regular]')]
    prices = [x for x in prices if x]
    if prices:
        current_price = min(prices) if current_price is None else current_price
        original_price = max(prices) if max(prices) > (current_price or 0) else None
    sale_price = current_price if original_price and current_price and current_price < original_price else None
    discount_percent = round((original_price-current_price)/original_price*100, 2) if original_price and current_price else None
    try: rating = float(agg.get('ratingValue')) if agg else None
    except Exception: rating = None
    try: review_count = int(float(str(agg.get('reviewCount', 0)).replace(',', ''))) if agg else 0
    except Exception: review_count = 0
    rating_count = parse_int_signal(page_text, ['ratings','rating'])
    if not review_count: review_count = parse_int_signal(page_text, ['reviews','review'])
    sold_count = parse_int_signal(page_text, ['sold','bought','purchased','orders'])
    low = page_text.lower()
    bestseller = bool(re.search(r"best\s*seller|bestseller", low))
    trending = bool(re.search(r"trending|popular|hot", low))
    newarrival = bool(re.search(r"new arrival|new in|just arrived", low))
    badges = ', '.join([b for b, ok in [('Bestseller', bestseller), ('Trending', trending), ('New Arrival', newarrival)] if ok])
    images = extract_images(soup, p)
    availability = clean_text(str(offers.get('availability', ''))).split('/')[-1] if isinstance(offers, dict) else ''
    return score_product({
        "product_url": product_url, "product_name": name[:500], "sku": sku or None, "brand": brand,
        "category": category, "image_url": images[0] if images else None, "images": json.dumps(images),
        "variations": extract_variations(page_text), "availability": availability, "current_price": current_price,
        "sale_price": sale_price, "original_price": original_price, "discount_percent": discount_percent,
        "currency": "USD", "rating": rating, "rating_count": rating_count, "review_count": review_count,
        "sold_count": sold_count, "bestseller_badge": bestseller, "trending_badge": trending,
        "new_arrival_badge": newarrival, "badges": badges
    })

def score_product(d):
    review = d.get('review_count') or 0
    sold = d.get('sold_count') or 0
    rating = d.get('rating') or 0
    badge_bonus = (15 if d.get('bestseller_badge') else 0) + (10 if d.get('trending_badge') else 0) + (5 if d.get('new_arrival_badge') else 0)
    sales_score = min(100, math.log1p(review)*11 + math.log1p(sold)*13 + rating*7 + badge_bonus)
    price = d.get('current_price') or 0
    price_fit = 15 if 10 <= price <= 100 else 5 if price else 8
    opportunity = min(100, sales_score*0.55 + (5-rating)*8 + price_fit + (10 if review >= 50 and rating and rating < 4.2 else 0))
    trend_score = min(100, (d.get('sold_count') or 0)/10 + (d.get('review_count') or 0)/20 + badge_bonus)
    d['sales_score'] = round(sales_score, 2); d['opportunity_score'] = round(opportunity, 2); d['trend_score'] = round(trend_score, 2)
    return d

def save_product(competitor_id, category_id, d):
    keys = ["competitor_id","category_id","product_url","product_name","sku","brand","category","image_url","images","variations","availability","current_price","sale_price","original_price","discount_percent","currency","rating","rating_count","review_count","sold_count","bestseller_badge","trending_badge","new_arrival_badge","badges","sales_score","opportunity_score","trend_score"]
    vals = {**d, "competitor_id": competitor_id, "category_id": category_id}
    with get_engine().begin() as conn:
        row = conn.execute(text("""
            INSERT INTO products(competitor_id, category_id, product_url, product_name, sku, brand, category, image_url, images, variations, availability,
                current_price, sale_price, original_price, discount_percent, currency, rating, rating_count, review_count, sold_count,
                bestseller_badge, trending_badge, new_arrival_badge, badges, sales_score, opportunity_score, trend_score, last_seen_at)
            VALUES(:competitor_id,:category_id,:product_url,:product_name,:sku,:brand,:category,:image_url,:images,:variations,:availability,
                :current_price,:sale_price,:original_price,:discount_percent,:currency,:rating,:rating_count,:review_count,:sold_count,
                :bestseller_badge,:trending_badge,:new_arrival_badge,:badges,:sales_score,:opportunity_score,:trend_score,now())
            ON CONFLICT(product_url) DO UPDATE SET competitor_id=EXCLUDED.competitor_id, category_id=EXCLUDED.category_id,
                product_name=EXCLUDED.product_name, sku=EXCLUDED.sku, brand=EXCLUDED.brand, category=EXCLUDED.category, image_url=EXCLUDED.image_url,
                images=EXCLUDED.images, variations=EXCLUDED.variations, availability=EXCLUDED.availability, current_price=EXCLUDED.current_price,
                sale_price=EXCLUDED.sale_price, original_price=EXCLUDED.original_price, discount_percent=EXCLUDED.discount_percent,
                rating=EXCLUDED.rating, rating_count=EXCLUDED.rating_count, review_count=EXCLUDED.review_count, sold_count=EXCLUDED.sold_count,
                bestseller_badge=EXCLUDED.bestseller_badge, trending_badge=EXCLUDED.trending_badge, new_arrival_badge=EXCLUDED.new_arrival_badge,
                badges=EXCLUDED.badges, sales_score=EXCLUDED.sales_score, opportunity_score=EXCLUDED.opportunity_score, trend_score=EXCLUDED.trend_score,
                last_seen_at=now()
            RETURNING product_id
        """), {k: vals.get(k) for k in keys}).fetchone()
        pid = row[0]
        conn.execute(text("INSERT INTO price_history(product_id, price, sale_price, original_price, discount_percent) VALUES(:pid,:p,:sp,:op,:dp)"), {"pid": pid, "p": d.get('current_price'), "sp": d.get('sale_price'), "op": d.get('original_price'), "dp": d.get('discount_percent')})
        conn.execute(text("INSERT INTO product_snapshots(product_id, review_count, sold_count, rating, sales_score) VALUES(:pid,:r,:s,:rt,:ss)"), {"pid": pid, "r": d.get('review_count'), "s": d.get('sold_count'), "rt": d.get('rating'), "ss": d.get('sales_score')})
        return pid

analyzer = SentimentIntensityAnalyzer()
STOP = set('the and for with from this that are was were you your very but not have has had its into they them our product item'.split())
def keywords(textv):
    words = [w.lower() for w in re.findall(r"[A-Za-z]{4,}", textv)]
    return ','.join([w for w in words if w not in STOP][:20])

def analyze_sentiment(review_text):
    v = analyzer.polarity_scores(review_text)['compound']; tb = TextBlob(review_text).sentiment.polarity
    score = (v + tb) / 2
    sentiment = "Positive" if score >= 0.08 else "Negative" if score <= -0.08 else "Neutral"
    confidence = min(99, round(abs(score) * 100 + 50, 2))
    tags = {
        "quality":"cheap|broken|poor quality|bad material|defect|ripped|scratch|damaged",
        "shipping":"late|delay|slow shipping|lost|arrived|delivery",
        "size":"small|large|size|fit|tight|loose",
        "color":"color|colour|shade|different",
        "price":"expensive|price|worth|overpriced",
        "service":"refund|support|response|customer service|return"
    }
    complaints = [tag for tag, pat in tags.items() if re.search(pat, review_text, re.I)]
    return sentiment, round(score, 4), confidence, ','.join(complaints), keywords(review_text)

def extract_reviews(product_url, selector=None, max_reviews=200):
    html = fetch_html(product_url); soup = BeautifulSoup(html, 'lxml')
    candidates = []
    if selector: candidates.extend([clean_text(x.get_text(' ')) for x in soup.select(selector)])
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
            sentiment, score, conf, complaints, kws = analyze_sentiment(r)
            h = hashlib.sha256((str(product_id)+r).encode()).hexdigest()
            res = conn.execute(text("""
                INSERT INTO reviews(product_id, review_hash, review_text, sentiment, sentiment_score, confidence, complaint_tags, keywords)
                VALUES(:pid,:h,:txt,:sent,:score,:conf,:tags,:kws)
                ON CONFLICT(review_hash) DO NOTHING
            """), {"pid": product_id, "h": h, "txt": r, "sent": sentiment, "score": score, "conf": conf, "tags": complaints, "kws": kws})
            count += res.rowcount or 0
    return count

def excel_safe(df):
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = pd.to_datetime(out[col], errors='coerce').dt.tz_localize(None)
        elif out[col].dtype == 'object':
            out[col] = out[col].apply(lambda x: x.replace(tzinfo=None) if hasattr(x, 'tzinfo') and x.tzinfo else x)
    return out

def top_terms(series):
    bag = []
    for x in series.dropna().astype(str): bag += [w for w in x.split(',') if w]
    return pd.Series(bag).value_counts().head(30).reset_index().rename(columns={'index':'keyword', 0:'count'})

st.title("📊 Competitor Intelligence AI with PostgreSQL")
st.caption("Saved competitors, saved categories, product scraping, high-sales detection, sentiment, complaints, gaps, trends, and price intelligence.")

with st.sidebar:
    st.header("Database")
    st.code(DATABASE_URL.split('@')[-1] if '@' in DATABASE_URL else DATABASE_URL, language=None)
    if st.button("Initialize / Update PostgreSQL Schema"):
        try: init_db(); st.success("PostgreSQL schema is ready.")
        except Exception as e: st.error(str(e))
    page = st.radio("Module", ["Dashboard", "Competitors & Categories", "Website Discovery", "Find High-Sales Products", "Analyze Product Reviews", "Product Opportunity Finder", "Product Gap Analysis", "Keyword & Complaint Intelligence", "Trend Detection", "Price Intelligence", "Exports"])

try:
    init_db()
except Exception as e:
    st.error("Cannot connect to PostgreSQL. Start PostgreSQL or update DATABASE_URL.")
    st.exception(e); st.stop()

if page == "Dashboard":
    st.subheader("Executive Overview")
    products = load_df("SELECT * FROM products ORDER BY last_seen_at DESC")
    reviews = load_df("SELECT * FROM reviews ORDER BY created_at DESC")
    competitors = load_df("SELECT * FROM competitors")
    categories = load_df("SELECT * FROM competitor_categories")
    market_health = 0
    if len(products):
        market_health = round(min(100, (products['rating'].fillna(0).mean()*15) + (products['sales_score'].fillna(0).mean()*0.25) + (len(products)/10)), 2)
    a,b,c,d,e = st.columns(5)
    a.metric("Total Products Analyzed", len(products)); b.metric("Total Competitors", len(competitors)); c.metric("Total Reviews Collected", len(reviews))
    d.metric("Average Product Rating", round(products['rating'].dropna().mean(),2) if len(products) and products['rating'].notna().any() else 0)
    e.metric("Market Health Score", market_health)
    if len(products):
        c1,c2 = st.columns(2)
        with c1:
            st.markdown("### Top Trending Products")
            st.dataframe(products.sort_values('trend_score', ascending=False)[['product_name','category','trend_score','sales_score','product_url']].head(10), use_container_width=True)
            st.markdown("### Best Opportunity Products")
            st.dataframe(products.sort_values('opportunity_score', ascending=False)[['product_name','category','opportunity_score','rating','review_count','product_url']].head(10), use_container_width=True)
        with c2:
            st.markdown("### Top Declining Products")
            declining = products[(products['rating'].fillna(5) < 4.0) | (products['opportunity_score'].fillna(0) > 60)].sort_values(['rating','sales_score'], ascending=[True, False])
            st.dataframe(declining[['product_name','category','rating','review_count','sales_score','product_url']].head(10), use_container_width=True)
            st.plotly_chart(px.bar(products.sort_values('sales_score', ascending=False).head(20), x='product_name', y='sales_score', title='High-Sales Signal Ranking'), use_container_width=True)
    if len(reviews): st.plotly_chart(px.pie(reviews, names='sentiment', title='Review Sentiment Distribution'), use_container_width=True)

elif page == "Competitors & Categories":
    st.subheader("Saved Competitors and Categories")
    c1,c2,c3 = st.columns([1,2,2])
    name = c1.text_input("Competitor Name")
    base = c2.text_input("Competitor Base URL", placeholder="https://example.com")
    notes = c3.text_input("Notes")
    if st.button("Save Competitor", type="primary") and name and base:
        upsert_competitor(name, base, notes); st.success("Competitor saved.")
    competitors = load_df("SELECT * FROM competitors ORDER BY name")
    st.dataframe(competitors, use_container_width=True)
    if len(competitors):
        comp_map = {f"{r.name} | {r.base_url}": int(r.competitor_id) for r in competitors.itertuples()}
        selected = st.selectbox("Select competitor to add category", list(comp_map.keys()))
        cat_name = st.text_input("Category Name", "Dresses")
        cat_url = st.text_input("Category URL")
        if st.button("Save Category") and cat_url:
            upsert_category(comp_map[selected], cat_name, cat_url); st.success("Category saved.")
    st.markdown("### Categories")
    st.dataframe(load_df("""SELECT c.name competitor, cc.category_name, cc.category_url, cc.created_at FROM competitor_categories cc JOIN competitors c ON c.competitor_id=cc.competitor_id ORDER BY c.name, cc.category_name"""), use_container_width=True)

elif page == "Website Discovery":
    st.subheader("Website Discovery: Crawl Category Structure")
    comp_name = st.text_input("Competitor Name", "Competitor")
    base_url = st.text_input("Competitor Website URL", placeholder="https://example.com")
    max_categories = st.slider("Max categories to discover", 10, 200, 80)
    if st.button("Discover and Save Categories", type="primary") and base_url:
        cid = upsert_competitor(comp_name, base_url)
        with st.spinner("Discovering categories..."):
            cats = discover_categories(base_url, max_categories)
            for c in cats: upsert_category(cid, c['category_name'], c['category_url'])
            save_run(cid, None, base_url, "category_discovery", "success", f"{len(cats)} categories discovered")
        st.success(f"Saved {len(cats)} categories")
        st.dataframe(pd.DataFrame(cats), use_container_width=True)

elif page == "Find High-Sales Products":
    st.subheader("Find High-Sales Products from Competitor Category URL")
    competitors = load_df("SELECT * FROM competitors ORDER BY name")
    comp_name = st.text_input("Competitor Name", "Competitor")
    category = st.text_input("Category", "Dresses")
    url = st.text_input("Competitor category/listing URL")
    max_pages = st.slider("Max pages to crawl", 1, 10, 3)
    max_products = st.slider("Max products to scan", 5, 200, 30)
    if st.button("Scrape Category and Score Products", type="primary") and url:
        cid = upsert_competitor(comp_name, f"{urlparse(url).scheme}://{urlparse(url).netloc}")
        cat_id = upsert_category(cid, category, url)
        with st.spinner("Crawling pagination and product pages..."):
            try:
                first = fetch_html(url); pages = extract_pagination_urls(url, first, max_pages)
                links = []
                for purl in pages: links += extract_product_links(purl, fetch_html(purl), max_products)
                seen = set(); links = [x for x in links if not (x['url'] in seen or seen.add(x['url']))][:max_products]
                rows=[]
                for l in links:
                    try:
                        prod = extract_product(l['url'], category); save_product(cid, cat_id, prod); rows.append(prod)
                    except Exception as inner:
                        rows.append({"product_url": l['url'], "product_name": l.get('anchor_text'), "error": str(inner)})
                save_run(cid, cat_id, url, "category_products", "success", f"{len(rows)} products processed")
                st.success(f"Processed {len(rows)} products")
                df = pd.DataFrame(rows)
                if 'sales_score' in df: df = df.sort_values('sales_score', ascending=False)
                st.dataframe(df, use_container_width=True)
            except Exception as e:
                save_run(cid, cat_id, url, "category_products", "failed", str(e)); st.error(str(e))

elif page == "Analyze Product Reviews":
    st.subheader("Scrape Reviews and Run AI Sentiment")
    comp_name = st.text_input("Competitor Name", "Competitor")
    product_url = st.text_input("Product review page URL")
    selector = st.text_input("Optional review CSS selector", placeholder=".review-text")
    if st.button("Scrape Reviews", type="primary") and product_url:
        cid = upsert_competitor(comp_name, f"{urlparse(product_url).scheme}://{urlparse(product_url).netloc}")
        cat_id = upsert_category(cid, "Review Analysis", product_url)
        prod = extract_product(product_url, "Review Analysis")
        pid = save_product(cid, cat_id, prod)
        reviews = extract_reviews(product_url, selector or None)
        inserted = save_reviews(pid, reviews)
        save_run(cid, cat_id, product_url, "reviews", "success", f"{inserted} new reviews")
        st.success(f"Collected {len(reviews)} reviews, inserted {inserted} new reviews")
        st.dataframe(load_df("SELECT review_text, sentiment, sentiment_score, confidence, complaint_tags, keywords FROM reviews WHERE product_id=:pid ORDER BY review_id DESC", {"pid": pid}), use_container_width=True)

elif page == "Product Opportunity Finder":
    st.subheader("Product Opportunity Finder")
    df = load_df("""SELECT c.name competitor, p.product_name, p.category, p.current_price, p.rating, p.review_count, p.sold_count, p.badges, p.sales_score, p.opportunity_score, p.product_url FROM products p LEFT JOIN competitors c ON p.competitor_id=c.competitor_id ORDER BY p.opportunity_score DESC""")
    st.info("Opportunity Score favors high demand, weak competitor satisfaction, useful price range, and review volume.")
    st.dataframe(df, use_container_width=True)

elif page == "Product Gap Analysis":
    st.subheader("Compare Your Products Against Competitors")
    with st.expander("Add your product for comparison"):
        n = st.text_input("My Product Name")
        cat = st.text_input("My Category")
        features = st.text_input("Features", placeholder="soft fabric, zipper, pockets")
        sizes = st.text_input("Sizes", placeholder="S,M,L,XL")
        colors = st.text_input("Colors", placeholder="black,red,blue")
        accessories = st.text_input("Accessories", placeholder="belt,scarf")
        price = st.number_input("Price", min_value=0.0, value=0.0)
        if st.button("Save My Product") and n:
            with get_engine().begin() as conn:
                conn.execute(text("INSERT INTO my_products(product_name, category, features, sizes, colors, accessories, price) VALUES(:n,:c,:f,:s,:co,:a,:p)"), {"n":n,"c":cat,"f":features,"s":sizes,"co":colors,"a":accessories,"p":price})
            st.success("Saved.")
    comp_cats = set(load_df("SELECT DISTINCT lower(category) category FROM products WHERE category IS NOT NULL")['category'].dropna())
    my = load_df("SELECT * FROM my_products ORDER BY created_at DESC")
    my_cats = set(my['category'].dropna().str.lower()) if len(my) else set()
    missing_categories = sorted([x for x in comp_cats if x not in my_cats])
    st.metric("Missing Categories", len(missing_categories))
    st.write(missing_categories[:100])
    products = load_df("SELECT product_name, category, variations, badges, product_url FROM products ORDER BY sales_score DESC LIMIT 100")
    st.markdown("### Competitor Features, Sizes, Colors, Accessories Signals")
    st.dataframe(products, use_container_width=True)

elif page == "Keyword & Complaint Intelligence":
    st.subheader("AI Complaint Detection, Top Keywords, Negative Keywords")
    reviews = load_df("SELECT * FROM reviews")
    if len(reviews):
        complaints = reviews.assign(complaint_tags=reviews['complaint_tags'].fillna('').str.split(',')).explode('complaint_tags')
        complaints = complaints[complaints['complaint_tags']!='']
        if len(complaints): st.plotly_chart(px.bar(complaints['complaint_tags'].value_counts().reset_index(), x='complaint_tags', y='count', title='Complaint Frequency'), use_container_width=True)
        st.markdown("### Top Keywords")
        st.dataframe(top_terms(reviews['keywords']), use_container_width=True)
        st.markdown("### Negative Keywords")
        st.dataframe(top_terms(reviews[reviews['sentiment']=='Negative']['keywords']), use_container_width=True)
        st.dataframe(reviews[['review_text','sentiment','complaint_tags','keywords']], use_container_width=True)
    else: st.info("No reviews yet. Use Analyze Product Reviews first.")

elif page == "Trend Detection":
    st.subheader("Rising and Falling Products")
    df = load_df("""SELECT p.product_name, p.category, p.rating, p.review_count, p.sold_count, p.sales_score, p.trend_score, p.product_url FROM products p ORDER BY p.trend_score DESC""")
    if len(df):
        st.markdown("### Rising Products")
        st.dataframe(df.head(20), use_container_width=True)
        st.markdown("### Falling Products")
        falling = df[(df['rating'].fillna(5)<4.0) & (df['review_count'].fillna(0)>20)].sort_values(['rating','review_count'], ascending=[True, False])
        st.dataframe(falling.head(20), use_container_width=True)
        st.plotly_chart(px.scatter(df, x='review_count', y='rating', size='sales_score', hover_name='product_name', title='Demand vs Rating'), use_container_width=True)
    else: st.info("No products yet.")

elif page == "Price Intelligence":
    st.subheader("Price Intelligence")
    df = load_df("""SELECT c.name competitor, p.product_name, p.category, p.current_price, p.sale_price, p.original_price, p.discount_percent, p.currency, p.rating, p.review_count, p.sales_score, p.product_url FROM products p LEFT JOIN competitors c ON p.competitor_id=c.competitor_id ORDER BY p.current_price NULLS LAST""")
    if len(df):
        st.plotly_chart(px.histogram(df.dropna(subset=['current_price']), x='current_price', nbins=30, title='Competitor Price Distribution'), use_container_width=True)
        st.dataframe(df, use_container_width=True)
    else: st.info("No product prices yet.")

elif page == "Exports":
    st.subheader("Export Data")
    tables = {
        'Competitors': load_df("SELECT * FROM competitors"),
        'Categories': load_df("SELECT * FROM competitor_categories"),
        'Products': load_df("SELECT * FROM products ORDER BY opportunity_score DESC"),
        'Reviews': load_df("SELECT * FROM reviews ORDER BY created_at DESC"),
        'PriceHistory': load_df("SELECT * FROM price_history ORDER BY captured_at DESC"),
        'ScrapeRuns': load_df("SELECT * FROM scrape_runs ORDER BY created_at DESC")
    }
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        for name, df in tables.items(): excel_safe(df).to_excel(writer, sheet_name=name, index=False)
    st.download_button("Download Excel Report", output.getvalue(), "competitor_intelligence_report.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.download_button("Download Products CSV", tables['Products'].to_csv(index=False), "products.csv", "text/csv")
