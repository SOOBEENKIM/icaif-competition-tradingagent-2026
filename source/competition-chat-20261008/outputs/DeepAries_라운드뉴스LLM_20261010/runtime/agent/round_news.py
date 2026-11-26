"""Public headline collection with explicit publication/observation clocks.

Historical RSS results are proxies, never certified historical headline versions.
Live use requires receipt before the decision. No outcome-dependent selection.
"""
import datetime as dt
import email.utils
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urlencode, urlparse

import httpx

UTC = dt.timezone.utc
ALIASES = [
    ['Apple', 'AAPL'], ['Microsoft', 'MSFT'], ['Nvidia', 'NVDA'], ['Intel', 'INTC'],
    ['Salesforce', 'CRM'], ['JPMorgan', 'JPM'], ['Bank of America', 'BAC'],
    ['Goldman Sachs', 'GS'], ['Visa', 'V'], ['PayPal', 'PYPL'], ['Eli Lilly', 'Lilly', 'LLY'],
    ['Johnson & Johnson', 'JNJ'], ['UnitedHealth', 'UNH'], ['Pfizer', 'PFE'],
    ['Thermo Fisher', 'TMO'], ['Amazon', 'AMZN'], ['Tesla', 'TSLA'], ['Walmart', 'WMT'],
    ['Nike', 'NKE'], ['Coca-Cola', 'KO'], ['Caterpillar', 'CAT'], ['GE Aerospace', 'GE'],
    ['Boeing', 'BA'], ['Exxon', 'ExxonMobil', 'XOM'], ['Chevron', 'CVX'],
    ['Alphabet', 'Google', 'GOOGL'], ['Meta', 'META'], ['Disney', 'DIS'],
    ['AT&T', 'T'], ['NextEra', 'NEE'],
]
SECTORS = ['technology'] * 5 + ['financials'] * 5 + ['healthcare'] * 5 + [
    'consumer_discretionary', 'consumer_discretionary', 'consumer_staples',
    'consumer_discretionary', 'consumer_staples', 'industrials', 'industrials',
    'industrials', 'energy', 'energy', 'communication', 'communication',
    'communication', 'communication', 'utilities',
]


def stamp(value):
    value = dt.datetime.fromisoformat(value.replace('Z', '+00:00'))
    if value.tzinfo is None:
        raise ValueError('Naive news timestamp')
    return value.astimezone(UTC)


def anonymize(text):
    # Long names first. Single-letter tickers are never matched as words.
    replacements = sorted([(name, i) for i, names in enumerate(ALIASES) for name in names if len(name) > 2], key=lambda x: -len(x[0]))
    for name, i in replacements:
        text = re.sub(r'(?<!\w)' + re.escape(name) + r'(?!\w)', 'ASSET_' + str(i), text, flags=re.I)
    text = re.sub(r'\b20\d{2}[-/]\d{1,2}[-/]\d{1,2}\b', '[date]', text)
    return ' '.join(text.split())


def parse_rss(raw, received_at, query_id):
    received = stamp(received_at)
    records = []
    for item in ET.fromstring(raw).findall('./channel/item'):
        title, link, published = [item.findtext(k, '') for k in ('title', 'link', 'pubDate')]
        if not title or not link or not published:
            continue
        try:
            t = email.utils.parsedate_to_datetime(published)
            if t.tzinfo is None or t > received:
                continue
            t = t.astimezone(UTC)
        except (ValueError, TypeError):
            continue
        source = item.find('source')
        source_url = source.attrib.get('url', '') if source is not None else ''
        domain = urlparse(source_url).hostname
        if not domain or urlparse(link).scheme != 'https':
            continue
        # Headlines only; bounded short quotation, never downloaded article text.
        headline = ' '.join(title.split()[:25])
        identifier = hashlib.sha256((link + published + headline).encode()).hexdigest()[:20]
        asset_ids = [i for i, names in enumerate(ALIASES) if any(len(name) > 2 and re.search(r'(?<!\w)' + re.escape(name) + r'(?!\w)', headline, re.I) for name in names)]
        records.append(dict(id=identifier, headline=anonymize(headline), published_at_utc=t.isoformat(), received_at_utc=received.isoformat(),
                            source_domain=domain, source_url=source_url, url=link, asset_ids=asset_ids, query_id=query_id,
                            historical_version_verified=False, timestamp_basis='RSS publisher timestamp; current retrieval'))
    return records


def queries(day):
    d = dt.date.fromisoformat(day)
    window = ' after:' + (d - dt.timedelta(days=3)).isoformat() + ' before:' + (d + dt.timedelta(days=1)).isoformat()
    groups = [ALIASES[:10], ALIASES[10:20], ALIASES[20:]]
    result = [('stocks_' + str(i), '(' + ' OR '.join('"' + names[0] + '"' for names in group) + ')' + window) for i, group in enumerate(groups)]
    result.append(('macro', '("Wall Street" OR "Federal Reserve" OR "oil prices" OR inflation)' + window))
    return result


def collect(day, folder, transport=None):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    records = {}; errors = []
    with httpx.Client(timeout=15, follow_redirects=False, transport=transport) as client:
        for name, query in queries(day):
            path = folder / (day + '_' + name + '.json')
            if path.exists():
                saved = json.loads(path.read_text())
            else:
                try:
                    response = client.get('https://news.google.com/rss/search', params=dict(q=query, hl='en-US', gl='US', ceid='US:en'))
                    response.raise_for_status()
                    now = dt.datetime.now(UTC).isoformat()
                    rows = parse_rss(response.text, now, name)
                    saved = dict(records=rows, query=query, received_at_utc=now, http_status=response.status_code,
                                 feed_sha256=hashlib.sha256(response.content).hexdigest(), raw_feed_archived=False)
                    path.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + '\n')
                except (httpx.HTTPError, ValueError, ET.ParseError):
                    errors.append(name); continue
            for row in saved['records']:
                records[row['id']] = row
    return dict(records=sorted(records.values(), key=lambda x: (x['published_at_utc'], x['id'])), errors=errors,
                coverage='PUBLIC_HEADLINE_SAMPLE; not exhaustive company news')


def select(records, as_of, *, retrospective=False, limit=24):
    now = stamp(as_of); eligible = []
    for row in records:
        pub, received = stamp(row['published_at_utc']), stamp(row['received_at_utc'])
        if pub > now or pub < now - dt.timedelta(hours=72):
            continue
        if not retrospective and received > now:
            continue
        eligible.append(row)
    eligible.sort(key=lambda x: (x['published_at_utc'], x['id']), reverse=True)
    # Balance named-company evidence and macro news, without portfolio or outcomes.
    chosen = []; company_counts = {}; macro_count = 0; seen_text = set()
    for row in eligible:
        normalized = row['headline'].lower()
        if normalized in seen_text:
            continue
        ids = row['asset_ids']
        if ids and all(company_counts.get(i, 0) >= 2 for i in ids):
            continue
        if not ids and macro_count >= 6:
            continue
        chosen.append(dict(news_id='news_' + row['id'], headline=row['headline'], asset_ids=ids,
                           source_domain=row['source_domain'], age_minutes=round((now-stamp(row['published_at_utc'])).total_seconds()/60, 1),
                           timestamp_quality='retrospective_publication_proxy' if retrospective else 'received_before_decision',
                           evidence_depth='headline_only'))
        seen_text.add(normalized)
        if ids:
            for i in ids: company_counts[i] = company_counts.get(i, 0) + 1
        else: macro_count += 1
        if len(chosen) >= limit: break
    return chosen
