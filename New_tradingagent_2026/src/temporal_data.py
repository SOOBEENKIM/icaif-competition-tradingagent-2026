"""대회 시각 경계와 공개 자료 조회에 공통으로 쓰는 순수 함수."""
import hashlib
import html
import json
import re
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

UTC = timezone.utc


def utc_time(value, naive_is_utc=False):
    if value is None or value == "":
        return None
    value = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if value.tzinfo is None:
        if not naive_is_utc:
            raise ValueError("시간대가 없는 시각")
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def epoch(value):
    return int(utc_time(value).timestamp())


def canonical_url(url):
    parts = urlsplit(url or "")
    query = [(k, v) for k, v in parse_qsl(parts.query) if not k.lower().startswith("utm_") and k.lower() not in {"guccounter", "guce_referrer", "guce_referrer_sig"}]
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip("/"), urlencode(sorted(query)), ""))


def day_upper_bound(*dates):
    """시간대가 불명인 날짜는 가장 늦은 UTC-12 일말보다도 늦게 둡니다.

    실제 발행 시각으로 주장하지 않는 연구용 보수적 경계입니다.
    """
    values = [datetime.strptime(str(d)[:10], "%Y-%m-%d") for d in dates if d]
    if not values:
        return None
    return (max(values) + timedelta(days=2)).replace(tzinfo=UTC)


def archived_availability(published, captured, modified=None):
    """자료 저자가 UTC로 명시한 발행·수집 시각을 대조합니다."""
    pub = utc_time(published, naive_is_utc=True)
    seen = utc_time(captured)
    mod = utc_time(modified, naive_is_utc=True)
    if not pub or not seen or pub > seen or (mod and mod > seen):
        raise ValueError("발행·수정 시각과 과거 수집 시각의 모순")
    return seen + timedelta(seconds=60)


def make_matcher(aliases):
    return re.compile(r"(?<!\w)(?:" + "|".join("(?P<" + ticker + ">" + "|".join(re.escape(x) for x in names) + ")" for ticker, names in aliases.items()) + r")(?!\w)", re.I)


def company_matches(text, matcher):
    text = html.unescape(text or "")
    found = {m.lastgroup for m in matcher.finditer(text)}
    lower = text.lower()
    if "AAPL" in found and re.search(r"apple (?:pie|cider|juice|orchard|crumble|sauce|picking)", lower) and not re.search(r"iphone|ipad|macbook|aapl|apple inc|tim cook", lower):
        found.remove("AAPL")
    if "AMZN" in found and re.search(r"amazon (?:rainforest|river|jungle|basin)", lower) and not re.search(r"aws|bezos|amzn|amazon.com|e-commerce|retail", lower):
        found.remove("AMZN")
    return found


def content_id(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()
