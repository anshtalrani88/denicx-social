import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
try:
    import streamlit as st
except ImportError:
    st = None
from dotenv import load_dotenv
import asyncio

try:
    asyncio.get_event_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())

try:
    from exa_py import Exa
except ImportError:
    Exa = None

from agno.agent import Agent


load_dotenv()

OUTPUTS_DIR = Path(__file__).parent / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)

SOURCE_LABELS = {
    "google": "Google (Serper)",
    "exa": "Exa",
    "newsapi": "NewsAPI",
    "reddit": "Reddit",
    "gdelt": "GDELT",
    "instagram": "Instagram",
}

CATEGORY_LABELS = {
    "brand_vision": "Brand vision and positioning",
    "target_audience": "Target audience and demographics",
    "services_products": "Services and products",
    "competitors": "Competitors",
    "trends": "Trends",
    "news": "News",
}


@dataclass
class BrandContext:
    brand_name: str
    vision: str
    services: List[str]
    products: List[str]
    region: str
    target_audience: str
    demographics: str
    perspective_keywords: List[str]


@dataclass
class QuerySpec:
    query: str
    category: str
    perspective: Optional[str]
    score: float


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    source: str
    category: str
    query: str
    published_at: Optional[str] = None


@dataclass
class TrendCard:
    topic_title: str
    trend_score: float
    category: str
    sample_results: List[SearchResult]
    recommended_pillars: List[str]


@dataclass
class TopicCluster:
    label: str
    keywords: List[str]
    items: List[TrendCard]


def safe_split(value: str) -> List[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def normalize_query(text: str) -> str:
    return " ".join(text.split())


def normalize_weights(weights: Dict[str, float]) -> Dict[str, float]:
    total = sum(max(weight, 0.0) for weight in weights.values())
    if total <= 0:
        return {key: 0.0 for key in weights}
    return {key: max(weight, 0.0) / total for key, weight in weights.items()}


def allocate_budget(weights: Dict[str, float], total: int) -> Dict[str, int]:
    normalized = normalize_weights(weights)
    allocations = {key: int(total * weight) for key, weight in normalized.items()}
    remainder = total - sum(allocations.values())
    for key in sorted(normalized, key=normalized.get, reverse=True):
        if remainder <= 0:
            break
        allocations[key] += 1
        remainder -= 1
    return allocations


def slugify(text: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in text.strip().lower())
    return "_".join(part for part in cleaned.split("_") if part) or "brand"


def canonicalize_url(url: str) -> str:
    if not url:
        return ""
    trimmed = url.strip()
    if not trimmed:
        return ""
    base = trimmed.split("#", 1)[0]
    base = base.split("?", 1)[0]
    return base.rstrip("/")


def tokenize(text: str) -> List[str]:
    cleaned = "".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in (text or ""))
    return [tok for tok in cleaned.split() if len(tok) >= 3]


def _bounded_levenshtein(a: str, b: str, max_distance: int = 2) -> int:
    a = (a or "").lower()
    b = (b or "").lower()
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if abs(len(a) - len(b)) > max_distance:
        return max_distance + 1

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        row_min = cur[0]
        for j, cb in enumerate(b, start=1):
            insert_cost = cur[j - 1] + 1
            delete_cost = prev[j] + 1
            subst_cost = prev[j - 1] + (0 if ca == cb else 1)
            v = min(insert_cost, delete_cost, subst_cost)
            cur.append(v)
            if v < row_min:
                row_min = v
        if row_min > max_distance:
            return max_distance + 1
        prev = cur
    return prev[-1]


def _extract_years(text: str) -> List[int]:
    if not text:
        return []
    years: List[int] = []
    for match in re.findall(r"\b(19\d{2}|20\d{2})\b", text):
        try:
            years.append(int(match))
        except Exception:
            continue
    return years


def _is_low_value_filetype(url: str) -> bool:
    u = (url or "").lower()
    return any(
        u.endswith(ext)
        for ext in (
            ".pdf",
            ".ppt",
            ".pptx",
            ".doc",
            ".docx",
            ".xls",
            ".xlsx",
            ".csv",
        )
    )


def _brand_mismatch_penalty(result: "SearchResult", context: BrandContext) -> float:
    brand = (context.brand_name or "").strip()
    if not brand:
        return 0.0
    brand_tokens = [t for t in tokenize(brand) if len(t) >= 4]
    if not brand_tokens:
        return 0.0

    text = " ".join([result.title or "", result.snippet or "", result.url or ""]).lower()
    hay_tokens = [t for t in tokenize(text) if len(t) >= 4]
    if not hay_tokens:
        return 0.0

    penalty = 0.0
    for bt in brand_tokens:
        for ht in hay_tokens:
            if ht == bt:
                continue
            # Near-lookalike brand tokens (e.g. dentix vs denicx) are a strong signal of wrong entity.
            if _bounded_levenshtein(bt, ht, max_distance=1) <= 1:
                penalty = min(penalty, -3.0)
    return penalty


def jaccard_similarity(left: List[str], right: List[str]) -> float:
    left_set = set(left)
    right_set = set(right)
    if not left_set and not right_set:
        return 1.0
    if not left_set or not right_set:
        return 0.0
    intersection = left_set.intersection(right_set)
    union = left_set.union(right_set)
    return len(intersection) / max(len(union), 1)


def recommend_pillars_for_text(text: str, pillars: List[str], max_pillars: int = 2) -> List[str]:
    if not pillars:
        return []
    tokens = tokenize(text)
    scored: List[Tuple[float, str]] = []
    for pillar in pillars:
        pillar_tokens = tokenize(pillar)
        # Jaccard + keyword boost for specialized content types
        base_similarity = jaccard_similarity(tokens, pillar_tokens)
        
        # Boost for semantic alignment with pillar types
        p_lower = pillar.lower()
        semantic_boost = 0.0
        if any(x in p_lower for x in ("case study", "roi", "proof")) and any(y in " ".join(tokens) for y in ("case study", "roi", "result", "success", "client")):
            semantic_boost += 0.3
        if any(x in p_lower for x in ("educational", "how to", "guide")) and any(y in " ".join(tokens) for y in ("how to", "guide", "tutorial", "learn", "steps")):
            semantic_boost += 0.3
        if any(x in p_lower for x in ("value", "benefit", "why")) and any(y in " ".join(tokens) for y in ("value", "benefit", "advantage", "why", "transform")):
            semantic_boost += 0.2

        scored.append((base_similarity + semantic_boost, pillar))
    
    scored.sort(key=lambda item: item[0], reverse=True)
    selected = [pillar for score, pillar in scored if score > 0.1][:max_pillars]
    if selected:
        return selected

    import hashlib

    raw = (text or "").strip().encode("utf-8", errors="ignore")
    if not raw:
        raw = "__empty__".encode("utf-8")
    idx = int(hashlib.md5(raw).hexdigest(), 16) % max(len(pillars), 1)
    chosen = [pillars[idx]]
    if max_pillars and max_pillars > 1 and len(pillars) > 1:
        chosen.append(pillars[(idx + 1) % len(pillars)])
    return chosen[: max(1, int(max_pillars or 1))]


def build_trend_cards(
    results: List[SearchResult],
    context: BrandContext,
    *,
    pillars: Optional[List[str]] = None,
    max_cards: int = 20,
    max_samples_per_card: int = 3,
) -> List[TrendCard]:
    pillars = pillars or []
    grouped = group_results(results)
    cards: List[TrendCard] = []
    for category, items in grouped.items():
        ranked = dedupe_and_rank_results(items, context)
        for result in ranked[:max_cards]:
            topic_title = result.title.strip() or result.query.strip() or "Untitled trend"
            evidence_text = " ".join([result.title, result.snippet, result.query]).strip()
            recommended = recommend_pillars_for_text(evidence_text, pillars)
            cards.append(
                TrendCard(
                    topic_title=topic_title,
                    trend_score=result_relevance_score(result, context),
                    category=category,
                    sample_results=ranked[:max_samples_per_card],
                    recommended_pillars=recommended,
                )
            )
    cards.sort(key=lambda card: card.trend_score, reverse=True)
    return cards[:max_cards]


def cluster_trend_cards(
    cards: List[TrendCard],
    *,
    similarity_threshold: float = 0.25,
    max_keywords: int = 6,
) -> List[TopicCluster]:
    clusters: List[TopicCluster] = []
    for card in cards:
        card_tokens = tokenize(card.topic_title)
        matched: Optional[TopicCluster] = None
        best_score = 0.0
        for cluster in clusters:
            score = jaccard_similarity(card_tokens, cluster.keywords)
            if score >= similarity_threshold and score > best_score:
                best_score = score
                matched = cluster
        if matched is None:
            clusters.append(TopicCluster(label=card.topic_title, keywords=card_tokens[:max_keywords], items=[card]))
        else:
            matched.items.append(card)
            combined = tokenize(" ".join([matched.label] + [item.topic_title for item in matched.items]))
            matched.keywords = list(dict.fromkeys(combined))[:max_keywords]
    clusters.sort(key=lambda cluster: sum(item.trend_score for item in cluster.items), reverse=True)
    return clusters


def result_relevance_score(result: SearchResult, context: BrandContext) -> float:
    brand_tokens = set(tokenize(context.brand_name))
    service_tokens = set(tokenize(" ".join(context.services + context.products)))
    region_tokens = set(tokenize(context.region))
    haystack = " ".join([result.title, result.snippet, result.url]).lower()
    tokens = set(tokenize(haystack))

    brand_hits = len(brand_tokens.intersection(tokens))
    service_hits = len(service_tokens.intersection(tokens))
    region_hits = len(region_tokens.intersection(tokens))

    score = 0.0
    # New/unknown brands rarely appear in search results. Over-weighting brand hits causes the
    # pipeline to filter out otherwise high-signal industry items.
    score += 1.5 * min(brand_hits, 2)
    score += 2.0 * min(service_hits, 4)
    score += 1.0 * min(region_hits, 2)

    # Lightweight "impressiveness" heuristics: numbers + research-style keywords.
    if any(ch.isdigit() for ch in haystack):
        score += 0.8
    if any(key in haystack for key in ("benchmark", "report", "survey", "data", "stats", "percent", "%", "case study")):
        score += 0.8
    if any(key in haystack for key in ("playbook", "framework", "checklist", "template", "guide", "how to")):
        score += 0.4

    # Freshness: penalize anything that looks older than ~2 years.
    now_year = datetime.now().year
    year_text = " ".join([result.title or "", result.snippet or "", result.url or "", str(result.published_at or "")])
    years = _extract_years(year_text)
    if years:
        newest_year = max(years)
        if newest_year <= (now_year - 2):
            score -= 6.0
    if _is_low_value_filetype(result.url):
        score -= 5.0

    # Guard against near-brand collisions (Dentix vs Denicx, etc.)
    score += _brand_mismatch_penalty(result, context)

    domain = ""
    try:
        domain = result.url.split("//", 1)[-1].split("/", 1)[0].lower()
    except Exception:
        domain = ""
    credibility_boost = 0.0
    if domain:
        if domain.endswith(".gov") or domain.endswith(".edu") or domain.endswith(".org"):
            credibility_boost += 1.5
        if any(part in domain for part in ("clutch.co", "g2.com", "goodfirms.co", "crunchbase.com", "cbinsights.com")):
            credibility_boost += 1.5
        if any(part in domain for part in ("linkedin.com", "entrepreneur.com", "techcrunch.com", "forbes.com", "bloomberg.com")):
            credibility_boost += 1.0
        if any(
            part in domain
            for part in (
                "mckinsey.com",
                "bain.com",
                "bcg.com",
                "pwc.com",
                "deloitte.com",
                "kpmg.com",
                "gartner.com",
                "hbr.org",
                "oecd.org",
                "weforum.org",
                "openai.com",
                "anthropic.com",
                "arxiv.org",
                "paperswithcode.com",
            )
        ):
            credibility_boost += 1.2
        if any(part in domain for part in ("reddit.com", "tiktok.com", "pinterest.", "quora.com")):
            credibility_boost -= 1.0

    return score + credibility_boost


def build_query_templates(context: BrandContext) -> List[Tuple[str, str]]:
    service_text = " ".join(context.services + context.products).strip()
    service_hint = f" {service_text}" if service_text else ""
    region_hint = f" {context.region}" if context.region else ""
    audience_hint = f" {context.target_audience}" if context.target_audience else ""
    demographic_hint = f" {context.demographics}" if context.demographics else ""
    recency_hint = " 2025 2026 latest"
    dubai_hint = " UAE Dubai" if context.region and context.region.lower() in ("dubai", "uae", "united arab emirates") else ""

    templates = [
        ("brand_vision", f"{context.brand_name} brand vision mission values{region_hint}{recency_hint}"),
        ("brand_vision", f"{context.brand_name} positioning strategy{service_hint}{region_hint}{recency_hint}"),
        ("services_products", f"{context.brand_name} services products overview{region_hint}"),
        ("target_audience", f"{context.brand_name} target audience demographics{region_hint}{demographic_hint}"),
        ("target_audience", f"{context.brand_name} customer persona{audience_hint}{region_hint}"),
        ("competitors", f"{context.brand_name} competitors{service_hint}{region_hint}{recency_hint}"),
        ("competitors", f"{context.brand_name} alternatives{service_hint}{region_hint}{recency_hint}"),
        ("competitors", f"{context.brand_name} vs{service_hint}{region_hint}{recency_hint}"),
        (
            "competitors",
            f"{service_text} competitors{region_hint}" if service_text else f"{context.brand_name} competitive landscape{region_hint}",
        ),
        (
            "competitors",
            f"best {service_text} companies{region_hint}{dubai_hint}{recency_hint}" if service_text else f"{context.brand_name} competitors list{region_hint}{recency_hint}",
        ),
        (
            "competitors",
            f"{service_text} alternatives{region_hint}{recency_hint}" if service_text else f"{context.brand_name} alternatives{region_hint}{recency_hint}",
        ),
        (
            "competitors",
            f"{service_text} pricing comparison{region_hint}{recency_hint}" if service_text else f"{context.brand_name} pricing{region_hint}{recency_hint}",
        ),
        (
            "competitors",
            f"site:clutch.co {service_text} {context.region}" if service_text and context.region else f"site:clutch.co {context.brand_name}",
        ),
        (
            "competitors",
            f"site:goodfirms.co {service_text} {context.region}" if service_text and context.region else f"site:goodfirms.co {context.brand_name}",
        ),
        (
            "trends",
            f"{service_text} market trends{region_hint}{demographic_hint}{recency_hint}"
            if service_text
            else f"{context.brand_name} market trends{region_hint}{recency_hint}",
        ),
        (
            "trends",
            f"{service_text} adoption statistics{region_hint}{recency_hint}" if service_text else f"AI workflow automation adoption statistics{region_hint}{recency_hint}",
        ),
        ("trends", f"{service_text} benchmarks report survey{region_hint}{recency_hint}" if service_text else f"AI workflow automation benchmarks report{region_hint}{recency_hint}"),
        ("trends", f"{service_text} case study ROI{region_hint}{recency_hint}" if service_text else f"AI workflow automation case study ROI{region_hint}{recency_hint}"),
        ("trends", f"{service_text} playbook framework checklist{region_hint}{recency_hint}" if service_text else f"AI ops automation playbook framework{region_hint}{recency_hint}"),
        ("trends", f"AI workflow automation trends{region_hint}{recency_hint}"),
        ("news", f"{service_text} funding partnership launch{region_hint}{recency_hint}" if service_text else f"AI automation funding partnership launch{region_hint}{recency_hint}"),
        ("news", f"AI agents enterprise adoption{region_hint}{recency_hint}"),
        (
            "news",
            f"{service_text} security incident outage{region_hint}{recency_hint}" if service_text else f"AI workflow automation outage incident{region_hint}{recency_hint}",
        ),
        (
            "news",
            f"{service_text} news{region_hint}{recency_hint}" if service_text else f"{context.brand_name} industry news{region_hint}{recency_hint}",
        ),
    ]
    return [(category, normalize_query(query)) for category, query in templates]


def build_queries(
    context: BrandContext,
    perspective_weights: Dict[str, float],
    perspective_intensity: int,
    active_pillars: Optional[List[str]] = None,
) -> List[QuerySpec]:
    queries: List[QuerySpec] = []
    active_pillars = active_pillars or []
    category_base_scores = {
        "trends": 1.6,
        "news": 1.4,
        "competitors": 1.2,
        "services_products": 1.0,
        "target_audience": 0.8,
        "brand_vision": 0.7,
    }
    for category, template in build_query_templates(context):
        base_score = float(category_base_scores.get(category, 1.0))
        queries.append(QuerySpec(query=template, category=category, perspective=None, score=base_score))
        
        # Inject active pillars into query generation
        for pillar in active_pillars:
            p_lower = pillar.lower()
            p_weight = 1.0
            # Higher weight for high-signal content types
            if any(x in p_lower for x in ("case study", "value", "educational", "roi", "how to", "guide")):
                p_weight = 1.5
            
            pillar_query = normalize_query(f"{template} {pillar}")
            queries.append(QuerySpec(
                query=pillar_query, 
                category=category, 
                perspective=f"pillar:{pillar}", 
                score=base_score * p_weight
            ))

        for keyword in context.perspective_keywords:
            weight = max(perspective_weights.get(keyword, 1.0), 0.0)
            if weight <= 0:
                continue
            score = base_score + (weight * perspective_intensity)
            perspective_query = normalize_query(f"{template} {keyword} perspective")
            queries.append(QuerySpec(query=perspective_query, category=category, perspective=keyword, score=score))
    return queries


def select_queries(query_plan: List[QuerySpec], max_queries: int) -> List[QuerySpec]:
    ranked = sorted(query_plan, key=lambda item: item.score, reverse=True)
    if max_queries <= 0:
        return ranked
    return ranked[:max_queries]


def select_queries_for_source(query_plan: List[QuerySpec], source: str, max_queries: int) -> List[QuerySpec]:
    ranked = sorted(query_plan, key=lambda item: item.score, reverse=True)
    if source in {"reddit", "gdelt"}:
        allowed = {"trends", "news", "competitors"}
        ranked = [q for q in ranked if q.category in allowed]
    if max_queries <= 0:
        return ranked
    return ranked[:max_queries]


def fetch_json(
    method: str,
    url: str,
    *,
    headers: Optional[Dict[str, str]] = None,
    params: Optional[Dict[str, Any]] = None,
    json_payload: Optional[Dict[str, Any]] = None,
    timeout: int = 20,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    try:
        response = requests.request(
            method,
            url,
            headers=headers,
            params=params,
            json=json_payload,
            timeout=timeout,
        )
        try:
            data = response.json()
        except Exception:
            data = None

        if response.status_code >= 400:
            body = (response.text or "").strip().replace("\n", " ")
            if len(body) > 400:
                body = body[:400] + "..."
            return None, f"HTTP {response.status_code} for {url}. Body: {body or 'empty'}"

        if data is None:
            body = (response.text or "").strip().replace("\n", " ")
            if len(body) > 400:
                body = body[:400] + "..."
            return None, f"Non-JSON response for {url}. Body: {body or 'empty'}"

        return data, None
    except Exception as exc:
        return None, f"Request failed for {url}: {type(exc).__name__}: {exc}"


def search_serper(query: str, num_results: int, api_key: str, category: str) -> Tuple[List[SearchResult], Optional[str]]:
    if not api_key:
        return [], "SERPER_API_KEY not provided."
    payload = {"q": query, "num": num_results}
    headers = {"X-API-KEY": api_key, "Content-Type": "application/json"}
    data, error = fetch_json("POST", "https://google.serper.dev/search", headers=headers, json_payload=payload)
    if error or data is None:
        return [], error or "No response from Serper."
    results: List[SearchResult] = []
    for item in data.get("organic", [])[:num_results]:
        results.append(
            SearchResult(
                title=item.get("title", ""),
                url=item.get("link", ""),
                snippet=item.get("snippet", ""),
                source="google",
                category=category,
                query=query,
                published_at=item.get("date"),
            )
        )
    return results, None


def search_exa(query: str, num_results: int, api_key: str, category: str) -> Tuple[List[SearchResult], Optional[str]]:
    if Exa is None:
        return [], "exa_py is not installed."
    if not api_key:
        return [], "EXA_API_KEY not provided."
    try:
        exa = Exa(api_key)
        response = exa.search(query, num_results=num_results)
    except Exception as exc:
        return [], str(exc)
    results: List[SearchResult] = []
    for item in getattr(response, "results", [])[:num_results]:
        results.append(
            SearchResult(
                title=getattr(item, "title", "") or "",
                url=getattr(item, "url", "") or "",
                snippet=(getattr(item, "text", "") or "")[:500],
                source="exa",
                category=category,
                query=query,
                published_at=getattr(item, "published_date", None),
            )
        )
    return results, None


def search_newsapi(query: str, num_results: int, api_key: str, category: str) -> Tuple[List[SearchResult], Optional[str]]:
    if not api_key:
        return [], "NEWSAPI_KEY not provided."
    params = {
        "q": query,
        "pageSize": num_results,
        "language": "en",
        "sortBy": "publishedAt",
    }
    headers = {"X-Api-Key": api_key}
    data, error = fetch_json("GET", "https://newsapi.org/v2/everything", headers=headers, params=params)
    if error or data is None:
        return [], error or "No response from NewsAPI."
    results: List[SearchResult] = []
    for item in data.get("articles", [])[:num_results]:
        results.append(
            SearchResult(
                title=item.get("title", ""),
                url=item.get("url", ""),
                snippet=item.get("description", "") or "",
                source="newsapi",
                category=category,
                query=query,
                published_at=item.get("publishedAt"),
            )
        )
    return results, None


def search_reddit(query: str, num_results: int, category: str) -> Tuple[List[SearchResult], Optional[str]]:
    # Higher-signal defaults: use top posts over a longer window.
    params = {"q": query, "limit": num_results, "sort": "top", "t": "month", "type": "link"}
    headers = {"User-Agent": "brand-doc-research-agent/1.0"}
    data, error = fetch_json("GET", "https://www.reddit.com/search.json", headers=headers, params=params)
    if error or data is None:
        return [], error or "No response from Reddit."
    results: List[SearchResult] = []
    for item in data.get("data", {}).get("children", [])[:num_results]:
        payload = item.get("data", {})
        results.append(
            SearchResult(
                title=payload.get("title", ""),
                url=payload.get("url", ""),
                snippet=payload.get("selftext", "")[:500],
                source="reddit",
                category=category,
                query=query,
                published_at=str(payload.get("created_utc", "")) if payload.get("created_utc") else None,
            )
        )
    return results, None


def search_gdelt(query: str, num_results: int, category: str) -> Tuple[List[SearchResult], Optional[str]]:
    # GDELT requires quotes for keywords with special characters
    safe_query = f'"{query}"' if "-" in query else query
    params = {
        "query": safe_query,
        "mode": "ArtList",
        "format": "json",
        "maxrecords": num_results,
        "sort": "HybridRel",
    }
    data, error = fetch_json("GET", "https://api.gdeltproject.org/api/v2/doc/doc", params=params)
    if error or data is None:
        return [], error or "No response from GDELT."
    results: List[SearchResult] = []
    for item in data.get("articles", [])[:num_results]:
        results.append(
            SearchResult(
                title=item.get("title", ""),
                url=item.get("url", ""),
                snippet=item.get("seendate", ""),
                source="gdelt",
                category=category,
                query=query,
                published_at=item.get("seendate"),
            )
        )
    return results, None


def search_instagram(
    query: str,
    num_results: int,
    base_url: str,
    api_key: str,
    category: str,
) -> Tuple[List[SearchResult], Optional[str]]:
    if not base_url or not api_key:
        return [], "INSTAGRAM_API_URL or INSTAGRAM_API_KEY not provided."
    headers = {"Authorization": f"Bearer {api_key}"}
    params = {"query": query, "limit": num_results}
    data, error = fetch_json("GET", base_url, headers=headers, params=params)
    if error or data is None:
        return [], error or "No response from Instagram API."
    results: List[SearchResult] = []
    items = data.get("data") or data.get("items") or []
    for item in items[:num_results]:
        results.append(
            SearchResult(
                title=item.get("title") or item.get("caption") or "Instagram post",
                url=item.get("url") or item.get("link") or "",
                snippet=item.get("snippet") or item.get("caption") or "",
                source="instagram",
                category=category,
                query=query,
                published_at=item.get("timestamp") or item.get("created_at"),
            )
        )
    return results, None


def run_source_search(
    source: str,
    queries: List[QuerySpec],
    results_per_query: int,
    api_keys: Dict[str, str],
    instagram_base_url: str,
    request_delay: float,
) -> Tuple[List[SearchResult], List[str]]:
    results: List[SearchResult] = []
    errors: List[str] = []

    if source == "google" and not api_keys.get("serper"):
        return [], ["Serper API key missing."]
    if source == "exa" and not api_keys.get("exa"):
        return [], ["Exa API key missing."]
    if source == "newsapi" and not api_keys.get("newsapi"):
        return [], ["NewsAPI key missing."]
    if source == "instagram" and (not instagram_base_url or not api_keys.get("instagram")):
        return [], ["Instagram API URL or key missing."]

    for query_spec in queries:
        effective_delay = float(request_delay)
        if source == "gdelt":
            # GDELT rate-limits heavily; keep a safe delay to reduce 429 noise.
            effective_delay = max(effective_delay, 5.1)
        if source == "google":
            source_results, error = search_serper(
                query_spec.query,
                results_per_query,
                api_keys.get("serper", ""),
                query_spec.category,
            )
        elif source == "exa":
            source_results, error = search_exa(
                query_spec.query,
                results_per_query,
                api_keys.get("exa", ""),
                query_spec.category,
            )
        elif source == "newsapi":
            source_results, error = search_newsapi(
                query_spec.query,
                results_per_query,
                api_keys.get("newsapi", ""),
                query_spec.category,
            )
        elif source == "reddit":
            source_results, error = search_reddit(query_spec.query, results_per_query, query_spec.category)
        elif source == "gdelt":
            source_results, error = search_gdelt(query_spec.query, results_per_query, query_spec.category)
        elif source == "instagram":
            source_results, error = search_instagram(
                query_spec.query,
                results_per_query,
                instagram_base_url,
                api_keys.get("instagram", ""),
                query_spec.category,
            )
        else:
            source_results, error = [], f"Unknown source: {source}"

        if error:
            errors.append(f"{SOURCE_LABELS.get(source, source)}: {error} (query: {query_spec.query})")
        results.extend(source_results)
        if effective_delay > 0:
            time.sleep(effective_delay)

    return results, errors


def group_results(results: List[SearchResult]) -> Dict[str, List[SearchResult]]:
    grouped: Dict[str, List[SearchResult]] = {}
    for result in results:
        grouped.setdefault(result.category, []).append(result)
    return grouped


def dedupe_and_rank_results(results: List[SearchResult], context: BrandContext) -> List[SearchResult]:
    seen: set[str] = set()
    ranked: List[Tuple[float, SearchResult]] = []

    for result in results:
        canon = canonicalize_url(result.url)
        if canon and canon in seen:
            continue
        if canon:
            seen.add(canon)
        score = result_relevance_score(result, context)
        ranked.append((score, result))

    ranked.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in ranked]


def filter_results_for_dashboard(
    results: List[SearchResult],
    context: BrandContext,
    *,
    min_relevance_score: float = 2.0,
    blocked_keywords: Optional[List[str]] = None,
    blocked_domains: Optional[List[str]] = None,
) -> List[SearchResult]:
    blocked_keywords = [kw.strip().lower() for kw in (blocked_keywords or []) if isinstance(kw, str) and kw.strip()]
    blocked_domains = [d.strip().lower() for d in (blocked_domains or []) if isinstance(d, str) and d.strip()]

    filtered: List[SearchResult] = []
    for result in results:
        haystack = " ".join([result.title or "", result.snippet or "", result.url or ""]).lower()
        if blocked_keywords and any(kw in haystack for kw in blocked_keywords):
            continue

        domain = ""
        try:
            domain = (result.url or "").split("//", 1)[-1].split("/", 1)[0].lower()
        except Exception:
            domain = ""
        if domain and blocked_domains and any(blocked in domain for blocked in blocked_domains):
            continue

        score = result_relevance_score(result, context)
        if score < float(min_relevance_score):
            continue

        filtered.append(result)

    return filtered


def top_results_by_category(results: List[SearchResult], context: BrandContext, max_per_category: int) -> List[SearchResult]:
    grouped = group_results(results)
    selected: List[SearchResult] = []
    for category in CATEGORY_LABELS:
        items = grouped.get(category, [])
        items = dedupe_and_rank_results(items, context)
        selected.extend(items[:max_per_category])
    return selected


def summarize_results(grouped: Dict[str, List[SearchResult]], max_items: int) -> str:
    blocks: List[str] = []
    for category in CATEGORY_LABELS:
        label = CATEGORY_LABELS.get(category, category)
        items = grouped.get(category, [])
        lines = [f"{label}:"]
        if not items:
            lines.append("- No results")
        else:
            for item in items[:max_items]:
                snippet = item.snippet.strip()
                lines.append(f"- {item.title} | {snippet} | {item.url}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def build_source_index(results: List[SearchResult]) -> str:
    grouped: Dict[str, List[str]] = {}
    for result in results:
        if result.url:
            grouped.setdefault(result.source, []).append(result.url)
    blocks: List[str] = []
    for source, label in SOURCE_LABELS.items():
        urls = list(dict.fromkeys(grouped.get(source, [])))
        lines = [f"{label}:"]
        if urls:
            lines.extend([f"- {url}" for url in urls])
        else:
            lines.append("- No results")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def hf_generate_markdown(
    prompt: str,
    *,
    token: str,
    model: str,
    timeout: int = 60,
) -> Tuple[Optional[str], Optional[str]]:
    if not token:
        return None, "HUGGINGFACE_API_TOKEN not provided."
    if not model:
        return None, "Hugging Face model not provided."

    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    url = "https://router.huggingface.co/v1/chat/completions"
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a senior brand strategist and market researcher. "
                    "Write a practical, evidence-driven brand document in Markdown. "
                    "Use ONLY the research notes + source index as evidence and cite URLs in parentheses. "
                    "If something is unknown, say 'Unknown from sources' and suggest what to research next."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.4,
        "max_tokens": 900,
    }

    data, error = fetch_json("POST", url, headers=headers, json_payload=payload, timeout=timeout)
    if error or data is None:
        return None, error or "No response from Hugging Face Inference API."

    try:
        if isinstance(data, dict):
            choices = data.get("choices")
            if isinstance(choices, list) and choices:
                message = (choices[0] or {}).get("message")
                if isinstance(message, dict) and message.get("content"):
                    return str(message.get("content") or "").strip() or None, None
            if "error" in data:
                return None, f"Hugging Face error: {data.get('error')}"
        return None, "Unexpected Hugging Face response format."
    except Exception as exc:
        return None, str(exc)


def hf_generate_json(
    prompt: str,
    *,
    token: str,
    model: str,
    timeout: int = 60,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if not token:
        return None, "HUGGINGFACE_API_TOKEN not provided."
    
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    url = "https://router.huggingface.co/v1/chat/completions"
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "You are a brand strategist. Return ONLY valid JSON. No preamble, no markdown formatting.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "response_format": {"type": "json_object"}
    }

    data, error = fetch_json("POST", url, headers=headers, json_payload=payload, timeout=timeout)
    if error or data is None:
        return None, error or "No response from Hugging Face."

    try:
        if isinstance(data, dict):
            choices = data.get("choices")
            if isinstance(choices, list) and choices:
                content = (choices[0] or {}).get("message", {}).get("content", "")
                # Clean up potential markdown code blocks
                content = content.strip()
                if content.startswith("```"):
                    content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
                return json.loads(content), None
        return None, "Unexpected HF response format."
    except Exception as exc:
        return None, f"JSON parse error: {str(exc)}"


def expand_brand_context(vision: str, brand_name: str, llm_config: Dict[str, str]) -> Tuple[Optional[BrandContext], Optional[str]]:
    prompt = f"""
Given the brand name "{brand_name}" and vision "{vision}", expand this into a full brand research context.
Return a JSON object with exactly these keys:
- services: list of strings
- products: list of strings
- region: string
- target_audience: string
- demographics: string
- perspective_keywords: list of strings

Be realistic and specific based on the vision.
"""
    expanded, error = hf_generate_json(prompt, token=llm_config["token"], model=llm_config["model"])
    if error or not expanded:
        return None, error

    try:
        context = BrandContext(
            brand_name=brand_name,
            vision=vision,
            services=expanded.get("services", []),
            products=expanded.get("products", []),
            region=expanded.get("region", ""),
            target_audience=expanded.get("target_audience", ""),
            demographics=expanded.get("demographics", ""),
            perspective_keywords=expanded.get("perspective_keywords", [])
        )
        return context, None
    except Exception as exc:
        return None, f"Context mapping error: {str(exc)}"


def adjust_source_weights(
    source_weights: Dict[str, float],
    api_keys: Dict[str, str],
    instagram_base_url: str,
) -> Tuple[Dict[str, float], List[str]]:
    adjusted = dict(source_weights)
    warnings: List[str] = []

    if adjusted.get("google", 0) > 0 and not api_keys.get("serper"):
        adjusted["google"] = 0
        warnings.append("Google weight set to 0 (SERPER_API_KEY missing).")
    if adjusted.get("exa", 0) > 0 and (not api_keys.get("exa") or Exa is None):
        adjusted["exa"] = 0
        reason = "exa_py missing" if Exa is None else "EXA_API_KEY missing"
        warnings.append(f"Exa weight set to 0 ({reason}).")
    if adjusted.get("newsapi", 0) > 0 and not api_keys.get("newsapi"):
        adjusted["newsapi"] = 0
        warnings.append("NewsAPI weight set to 0 (NEWSAPI_KEY missing).")
    if adjusted.get("instagram", 0) > 0 and (not instagram_base_url or not api_keys.get("instagram")):
        adjusted["instagram"] = 0
        warnings.append("Instagram weight set to 0 (missing API URL or key).")

    return adjusted, warnings


def generate_brand_doc(
    llm: Optional[Dict[str, str]],
    context: BrandContext,
    research_summary: str,
    source_index: str,
    source_weights: Dict[str, float],
    perspective_weights: Dict[str, float],
) -> Tuple[str, Optional[str]]:
    if not llm:
        return build_fallback_doc(context, research_summary, source_index), None

    prompt = f"""
Create a brand document using the following inputs.

Brand Name: {context.brand_name}
Vision: {context.vision}
Services: {", ".join(context.services) or "Not provided"}
Products: {", ".join(context.products) or "Not provided"}
Region: {context.region or "Not provided"}
Target Audience: {context.target_audience or "Not provided"}
Demographics: {context.demographics or "Not provided"}
Perspective Keywords: {", ".join(context.perspective_keywords) or "None"}

Source Weights: {json.dumps(source_weights)}
Perspective Weights: {json.dumps(perspective_weights)}

Research Notes:
{research_summary}

Source Index:
{source_index}

Output requirements (Markdown):
1. Executive summary (5-8 bullets)
2. Brand vision and positioning
3. ICP / target audience
   - Include an ICP table with columns: Segment | Job titles | Firmographics | Pain points | Buying triggers | Channels
4. Services and products
   - Include a "What we do" table: Offering | Target buyer | Core benefit | Proof from sources (URL)
5. Region focus ({context.region or 'Not provided'})
6. Competitor landscape
   - Provide a competitor list grounded in sources.
   - Include a competitor matrix table: Competitor | Positioning | Strengths | Weaknesses | Evidence (URL)
7. Trends (last 12-18 months)
   - Provide 6-10 trends with 1 supporting citation each.
8. News (last 90 days if available)
   - Provide a bullet list of the most relevant news with citations.
9. Messaging & GTM
   - Positioning statement
   - 5 key messages
   - Objections & responses table: Objection | Response | Evidence (URL)
10. SWOT table (Strengths | Weaknesses | Opportunities | Threats)
11. Perspective insights
   - For each perspective keyword, explain how it changes the narrative and what to emphasize.
12. Source index (keep it as provided)

Important:
- Do not invent facts, competitors, numbers, or news.
- Every non-trivial claim must include at least one citation URL.
- If the sources don't support a section, write "Unknown from sources" and add "Next research queries" (3-5 queries).
"""

    generated, error = hf_generate_markdown(
        prompt,
        token=llm.get("token", ""),
        model=llm.get("model", ""),
    )
    if error or not generated:
        return build_fallback_doc(context, research_summary, source_index), error or "No generated text returned."
    return generated, None


def build_fallback_doc(context: BrandContext, research_summary: str, source_index: str) -> str:
    return f"""# {context.brand_name} Brand Document

## Vision and positioning
- {context.vision or "Vision not provided"}

## Target audience (demographics)
- Audience: {context.target_audience or "Not provided"}
- Demographics: {context.demographics or "Not provided"}

## Services
- {", ".join(context.services) or "Not provided"}

## Products
- {", ".join(context.products) or "Not provided"}

## Region focus
- {context.region or "Not provided"}

## Competitors
- See research notes

## Trends
- See research notes

## News
- See research notes

## Perspective insights
- Perspective keywords: {", ".join(context.perspective_keywords) or "None"}

## Research notes
{research_summary}

## Source index
{source_index}
"""


def save_outputs(
    context: BrandContext,
    report: str,
    results: List[SearchResult],
    query_plan: List[QuerySpec],
    errors: List[str],
    source_weights: Dict[str, float],
    perspective_weights: Dict[str, float],
) -> Tuple[Path, Path]:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = slugify(context.brand_name)
    json_path = OUTPUTS_DIR / f"{base_name}_{timestamp}.json"
    md_path = OUTPUTS_DIR / f"{base_name}_{timestamp}.md"

    payload = {
        "timestamp": timestamp,
        "context": {
            "brand_name": context.brand_name,
            "vision": context.vision,
            "services": context.services,
            "products": context.products,
            "region": context.region,
            "target_audience": context.target_audience,
            "demographics": context.demographics,
            "perspective_keywords": context.perspective_keywords,
        },
        "errors": errors,
        "source_weights": source_weights,
        "perspective_weights": perspective_weights,
        "query_plan": [query.__dict__ for query in query_plan],
        "results": [result.__dict__ for result in results],
        "report": report,
    }

    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(report, encoding="utf-8")

    return json_path, md_path


def run_brand_research(
    context: BrandContext,
    llm: Optional[Dict[str, str]],
    api_keys: Dict[str, str],
    instagram_base_url: str,
    source_weights: Dict[str, float],
    perspective_weights: Dict[str, float],
    total_results: int,
    max_queries_per_source: int,
    perspective_intensity: int,
    max_items_per_category: int,
    request_delay: float,
    active_pillars: Optional[List[str]] = None,
) -> Tuple[str, List[SearchResult], List[QuerySpec], List[str], Dict[str, int], Dict[str, float]]:
    query_plan = build_queries(context, perspective_weights, perspective_intensity, active_pillars=active_pillars)
    effective_weights, weight_warnings = adjust_source_weights(source_weights, api_keys, instagram_base_url)
    source_budget = allocate_budget(effective_weights, total_results)
    all_results: List[SearchResult] = []
    errors: List[str] = weight_warnings

    for source, budget in source_budget.items():
        if budget <= 0:
            continue
        source_queries = select_queries_for_source(query_plan, source, max_queries_per_source)
        if not source_queries:
            continue
        query_count = min(len(source_queries), max(1, budget))
        source_queries = source_queries[:query_count]
        results_per_query = max(1, budget // query_count)
        source_results, source_errors = run_source_search(
            source,
            source_queries,
            results_per_query,
            api_keys,
            instagram_base_url,
            request_delay,
        )
        all_results.extend(source_results)
        errors.extend(source_errors)

    all_results = dedupe_and_rank_results(all_results, context)
    all_results = top_results_by_category(all_results, context, max_per_category=max_items_per_category * 2)
    grouped = group_results(all_results)
    summary = summarize_results(grouped, max_items=max_items_per_category)
    source_index = build_source_index(all_results)
    report, llm_error = generate_brand_doc(llm, context, summary, source_index, effective_weights, perspective_weights)
    if llm_error:
        errors.append(f"LLM synthesis: {llm_error}")

    return report, all_results, query_plan, errors, source_budget, effective_weights


def _dataclass_to_dict(value: Any) -> Any:
    if isinstance(value, list):
        return [_dataclass_to_dict(item) for item in value]
    if isinstance(value, dict):
        return {key: _dataclass_to_dict(item) for key, item in value.items()}
    if hasattr(value, "__dict__"):
        return {key: _dataclass_to_dict(item) for key, item in value.__dict__.items()}
    return value


def run_research_dashboard(
    context: BrandContext,
    *,
    pillars: Optional[List[str]] = None,
    llm: Optional[Dict[str, str]] = None,
    api_keys: Optional[Dict[str, str]] = None,
    instagram_base_url: str = "",
    source_weights: Optional[Dict[str, float]] = None,
    perspective_weights: Optional[Dict[str, float]] = None,
    total_results: int = 60,
    max_queries_per_source: int = 4,
    perspective_intensity: int = 2,
    max_items_per_category: int = 6,
    request_delay: float = 0.3,
    max_cards: int = 20,
    cluster_similarity_threshold: float = 0.25,
    min_relevance_score: float = 2.0,
    blocked_keywords: Optional[List[str]] = None,
    blocked_domains: Optional[List[str]] = None,
) -> Dict[str, Any]:
    pillars = pillars or []
    api_keys = api_keys or {}
    source_weights = source_weights or {
        # Prefer high-signal sources for "impressive" research.
        "google": 6,
        "exa": 5,
        "newsapi": 4,
        # Keep low-signal sources as backfill only.
        "reddit": 1,
        # GDELT rate-limits heavily and can add noise; default to off.
        "gdelt": 0,
        "instagram": 0,
    }

    # Efficiency: if a source requires an API key and it's missing, don't allocate any budget.
    source_weights = dict(source_weights)
    if not api_keys.get("serper"):
        source_weights["google"] = 0
    if not api_keys.get("exa"):
        source_weights["exa"] = 0
    if not api_keys.get("newsapi"):
        source_weights["newsapi"] = 0
    if not api_keys.get("instagram"):
        source_weights["instagram"] = 0

    high_signal_sources = [key for key in ("google", "exa", "newsapi") if source_weights.get(key, 0) > 0]
    if not high_signal_sources:
        # When only low-signal sources are available, keep the run small to reduce noise and latency.
        total_results = min(int(total_results), 20)
        max_queries_per_source = min(int(max_queries_per_source), 2)
        request_delay = max(float(request_delay), 0.15)

    merged_perspective_weights: Dict[str, float] = {}
    if perspective_weights:
        merged_perspective_weights.update(perspective_weights)
    for pillar in pillars:
        if pillar and pillar not in merged_perspective_weights:
            merged_perspective_weights[pillar] = 0.6

    report, results, query_plan, errors, source_budget, effective_weights = run_brand_research(
        context,
        llm,
        api_keys,
        instagram_base_url,
        source_weights,
        merged_perspective_weights,
        int(total_results),
        int(max_queries_per_source),
        int(perspective_intensity),
        int(max_items_per_category),
        float(request_delay),
        active_pillars=pillars,
    )

    filtered_results = filter_results_for_dashboard(
        results,
        context,
        min_relevance_score=min_relevance_score,
        blocked_keywords=blocked_keywords,
        blocked_domains=blocked_domains,
    )

    trend_cards = build_trend_cards(filtered_results, context, pillars=pillars, max_cards=max_cards)
    clusters = cluster_trend_cards(trend_cards, similarity_threshold=cluster_similarity_threshold)

    return {
        "report": report,
        "errors": errors,
        "source_budget": source_budget,
        "effective_source_weights": effective_weights,
        "query_plan": _dataclass_to_dict(query_plan),
        "results": _dataclass_to_dict(filtered_results),
        "trend_cards": _dataclass_to_dict(trend_cards),
        "clusters": _dataclass_to_dict(clusters),
    }


def parse_batch_payload(payload: str) -> Tuple[List[BrandContext], Optional[str]]:
    if not payload.strip():
        return [], "Batch payload is empty."
    try:
        raw_items = json.loads(payload)
    except json.JSONDecodeError as exc:
        return [], f"Invalid JSON payload: {exc}"
    if not isinstance(raw_items, list):
        return [], "Batch payload must be a JSON list."

    contexts: List[BrandContext] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        contexts.append(
            BrandContext(
                brand_name=str(item.get("brand_name", "")).strip(),
                vision=str(item.get("vision", "")).strip(),
                services=safe_split(str(item.get("services", ""))),
                products=safe_split(str(item.get("products", ""))),
                region=str(item.get("region", "")).strip(),
                target_audience=str(item.get("target_audience", "")).strip(),
                demographics=str(item.get("demographics", "")).strip(),
                perspective_keywords=safe_split(str(item.get("perspective_keywords", ""))),
            )
        )
    return contexts, None


def render_query_plan(query_plan: List[QuerySpec]) -> None:
    with st.expander("Query plan"):
        for query in query_plan:
            perspective = query.perspective or "base"
            st.write(f"[{query.category}] ({perspective}) score={query.score:.2f} → {query.query}")


def render_results(
    report: str,
    results: List[SearchResult],
    errors: List[str],
    source_budget: Dict[str, int],
) -> None:
    st.subheader("Brand document")
    st.markdown(report)

    if errors:
        st.warning("Some data sources returned errors. Review the list below.")
        for error in errors:
            st.write(f"- {error}")

    with st.expander("Search allocation"):
        for source, count in source_budget.items():
            st.write(f"{SOURCE_LABELS.get(source, source)}: {count} results budget")

    with st.expander("Raw research results"):
        for result in results:
            st.write(
                f"[{result.source}] {CATEGORY_LABELS.get(result.category, result.category)} - {result.title}\n"
                f"{result.url}\n{result.snippet}"
            )


if __name__ == "__main__" and st is not None:
    st.set_page_config(
        page_title="Brand Doc Research Agent",
        page_icon="B",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("Brand Doc Research Agent")
    st.caption("Build a brand document using weighted multi-source research and perspective-aware queries.")

    if not os.getenv("HUGGINGFACE_API_TOKEN"):
        st.warning(
            "**Hugging Face token is missing.** The final report will be a basic summary of the research results. "
            "Add your token in the sidebar to enable AI-powered synthesis."
        )

    def render_api_key_input(label: str, name: str, is_optional: bool = True, is_password: bool = True) -> str:
        value = os.getenv(name, "")
        help_text = f"Optional. Used for the {label} data source."
        if not is_optional:
            help_text = f"Required for full functionality ({label})."

        user_input = st.sidebar.text_input(
            label,
            value=value,
            type="password" if is_password else "default",
            help=help_text,
        )

        status = "✅ Configured" if user_input else "❌ Missing"
        st.sidebar.caption(f"Status: {status}")
        return user_input

    st.sidebar.header("LLM Synthesis")
    huggingface_token = render_api_key_input("Hugging Face Token (HF_TOKEN)", "HUGGINGFACE_API_TOKEN", is_optional=True)
    huggingface_model = st.sidebar.text_input(
        "Hugging Face Model",
        value=os.getenv("HUGGINGFACE_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
        help="Recommended: Qwen/Qwen2.5-7B-Instruct or mistralai/Mistral-7B-Instruct-v0.3",
    )

    st.sidebar.header("Data Sources")
    serper_api_key = render_api_key_input("Serper API Key (Google)", "SERPER_API_KEY")
    exa_api_key = render_api_key_input("Exa API Key", "EXA_API_KEY")
    newsapi_key = render_api_key_input("NewsAPI Key", "NEWSAPI_KEY")
    instagram_api_url = render_api_key_input("Instagram API URL", "INSTAGRAM_API_URL", is_password=False)
    instagram_api_key = render_api_key_input("Instagram API Key", "INSTAGRAM_API_KEY")

    st.sidebar.subheader("Configuration Status")
    enabled_sources = []
    if serper_api_key:
        enabled_sources.append("Google (Serper)")
    if exa_api_key and Exa is not None:
        enabled_sources.append("Exa")
    if newsapi_key:
        enabled_sources.append("NewsAPI")
    if instagram_api_url and instagram_api_key:
        enabled_sources.append("Instagram")
    enabled_sources.extend(["Reddit", "GDELT"])

    st.sidebar.info(f"**Enabled Sources**: {', '.join(enabled_sources)}")

    if not huggingface_token or not huggingface_model:
        st.sidebar.warning("**LLM Synthesis Disabled**")
    else:
        st.sidebar.success("**LLM Synthesis Enabled**")

    st.sidebar.subheader("Source weights")
    google_weight = st.sidebar.slider("Google (Serper)", 0, 5, 3)
    exa_weight = st.sidebar.slider("Exa", 0, 5, 3)
    news_weight = st.sidebar.slider("NewsAPI", 0, 5, 2)
    reddit_weight = st.sidebar.slider("Reddit", 0, 5, 2)
    gdelt_weight = st.sidebar.slider("GDELT", 0, 5, 2)
    instagram_weight = st.sidebar.slider("Instagram", 0, 5, 0)

    source_weights = {
        "google": google_weight,
        "exa": exa_weight,
        "newsapi": news_weight,
        "reddit": reddit_weight,
        "gdelt": gdelt_weight,
        "instagram": instagram_weight,
    }

    api_keys = {
        "serper": serper_api_key,
        "exa": exa_api_key,
        "newsapi": newsapi_key,
        "instagram": instagram_api_key,
    }

    st.header("Research Mode")
    mode = st.radio("Select Mode", ["Manual", "Automatic"], horizontal=True, help="Manual: Fill all details yourself. Automatic: LLM expands vision into research context.")

    st.header("Brand inputs")
    brand_name = st.text_input("Brand name")
    vision = st.text_area("Vision", height=80, help="In Automatic mode, this vision will be used to generate the rest of the inputs.")

    if mode == "Manual":
        region = st.text_input("Region")
        services = st.text_input("Services (comma-separated)")
        products = st.text_input("Products (comma-separated)")
        target_audience = st.text_input("Target audience description")
        demographics = st.text_input("Demographics (age, income, etc.)")
        
        st.subheader("Perspective keywords")
        perspective_intensity = st.slider("Perspective emphasis", 1, 5, 2)
        perspective_entries: List[Tuple[str, float]] = []
        
        cols = st.columns(3)
        for idx in range(3):
            with cols[idx]:
                keyword = st.text_input(f"Perspective keyword {idx + 1}", key=f"perspective_{idx}")
                weight = st.slider(
                    f"Weight {idx + 1}",
                    0.0,
                    1.0,
                    0.6,
                    0.1,
                    key=f"perspective_weight_{idx}",
                )
                if keyword:
                    perspective_entries.append((keyword.strip(), weight))
        
        perspective_keywords = [item[0] for item in perspective_entries]
        perspective_weights = {item[0]: item[1] for item in perspective_entries}
    else:
        st.info("💡 **Automatic Mode**: LLM will derive region, services, products, audience, and perspective keywords from your vision.")
        # Default values for Auto mode which will be overridden
        region = ""
        services = ""
        products = ""
        target_audience = ""
        demographics = ""
        perspective_keywords = []
        perspective_weights = {}
        perspective_intensity = 2

    st.subheader("Search settings")
    total_results = st.number_input("Total results budget", min_value=10, max_value=200, value=60, step=10)
    max_queries_per_source = st.number_input("Max queries per source", min_value=1, max_value=10, value=4)
    max_items_per_category = st.number_input("Max items per category", min_value=3, max_value=15, value=6)
    request_delay = st.number_input("Delay between API calls (seconds)", min_value=0.0, max_value=5.0, value=0.3, step=0.1)

    if "last_report" not in st.session_state:
        st.session_state.last_report = ""
    if "last_results" not in st.session_state:
        st.session_state.last_results = []
    if "last_errors" not in st.session_state:
        st.session_state.last_errors = []
    if "last_budget" not in st.session_state:
        st.session_state.last_budget = {}
    if "last_output_paths" not in st.session_state:
        st.session_state.last_output_paths = ()
    if "last_batch_run" not in st.session_state:
        st.session_state.last_batch_run = None
    if "last_query_plan" not in st.session_state:
        st.session_state.last_query_plan = []
    if "batch_outputs" not in st.session_state:
        st.session_state.batch_outputs = []

    def handle_single_run() -> None:
        if not brand_name.strip():
            st.warning("Brand name is required.")
            return
        if not vision.strip():
            st.warning("Vision is required.")
            return

        llm_config = None
        if huggingface_token and huggingface_model:
            llm_config = {"token": huggingface_token, "model": huggingface_model.strip()}

        if mode == "Automatic":
            if not llm_config:
                st.error("LLM configuration (HF Token/Model) is required for Automatic mode.")
                return
            with st.spinner("Expanding vision into research context..."):
                context, error = expand_brand_context(vision.strip(), brand_name.strip(), llm_config)
                if error:
                    st.error(f"Failed to expand vision: {error}")
                    return
                st.success("Vision expanded successfully!")
                with st.expander("Expanded Context Details"):
                    st.json(context.__dict__)
                # For Auto mode, we use default weights for the generated perspective keywords
                local_perspective_weights = {k: 0.6 for k in context.perspective_keywords}
                local_perspective_intensity = 2
        else:
            context = BrandContext(
                brand_name=brand_name.strip(),
                vision=vision.strip(),
                services=safe_split(services),
                products=safe_split(products),
                region=region.strip(),
                target_audience=target_audience.strip(),
                demographics=demographics.strip(),
                perspective_keywords=perspective_keywords,
            )
            local_perspective_weights = perspective_weights
            local_perspective_intensity = perspective_intensity

        with st.spinner("Running research across sources..."):
            report, results, query_plan, errors, source_budget, effective_weights = run_brand_research(
                context,
                llm_config,
                api_keys,
                instagram_api_url,
                source_weights,
                local_perspective_weights,
                int(total_results),
                int(max_queries_per_source),
                int(local_perspective_intensity),
                int(max_items_per_category),
                float(request_delay),
            )

        json_path, md_path = save_outputs(
            context,
            report,
            results,
            query_plan,
            errors,
            effective_weights,
            perspective_weights,
        )

        st.session_state.last_report = report
        st.session_state.last_results = results
        st.session_state.last_errors = errors
        st.session_state.last_budget = source_budget
        st.session_state.last_output_paths = (json_path, md_path)
        st.session_state.last_query_plan = query_plan

        render_results(report, results, errors, source_budget)
        render_query_plan(query_plan)

        st.success("Brand doc saved to outputs folder.")
        st.write(f"JSON: {json_path}")
        st.write(f"Markdown: {md_path}")

    if st.button("Run brand research"):
        handle_single_run()

    if st.session_state.last_report:
        st.divider()
        st.subheader("Latest run")
        render_results(
            st.session_state.last_report,
            st.session_state.last_results,
            st.session_state.last_errors,
            st.session_state.last_budget,
        )
        render_query_plan(st.session_state.last_query_plan)

    st.divider()
    st.header("Batch runs")

    batch_payload = st.text_area(
        "Batch JSON (list of brand objects)",
        height=200,
        value=json.dumps(
            [
                {
                    "brand_name": "Example Brand",
                    "vision": "Build trust through sustainable products.",
                    "services": "Consulting, support",
                    "products": "Eco-friendly packaging",
                    "region": "North America",
                    "target_audience": "Operations leaders at mid-market retailers",
                    "demographics": "Age 30-55, procurement and operations roles",
                    "perspective_keywords": "investor, customer",
                }
            ],
            indent=2,
        ),
    )

    batch_interval_hours = st.number_input(
        "Batch interval (hours)",
        min_value=1,
        max_value=168,
        value=24,
    )
    auto_run_batch = st.checkbox("Auto-run batch when interval elapses (page must be open)")
    batch_delay_seconds = st.number_input(
        "Delay between batch items (seconds)",
        min_value=0.0,
        max_value=10.0,
        value=1.0,
    )

    run_batch = st.button("Run batch now")

    if auto_run_batch:
        last_run = st.session_state.last_batch_run
        if last_run is None:
            run_batch = True
        else:
            elapsed_hours = (time.time() - last_run) / 3600
            if elapsed_hours >= batch_interval_hours:
                run_batch = True

    if run_batch:
        contexts, error = parse_batch_payload(batch_payload)
        if error:
            st.error(error)
        elif not contexts:
            st.warning("No valid batch items found.")
        else:
            st.session_state.last_batch_run = time.time()
            llm = None
            if huggingface_token and huggingface_model:
                llm = {"token": huggingface_token, "model": huggingface_model.strip()}
            batch_outputs = []
            for index, context in enumerate(contexts, start=1):
                with st.spinner(f"Running batch item {index} of {len(contexts)}..."):
                    report, results, query_plan, errors, source_budget, effective_weights = run_brand_research(
                        context,
                        llm,
                        api_keys,
                        instagram_api_url,
                        source_weights,
                        perspective_weights,
                        int(total_results),
                        int(max_queries_per_source),
                        int(perspective_intensity),
                        int(max_items_per_category),
                        float(request_delay),
                    )
                json_path, md_path = save_outputs(
                    context,
                    report,
                    results,
                    query_plan,
                    errors,
                    effective_weights,
                    perspective_weights,
                )
                batch_outputs.append(
                    {
                        "brand_name": context.brand_name,
                        "json": str(json_path),
                        "markdown": str(md_path),
                        "errors": errors,
                    }
                )
                if batch_delay_seconds:
                    time.sleep(float(batch_delay_seconds))
            st.session_state.batch_outputs = batch_outputs
            st.success("Batch run completed.")

    if st.session_state.batch_outputs:
        st.subheader("Batch outputs")
        for item in st.session_state.batch_outputs:
            st.write(f"**{item['brand_name']}**")
            st.write(f"- JSON: {item['json']}")
            st.write(f"- Markdown: {item['markdown']}")
            if item["errors"]:
                st.write("- Errors:")
                for error in item["errors"]:
                    st.write(f"  - {error}")
