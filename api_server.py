import os
import json
import time
from typing import Any, Dict, List, Optional
from datetime import datetime

from fastapi import FastAPI, HTTPException, BackgroundTasks
import requests
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

from airtable_client import AirtableClient
from ai_brand_doc_research_agent import BrandContext, run_research_dashboard

try:
    from google import genai  # type: ignore
except Exception:
    genai = None


load_dotenv()


SOURCE_PLATFORM_MAP = {
    "google": "Google Trends",
    "exa": "Google Trends",
    "newsapi": "NewsAPI",
    "reddit": "Reddit",
    "gdelt": "NewsAPI",
    "instagram": "Instagram",
}


WOW_FACTOR_CHOICES = {
    "Curiosity Gap",
    "Social Proof",
    "Contrarian Take",
    "Value Bomb",
    "Behind the Curtain",
    "FOMO / Urgency",
}


CONTENT_TYPE_CHOICES = {
    "Carousel",
    "Reel / Short Video",
    "Text / Thread",
    "Image Post",
    "Long-form Video",
    "Story",
    "Infographic",
}


TARGET_PLATFORM_CHOICES = {
    "LinkedIn",
    "Instagram",
    "Twitter / X",
    "TikTok",
    "YouTube",
    "Facebook",
}


BRIEF_STATUS_CHOICES = {
    "New",
    "Saved to Brief",
    "Sent to Generator",
    "Used",
}


_TABLE_FIELDS_CACHE: Dict[str, Any] = {"ts": 0.0, "tables": {}}


def _get_table_field_names(client: AirtableClient, table_name: str) -> set[str]:
    now = time.time()
    cache_ts = float(_TABLE_FIELDS_CACHE.get("ts") or 0.0)
    cache_tables = _TABLE_FIELDS_CACHE.get("tables")
    if not isinstance(cache_tables, dict):
        cache_tables = {}

    ttl_seconds = 300
    if (now - cache_ts) > ttl_seconds or table_name not in cache_tables:
        schema = client.list_tables() or {}
        tables = schema.get("tables") or []
        parsed: Dict[str, set[str]] = {}
        for t in tables:
            name = (t or {}).get("name")
            if not isinstance(name, str) or not name.strip():
                continue
            fields = (t or {}).get("fields") or []
            field_names: set[str] = set()
            for f in fields:
                fn = (f or {}).get("name")
                if isinstance(fn, str) and fn.strip():
                    field_names.add(fn.strip())
            parsed[name] = field_names

        _TABLE_FIELDS_CACHE["ts"] = now
        _TABLE_FIELDS_CACHE["tables"] = parsed
        cache_tables = parsed

    field_names = cache_tables.get(table_name)
    if isinstance(field_names, set):
        return field_names
    return set()


def _resolve_existing_field(client: AirtableClient, table_name: str, candidates: List[str]) -> str:
    field_names = _get_table_field_names(client, table_name)
    if not field_names:
        return ""
    for cand in candidates:
        if cand in field_names:
            return cand
    lowered = {name.lower(): name for name in field_names}
    for cand in candidates:
        if cand.lower() in lowered:
            return lowered[cand.lower()]
    return ""


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def _ensure_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _append_linked_record_ids(existing: Any, new_ids: List[str]) -> List[str]:
    merged: List[str] = []
    for item in _ensure_list(existing):
        if isinstance(item, str) and item.strip():
            merged.append(item.strip())
    for item in new_ids:
        if isinstance(item, str) and item.strip():
            merged.append(item.strip())
    return list(dict.fromkeys(merged))


def _truncate_text(value: str, max_chars: int) -> str:
    text = _clean_text(value)
    if not text:
        return ""
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    clipped = text[:max_chars].rstrip()
    if clipped.endswith("..."):
        return clipped
    if max_chars >= 3:
        return (clipped[:-3].rstrip() + "...") if len(clipped) > 3 else "..."
    return clipped


def _normalize_hashtags(value: Any, *, limit: int) -> List[str]:
    tags: List[str] = []
    for item in _ensure_list(value):
        raw = _clean_text(item)
        if not raw:
            continue
        pieces = raw.replace("\n", " ").split()
        for piece in pieces:
            t = piece.strip().strip(",")
            if not t:
                continue
            if not t.startswith("#"):
                t = "#" + t
            if t == "#":
                continue
            tags.append(t)
    tags = list(dict.fromkeys(tags))
    if limit > 0:
        tags = tags[:limit]
    return tags


def _contains_spammy_phrases(text: str) -> bool:
    t = _clean_text(text).lower()
    if not t:
        return False
    blocked = [
        "full movie",
        "free hd",
        "streaming",
        "watch now",
        "download",
        "torrent",
        "pirated",
        "camrip",
    ]
    return any(b in t for b in blocked)


def _pillars_prompt(*, brand_name: str, vision: str, region: str, target_audience: str, services: List[str], products: List[str], count: int) -> str:
    services_text = ", ".join([_clean_text(s) for s in services if _clean_text(s)])
    products_text = ", ".join([_clean_text(p) for p in products if _clean_text(p)])
    count = int(count or 8)
    if count <= 0:
        count = 8
    count = min(20, max(3, count))
    return (
        "You are an expert brand strategist and visual art director. Return ONLY valid JSON.\n\n"
        "Generate a list of content pillars for this brand, including a distinct visual identity for each.\n"
        "Rules:\n"
        "- Keep pillar names short (2-5 words).\n"
        "- Make them distinct and actionable for social content.\n"
        "- Avoid generic words like 'General' or 'Misc'.\n"
        "- For each pillar, define an 'image_theme' and 'video_theme' that describes the overall aesthetic.\n"
        "- Define a 'tone' (e.g., Professional, Expressive, Minimalist, Energetic).\n"
        "- List specific 'styles_to_use' (e.g., Glassmorphism, Brutalist, Analog Film, Candid Photography).\n"
        f"- Return exactly {count} pillars.\n\n"
        f"Brand: {brand_name}\n"
        f"Vision: {vision}\n"
        f"Region: {region}\n"
        f"Target Audience: {target_audience}\n"
        f"Services: {services_text}\n"
        f"Products: {products_text}\n\n"
        "JSON schema:\n"
        "{\n"
        "  \"pillars\": [\n"
        "    {\n"
        "      \"name\": \"Pillar Name\",\n"
        "      \"image_theme\": \"Visual description of the image aesthetic\",\n"
        "      \"video_theme\": \"Aesthetic direction for video content\",\n"
        "      \"tone\": \"Professional|Expressive|Minimalist|Energetic\",\n"
        "      \"styles_to_use\": [\"Style 1\", \"Style 2\"]\n"
        "    }\n"
        "  ]\n"
        "}\n"
    )


def _generate_pillars_via_hf(*, brand_name: str, vision: str, region: str, target_audience: str, services: List[str], products: List[str], count: int) -> List[Dict[str, Any]]:
    prompt = _pillars_prompt(
        brand_name=brand_name,
        vision=vision,
        region=region,
        target_audience=target_audience,
        services=services,
        products=products,
        count=count,
    )
    hf_token = os.getenv("HUGGINGFACE_API_TOKEN", "")
    hf_model = os.getenv("HUGGINGFACE_MODEL_TEXT", "") or os.getenv("HUGGINGFACE_MODEL", "")

    try:
        generated = _hf_generate_json(prompt=prompt, token=hf_token, model=hf_model)
    except Exception:
        return []
    
    pillars = generated.get("pillars") if isinstance(generated, dict) else None
    if not isinstance(pillars, list):
        return []
    
    normalized: List[Dict[str, Any]] = []
    for item in pillars:
        if isinstance(item, dict):
            name = _clean_text(item.get("name"))
            if name:
                normalized.append({
                    "name": name,
                    "image_theme": _clean_text(item.get("image_theme")),
                    "video_theme": _clean_text(item.get("video_theme")),
                    "tone": _clean_text(item.get("tone")),
                    "styles_to_use": item.get("styles_to_use", [])
                })
        elif isinstance(item, str) and item.strip():
            normalized.append({"name": item.strip()})
            
    return normalized


def _draft_prompt(*, brand_name: str, topic: str, brief: str, platforms: List[str], pov: str, visual_context: Optional[Dict[str, Any]] = None) -> str:
    platforms_text = ", ".join(platforms)
    pov_text = _clean_text(pov)
    if not pov_text:
        pov_text = "General"
    
    visual_guide = ""
    if visual_context:
        image_theme = visual_context.get("image_theme", "")
        video_theme = visual_context.get("video_theme", "")
        tone = visual_context.get("tone", "")
        styles = ", ".join(visual_context.get("styles_to_use", []))
        visual_guide = (
            f"PILLAR VISUAL IDENTITY:\n"
            f"- Tone: {tone}\n"
            f"- Preferred Styles: {styles}\n"
            f"- Image Theme: {image_theme}\n"
            f"- Video Theme: {video_theme}\n\n"
        )

    return (
        "You are a world-class visual prompt engineer for Midjourney v6 and Runway Gen-3. "
        "Your goal is to generate high-fidelity, professional visual prompts that are NOT generic. "
        "Return ONLY valid JSON.\n\n"
        f"{visual_guide}"
        "VISUAL STYLE GUIDE (MANDATORY):\n"
        "- NEVER use generic words: 'AI', 'robot', 'futuristic', 'technology', 'office', 'laptop', 'chart', 'graph'.\n"
        "- USE concrete textures: 'brushed titanium', 'frosted obsidian glass', 'matte polymer', 'liquid mercury'.\n"
        "- USE specific lighting: 'volumetric twilight', '8pm blue hour', 'harsh top-down shadows', 'subsurface scattering'.\n"
        "- USE camera settings: '85mm f/1.2 macro', 'anamorphic wide angle', 'shallow depth of field', 'low-angle hero shot'.\n"
        "- USE artistic styles: 'Brutalist Minimalist', 'Glassmorphism', 'Candid Corporate Photography', 'Cyberpunk Noir'.\n\n"
        "Platform requirements:\n"
        "- Twitter / X: caption <= 280 chars, punchy.\n"
        "- LinkedIn: professional, value-forward.\n"
        "- Instagram: expressive, line breaks, hashtags.\n\n"
        f"Brand: {brand_name}\n"
        f"Topic: {topic}\n"
        f"Brief: {brief}\n"
        f"POV: {pov_text}\n\n"
        "Output JSON schema:\n"
        "{\n"
        "  \"post_title\": \"...\",\n"
        "  \"image_generation_prompt\": \"[Subject] [Action/Context], [Environment], [Lighting], [Camera], [Style] (Example: Macro shot of a single glowing amber fiber-optic thread weaving through dark obsidian glass, soft volumetric smoke, 100mm macro lens, photorealistic 8k)\",\n"
        "  \"video_generation_prompt\": \"[Camera Movement] [Subject Action] [Atmospheric Shift] (Example: Slow dynamic drone push-in toward a sleek matte-black monolith in a desert of white sand, transitioning from harsh noon sun to cool blue moonlight, 60fps cinematic)\",\n"
        "  \"caption\": \"...\",\n"
        "  \"hashtags\": [\"...\"],\n"
        "  \"cta\": \"...\"\n"
        "}\n"
    )


def _normalize_choice(value: Any, choices: set[str]) -> str:
    text = _clean_text(value)
    if not text:
        return ""
    for choice in choices:
        if text.lower() == choice.lower():
            return choice
    return ""


def _normalize_platforms(values: Any) -> List[str]:
    platforms: List[str] = []
    for item in _ensure_list(values):
        normalized = _normalize_choice(item, TARGET_PLATFORM_CHOICES)
        if normalized:
            platforms.append(normalized)
    return list(dict.fromkeys(platforms))


def _stub_generation(*, topic: str, platforms: List[str], content_type: str) -> Dict[str, Any]:
    return {
        "post_title": topic,
        "wow_factor_choice": "Value Bomb",
        "target_platforms": platforms,
        "content_type": content_type,
        "hook": f"{topic}: the 3-point breakdown you can use today",
        "script_body_copy": f"1) Context\n2) What changed\n3) What to do next\n\n(Stub output - Gemini unavailable)",
        "caption": f"Quick take on {topic}.\n\n(Stub output - Gemini unavailable)",
        "hashtags": ["#marketing", "#growth", "#strategy"],
        "cta": "Want a tailored version for your brand? Reply 'draft'.",
        "image_generation_prompt": f"Minimal modern illustration representing: {topic}",
        "video_generation_prompt": f"Short-form talking head outline for: {topic}",
    }


def _gemini_generate_json(*, prompt: str, api_key: str, model: str) -> Dict[str, Any]:
    if genai is None:
        raise RuntimeError("Gemini SDK not installed. Add dependency 'google-genai'.")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is not set")
    if not model:
        raise RuntimeError("Gemini model not provided")

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "temperature": 0.4,
        },
    )
    text = getattr(response, "text", None)
    if not text or not str(text).strip():
        raise RuntimeError("Gemini returned empty response")
    try:
        parsed = json.loads(str(text))
    except Exception as exc:
        raise RuntimeError(f"Gemini returned non-JSON output: {exc}")
    if not isinstance(parsed, dict):
        raise RuntimeError("Gemini JSON output was not an object")
    return parsed


class MediaGenerateRequest(BaseModel):
    generator_record_id: str
    media_type: str = "image"  # image|video
    provider: str = "runway"  # runway|banana

    generator_table: str = "03 — Content Generator"
    generator_image_prompt_field: str = "Image Generation Prompt"
    generator_video_prompt_field: str = "Video Generation Prompt"

    image_asset_url_field: str = "Image Asset URL"
    video_asset_url_field: str = "Video Asset URL"
    image_asset_status_field: str = "Image Asset Status"
    video_asset_status_field: str = "Video Asset Status"
    image_asset_provider_field: str = "Image Asset Provider"
    video_asset_provider_field: str = "Video Asset Provider"
    image_asset_job_id_field: str = "Image Asset Job ID"
    video_asset_job_id_field: str = "Video Asset Job ID"

    # If set, overrides the prompt stored in Airtable
    prompt_override: str = ""

    # If true, just writes status/provider to Airtable without calling any external API
    dry_run: bool = False

    runway_model: str = "gen4_image"
    runway_ratio: str = "1:1"
    runway_seed: Optional[int] = None


class AirtableAddMediaFieldsRequest(BaseModel):
    table_name: str = "03 — Content Generator"

    image_asset_url_field: str = "Image Asset URL"
    video_asset_url_field: str = "Video Asset URL"
    image_asset_status_field: str = "Image Asset Status"
    video_asset_status_field: str = "Video Asset Status"
    image_asset_provider_field: str = "Image Asset Provider"
    video_asset_provider_field: str = "Video Asset Provider"
    image_asset_job_id_field: str = "Image Asset Job ID"
    video_asset_job_id_field: str = "Video Asset Job ID"


def _safe_airtable_update_media_fields(
    *,
    client: AirtableClient,
    table: str,
    record_id: str,
    fields: Dict[str, Any],
) -> Dict[str, Any]:
    try:
        return client.update_record(table, record_id, fields)
    except Exception as exc:
        message = str(exc)
        retry_fields = dict(fields)
        removed_any = False
        for key in list(retry_fields.keys()):
            if "UNKNOWN_FIELD_NAME" in message and key in message:
                retry_fields.pop(key, None)
                removed_any = True
        if removed_any and retry_fields:
            return client.update_record(table, record_id, retry_fields)
        raise


def _banana_generate(*, prompt: str, media_type: str) -> Dict[str, Any]:
    base_url = os.getenv("BANANA_PRO_API_URL", "").strip()
    api_key = os.getenv("BANANA_PRO_API_KEY", "").strip()
    if not base_url:
        raise RuntimeError("BANANA_PRO_API_URL is not set")
    if not api_key:
        raise RuntimeError("BANANA_PRO_API_KEY is not set")

    resp = requests.post(
        base_url,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"prompt": prompt, "type": media_type},
        timeout=60,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"Banana Pro request failed ({resp.status_code}): {resp.text}")
    return resp.json() if resp.content else {}


def _runway_generate(
    *,
    prompt: str,
    media_type: str,
    model: str,
    ratio: str,
    seed: Optional[int],
) -> Dict[str, Any]:
    api_key = os.getenv("RUNWAY_API_KEY", "").strip()
    base_url = os.getenv("RUNWAY_API_BASE_URL", "https://api.runwayml.com").strip().rstrip("/")
    if not api_key:
        raise RuntimeError("RUNWAY_API_KEY is not set")

    # NOTE: This is a best-effort generic implementation. Runway endpoints vary by model/version.
    # The intent here is to support wiring + persistence; you can adjust paths/payloads to your exact Runway plan.
    path = os.getenv("RUNWAY_GENERATE_PATH", "/v1/generate")
    url = f"{base_url}{path}"

    payload: Dict[str, Any] = {
        "promptText": prompt,
        "model": model,
        "ratio": ratio,
    }
    if seed is not None:
        payload["seed"] = int(seed)

    resp = requests.post(
        url,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=60,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"Runway request failed ({resp.status_code}): {resp.text}")
    return resp.json() if resp.content else {}


def _hf_generate_json(*, prompt: str, token: str, model: str) -> Dict[str, Any]:
    if not token:
        raise RuntimeError("HUGGINGFACE_API_TOKEN is not set")
    if not model:
        raise RuntimeError("HUGGINGFACE_MODEL_TEXT is not set")

    # Add a global persona shift for ALL HF calls to enforce visual engineering and avoid generic 'AI' chat
    is_visual = any(kw in (prompt or "").lower() for kw in ("image_theme", "video_theme", "image_generation_prompt", "visual identity"))
    persona = "You are a world-class brand strategist and visual art director."
    if is_visual:
        persona = "You are a master AI visual engineer for Midjourney v6 and Runway Gen-3."

    enhanced_prompt = (
        "<|system|>\n"
        f"{persona} "
        "You create distinct, high-fidelity content with unique visual identities. "
        "CRITICAL: Never use generic words like 'AI', 'robot', or 'futuristic'. "
        "Describe specific textures (brushed titanium, obsidian glass), lighting (volumetric twilight, neon glow), and camera specs (85mm f/1.8 macro).\n"
        "Return ONLY valid JSON.\n"
        "<|user|>\n"
        f"{prompt}\n"
        "<|assistant|>\n"
    )

    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    payload = {
        "inputs": enhanced_prompt,
        "parameters": {
            "max_new_tokens": 1500,
            "return_full_text": False,
            "temperature": 0.7,
            "top_p": 0.9,
        },
    }

    try:
        from huggingface_hub import InferenceClient  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "Missing dependency 'huggingface_hub'. Install it (pip install huggingface-hub) and restart the server. "
            f"Import error: {exc}"
        )

    client = InferenceClient(model=model, token=token)
    text: str = ""
    last_error: Optional[Exception] = None

    # Prefer simple text_generation: works for most text-generation models on HF Inference.
    try:
        text = client.text_generation(
            enhanced_prompt,
            max_new_tokens=900,
            temperature=0.4,
            return_full_text=False,
        )
    except Exception as exc:
        last_error = exc

    # Fallback: if the backend expects chat-style, try chat_completion if available.
    if not text:
        try:
            completion = client.chat_completion(
                messages=[{"role": "user", "content": enhanced_prompt}],
                max_tokens=900,
                temperature=0.4,
            )
            choice0 = (completion.get("choices") or [{}])[0]
            msg = (choice0.get("message") or {})
            text = str(msg.get("content") or "")
        except Exception as exc:
            last_error = exc

    text = str(text).strip()
    if not text:
        raise RuntimeError(f"Hugging Face returned empty response. Last error: {last_error}")

    # Strip Markdown JSON fences
    if "```" in text:
        import re
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if match:
            text = match.group(1).strip()
        else:
            text = text.split("```")[1].strip()
            if text.lower().startswith("json"):
                text = text[4:].strip()

    def _try_parse_json(raw: str) -> Any:
        return json.loads(raw)

    def _try_parse_first_json_value(raw: str) -> Any:
        # Some models emit valid JSON followed by extra tokens / another JSON block.
        # Use raw_decode to parse the first JSON value and ignore trailing data.
        decoder = json.JSONDecoder()
        obj, _idx = decoder.raw_decode(raw.lstrip())
        return obj

    def _extract_first_json_object(raw: str) -> str:
        import re

        # Greedy match for a JSON object; best-effort repair when models add prose.
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            return ""
        return m.group(0).strip()

    def _parse_or_raise(raw_text: str) -> Any:
        try:
            try:
                return _try_parse_json(raw_text)
            except Exception:
                return _try_parse_first_json_value(raw_text)
        except Exception:
            extracted = _extract_first_json_object(raw_text)
            if extracted:
                try:
                    return _try_parse_json(extracted)
                except Exception:
                    return _try_parse_first_json_value(extracted)
            raise

    try:
        parsed = _parse_or_raise(text)
    except Exception as exc:
        repair_prompt = (
            "You are a strict JSON formatter. Convert the following content into a SINGLE valid JSON object "
            "matching the exact schema below. Output ONLY JSON, no prose.\n\n"
            "Schema:\n"
            "{\n"
            "  \"post_title\": \"...\",\n"
            "  \"wow_factor_choice\": \"Curiosity Gap|Social Proof|Contrarian Take|Value Bomb|Behind the Curtain|FOMO / Urgency\",\n"
            "  \"target_platforms\": [\"LinkedIn\", \"Instagram\", \"Twitter / X\"],\n"
            "  \"content_type\": \"Carousel|Reel / Short Video|Text / Thread|Image Post|Long-form Video|Story|Infographic\",\n"
            "  \"hook\": \"...\",\n"
            "  \"script_body_copy\": \"...\",\n"
            "  \"caption\": \"...\",\n"
            "  \"hashtags\": [\"...\"],\n"
            "  \"cta\": \"...\",\n"
            "  \"image_generation_prompt\": \"...\",\n"
            "  \"video_generation_prompt\": \"...\"\n"
            "}\n\n"
            "Content to fix (may be invalid JSON):\n"
            f"{text}\n"
        )
        repaired_text: str = ""
        try:
            repaired_text = client.text_generation(
                repair_prompt,
                max_new_tokens=900,
                temperature=0.0,
                return_full_text=False,
            )
        except Exception:
            repaired_text = ""

        repaired_text = str(repaired_text).strip()
        if not repaired_text:
            raise RuntimeError(f"Hugging Face returned non-JSON output: {exc}\nRaw output: {text[:200]}")
        try:
            parsed = _parse_or_raise(repaired_text)
            text = repaired_text
        except Exception as exc2:
            raise RuntimeError(f"Hugging Face returned non-JSON output: {exc2}\nRaw output: {repaired_text[:200]}")

    # Some models return a JSON *string* that contains a JSON object.
    if isinstance(parsed, str):
        inner = parsed.strip()
        if inner.startswith("{") and inner.endswith("}"):
            try:
                parsed = _try_parse_json(inner)
            except Exception:
                pass

    # Some models return a list of strings.
    if isinstance(parsed, list) and parsed and all(isinstance(x, str) for x in parsed):
        inner = str(parsed[0]).strip()
        if inner.startswith("{") and inner.endswith("}"):
            try:
                parsed = _try_parse_json(inner)
            except Exception:
                pass

    if isinstance(parsed, list):
        dict_items = [item for item in parsed if isinstance(item, dict)]
        if len(dict_items) == 1:
            return dict_items[0]
        if len(dict_items) > 1:
            # Best-effort: return the first object (models sometimes output multiple candidates)
            return dict_items[0]
        raise RuntimeError(f"Hugging Face JSON output was a list but contained no objects. Raw: {text[:200]}")

    if not isinstance(parsed, dict):
        raise RuntimeError(f"Hugging Face JSON output was not an object (type={type(parsed)}). Raw: {text[:200]}")
    return parsed


app = FastAPI(title="Social Automation Backend", version="0.1.0")
scheduler = BackgroundScheduler()
scheduler.start()


@app.post("/airtable/schema/add-media-fields")
def airtable_schema_add_media_fields(payload: AirtableAddMediaFieldsRequest) -> Dict[str, Any]:
    client = AirtableClient()

    try:
        tables_payload = client.list_tables() or {}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to list Airtable tables: {exc}")

    tables = tables_payload.get("tables", []) or []
    table_id: Optional[str] = None
    table_obj: Optional[Dict[str, Any]] = None
    for t in tables:
        if not isinstance(t, dict):
            continue
        if (t.get("name") or "").strip() == payload.table_name:
            table_id = t.get("id")
            table_obj = t
            break
    if not table_id:
        available = [t.get("name") for t in tables if isinstance(t, dict) and t.get("name")]
        raise HTTPException(
            status_code=400,
            detail=f"Table '{payload.table_name}' not found in base. Available: {available}",
        )

    schema_warning = ""
    existing_fields: List[Dict[str, Any]] = []
    try:
        schema = client.get_table_schema(table_id) or {}
        existing_fields = schema.get("fields", []) or []
    except Exception as exc:
        # Some Airtable tokens/plans return 404 for table schema reads even when list_tables works.
        # Fall back to the embedded fields returned by list_tables.
        schema_warning = str(exc)
        if isinstance(table_obj, dict):
            fields_from_list = table_obj.get("fields") or []
            if isinstance(fields_from_list, list):
                existing_fields = fields_from_list

    existing_names = {str(f.get("name")).strip() for f in existing_fields if isinstance(f, dict) and f.get("name")}

    desired = [
        (payload.image_asset_url_field, {"name": payload.image_asset_url_field, "type": "url"}),
        (payload.video_asset_url_field, {"name": payload.video_asset_url_field, "type": "url"}),
        (payload.image_asset_status_field, {"name": payload.image_asset_status_field, "type": "singleLineText"}),
        (payload.video_asset_status_field, {"name": payload.video_asset_status_field, "type": "singleLineText"}),
        (payload.image_asset_provider_field, {"name": payload.image_asset_provider_field, "type": "singleLineText"}),
        (payload.video_asset_provider_field, {"name": payload.video_asset_provider_field, "type": "singleLineText"}),
        (payload.image_asset_job_id_field, {"name": payload.image_asset_job_id_field, "type": "singleLineText"}),
        (payload.video_asset_job_id_field, {"name": payload.video_asset_job_id_field, "type": "singleLineText"}),
    ]

    created: List[str] = []
    skipped: List[str] = []
    errors: Dict[str, str] = {}

    for name, field_def in desired:
        clean_name = str(name).strip()
        if not clean_name:
            continue
        if clean_name in existing_names:
            skipped.append(clean_name)
            continue
        try:
            client.create_field(table_id, field_def)
            created.append(clean_name)
            existing_names.add(clean_name)
        except Exception as exc:
            errors[clean_name] = str(exc)

    return {
        "ok": True,
        "table_name": payload.table_name,
        "table_id": table_id,
        "created": created,
        "skipped": skipped,
        "errors": errors,
        "schema_warning": schema_warning,
    }


@app.post("/media/generate")
def media_generate(payload: MediaGenerateRequest) -> Dict[str, Any]:
    client = AirtableClient()

    media_type = _clean_text(payload.media_type).lower() or "image"
    if media_type not in {"image", "video"}:
        raise HTTPException(status_code=400, detail="media_type must be 'image' or 'video'")

    provider = _clean_text(payload.provider).lower() or "runway"
    if provider not in {"runway", "banana"}:
        raise HTTPException(status_code=400, detail="provider must be 'runway' or 'banana'")

    try:
        record = client.get_record(payload.generator_table, payload.generator_record_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to load generator record: {exc}")

    fields = (record or {}).get("fields", {}) or {}
    prompt_value = _clean_text(payload.prompt_override)
    if not prompt_value:
        prompt_field = payload.generator_image_prompt_field if media_type == "image" else payload.generator_video_prompt_field
        prompt_value = _clean_text(fields.get(prompt_field))
    if not prompt_value:
        raise HTTPException(status_code=400, detail="Missing prompt (no prompt_override and prompt field empty)")

    url_field = payload.image_asset_url_field if media_type == "image" else payload.video_asset_url_field
    status_field = payload.image_asset_status_field if media_type == "image" else payload.video_asset_status_field
    provider_field = payload.image_asset_provider_field if media_type == "image" else payload.video_asset_provider_field
    job_id_field = payload.image_asset_job_id_field if media_type == "image" else payload.video_asset_job_id_field

    if payload.dry_run:
        try:
            updated = _safe_airtable_update_media_fields(
                client=client,
                table=payload.generator_table,
                record_id=payload.generator_record_id,
                fields={
                    status_field: "Dry Run",
                    provider_field: provider,
                },
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to update generator record: {exc}")
        return {"ok": True, "provider": provider, "media_type": media_type, "dry_run": True, "record": updated}

    try:
        if provider == "banana":
            resp = _banana_generate(prompt=prompt_value, media_type=media_type)
        else:
            runway_model = _clean_text(payload.runway_model) or "gen4_image"
            runway_ratio = _clean_text(payload.runway_ratio) or "1:1"
            resp = _runway_generate(
                prompt=prompt_value,
                media_type=media_type,
                model=runway_model,
                ratio=runway_ratio,
                seed=payload.runway_seed,
            )
    except Exception as exc:
        try:
            _safe_airtable_update_media_fields(
                client=client,
                table=payload.generator_table,
                record_id=payload.generator_record_id,
                fields={status_field: f"Failed: {str(exc)[:180]}", provider_field: provider},
            )
        except Exception:
            pass
        raise HTTPException(status_code=400, detail=f"Media generation failed: {exc}")

    asset_url = _clean_text(resp.get("asset_url") or resp.get("url") or resp.get("output_url"))
    job_id = _clean_text(resp.get("job_id") or resp.get("id") or resp.get("task_id"))
    status = _clean_text(resp.get("status") or ("Completed" if asset_url else "Queued"))

    update: Dict[str, Any] = {status_field: status, provider_field: provider}
    if asset_url:
        update[url_field] = asset_url
    if job_id:
        update[job_id_field] = job_id

    try:
        updated = _safe_airtable_update_media_fields(
            client=client,
            table=payload.generator_table,
            record_id=payload.generator_record_id,
            fields=update,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Media generated but failed to update Airtable: {exc}")

    return {
        "ok": True,
        "provider": provider,
        "media_type": media_type,
        "job_id": job_id,
        "asset_url": asset_url,
        "status": status,
        "record": updated,
    }

# Global config for automated runs
AUTOMATION_CONFIG = {
    "enabled": False,
    "interval_hours": 24,
    "last_run": None,
    "brand_payload": None
}


class ResearchRunRequest(BaseModel):
    brand_name: str
    vision: str
    region: str = ""
    target_audience: str = ""
    demographics: str = ""
    services: List[str] = Field(default_factory=list)
    products: List[str] = Field(default_factory=list)

    # Relevance tuning
    min_relevance_score: float = 2.0
    blocked_keywords: List[str] = Field(default_factory=list)
    blocked_domains: List[str] = Field(default_factory=list)

    pillars_table: str = "01 — Content Pillars"
    pillars_name_field: str = "Name"

    # Optional: where to save outputs
    save_trends: bool = False
    trends_table: str = "02 — Researcher"

    max_trends_to_save: int = 20

    # Field mapping for trends table
    trend_topic_field: str = "Topic / Trend"
    trend_type_field: str = "Research Type"
    trend_source_platform_field: str = "Source Platform"
    trend_score_field: str = "Trend Score (1–10)"
    trend_geo_field: str = "Target Geography"
    trend_demo_field: str = "Target Demographic"
    trend_linked_pillar_field: str = "Linked Pillar"
    trend_notes_field: str = "Brief / Notes"

    trend_brief_status_field: str = "Brief Status"
    trend_brief_status_value_new: str = "New"


class SendToGeneratorRequest(BaseModel):
    research_record_id: str

    research_table: str = "02 — Researcher"
    generator_table: str = "03 — Content Generator"

    # Link fields
    research_to_generator_link_field: str = "03 — Content Generator"
    generator_to_research_link_field: str = "Linked Research"

    # Generator content fields
    generator_topic_field: str = "Post Title"
    generator_brief_field: str = "Script / Body Copy"
    generator_pillar_link_field: str = "Linked Pillar"
    generator_status_field: str = "Content Status"
    generator_status_value: str = "Draft"

    research_brief_status_field: str = "Brief Status"
    research_brief_status_value_sent: str = "Sent to Generator"


class GeneratorGenerateRequest(BaseModel):
    generator_record_id: str

    generator_table: str = "03 — Content Generator"
    brand_name: str = ""
    pov: str = ""

    post_title_field: str = "Post Title"
    wow_factor_field: str = "Wow Factor"
    target_platform_field: str = "Target Platform"
    content_type_field: str = "Content Type"
    hook_field: str = "Hook"
    script_field: str = "Script / Body Copy"
    caption_field: str = "Caption"
    hashtags_field: str = "Hashtags"
    image_prompt_field: str = "Image Generation Prompt"
    video_prompt_field: str = "Video Generation Prompt"
    cta_field: str = "CTA"

    generator_pillar_link_field: str = "Linked Pillar"
    generator_status_field: str = "Content Status"
    generator_status_value: str = "In Review"

    platforms: List[str] = Field(default_factory=lambda: ["LinkedIn", "Twitter / X", "Instagram"])
    content_type: str = "Text / Thread"

    regenerate_fields: List[str] = Field(default_factory=list)

    # If true, skip Gemini call and generate a deterministic stub payload (useful while quotas/keys are being arranged)
    dry_run: bool = False

    # LLM provider override. If empty, uses TEXT_LLM_PROVIDER env (default: gemini)
    # Allowed: gemini|hf
    provider: str = ""
    hf_model: str = ""


class SchedulerCreateRequest(BaseModel):
    generator_record_id: str

    scheduler_table: str = "04 — Scheduler & Approval"
    generator_table: str = "03 — Content Generator"

    scheduler_post_title_field: str = "Post Title"
    scheduler_linked_content_field: str = "Linked Content"
    scheduler_publish_platform_field: str = "Publish Platform"
    scheduler_approval_status_field: str = "Approval Status"
    scheduler_approval_status_value: str = "Draft"

    scheduler_pillar_link_field: str = ""
    scheduler_brand_field: str = ""

    generator_post_title_field: str = "Post Title"
    generator_target_platform_field: str = "Target Platform"
    generator_scheduler_link_field: str = "04 — Scheduler & Approval"

    generator_pillar_link_field: str = "Linked Pillar"
    generator_brand_field: str = "Brand"

    generator_linked_research_field: str = "Linked Research"
    research_table: str = "02 — Researcher"
    research_brief_status_field: str = "Brief Status"
    research_brief_status_value_used: str = "Used"


class AnalyticsUpsertRequest(BaseModel):
    generator_record_id: str
    platform: str
    published_date: str

    analytics_table: str = "05 — Analytics"
    generator_table: str = "03 — Content Generator"

    analytics_post_title_field: str = "Post Title"
    analytics_linked_content_field: str = "Linked Content"
    analytics_platform_field: str = "Platform"
    analytics_published_date_field: str = "Published Date"

    analytics_pillar_link_field: str = ""
    analytics_brand_field: str = ""

    analytics_impressions_field: str = "Impressions"
    analytics_reach_field: str = "Reach"
    analytics_likes_field: str = "Likes"
    analytics_comments_field: str = "Comments"
    analytics_shares_field: str = "Shares / Reposts"
    analytics_saves_field: str = "Saves"
    analytics_link_clicks_field: str = "Link Clicks"
    analytics_engagement_rate_field: str = "Engagement Rate (%)"
    analytics_follower_change_field: str = "Follower Change"
    analytics_performance_rating_field: str = "Performance Rating"
    analytics_insights_field: str = "Insights / Notes"

    impressions: Optional[float] = None
    reach: Optional[float] = None
    likes: Optional[float] = None
    comments: Optional[float] = None
    shares: Optional[float] = None
    saves: Optional[float] = None
    link_clicks: Optional[float] = None
    engagement_rate: Optional[float] = None
    follower_change: Optional[float] = None
    performance_rating: str = ""
    insights: str = ""

    generator_post_title_field: str = "Post Title"
    generator_analytics_link_field: str = "05 — Analytics"

    generator_pillar_link_field: str = "Linked Pillar"
    generator_brand_field: str = "Brand"


class AdminWipeAirtableRequest(BaseModel):
    confirm: str
    tables: List[str] = Field(
        default_factory=lambda: [
            "01 — Content Pillars",
            "02 — Researcher",
            "03 — Content Generator",
            "04 — Scheduler & Approval",
            "05 — Analytics",
        ]
    )
    dry_run: bool = False
    max_records_per_table: int = 10000


class WorkflowBootstrapRunRequest(BaseModel):
    brand_name: str
    vision: str
    region: str = ""
    target_audience: str = ""
    demographics: str = ""
    services: List[str] = Field(default_factory=list)
    products: List[str] = Field(default_factory=list)

    manual_pillars: List[str] = Field(default_factory=list)

    pillars_table: str = "01 — Content Pillars"
    pillars_name_field: str = "Name"
    pillar_count: int = 8

    save_pillars: bool = True

    min_relevance_score: float = 2.0
    blocked_keywords: List[str] = Field(default_factory=list)
    blocked_domains: List[str] = Field(default_factory=list)

    trends_table: str = "02 — Researcher"
    save_trends: bool = True
    max_trends_to_save: int = 20

    auto_create_generators: bool = True
    max_generators: int = 6
    auto_generate_content: bool = True
    auto_send_to_scheduler: bool = False

    platforms: List[str] = Field(default_factory=lambda: ["LinkedIn"])
    provider: str = "hf"
    pov: str = ""

    dry_run: bool = False


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"ok": True}


@app.get("/debug/env")
def debug_env() -> Dict[str, Any]:
    def is_set(name: str) -> bool:
        value = os.getenv(name, "")
        return bool(value and str(value).strip())

    return {
        "TEXT_LLM_PROVIDER": os.getenv("TEXT_LLM_PROVIDER", ""),
        "GOOGLE_API_KEY_set": is_set("GOOGLE_API_KEY"),
        "GEMINI_MODEL_TEXT_set": is_set("GEMINI_MODEL_TEXT"),
        "HUGGINGFACE_API_TOKEN_set": is_set("HUGGINGFACE_API_TOKEN"),
        "HUGGINGFACE_MODEL_set": is_set("HUGGINGFACE_MODEL"),
        "HUGGINGFACE_MODEL_TEXT_set": is_set("HUGGINGFACE_MODEL_TEXT"),
        "AIRTABLE_TOKEN_set": is_set("AIRTABLE_TOKEN"),
        "AIRTABLE_BASE_ID_set": is_set("AIRTABLE_BASE_ID"),
    }


@app.get("/airtable/schema")
def airtable_schema() -> Dict[str, Any]:
    client = AirtableClient()
    return client.list_tables()


@app.post("/admin/wipe-airtable")
def admin_wipe_airtable(payload: AdminWipeAirtableRequest) -> Dict[str, Any]:
    if _clean_text(payload.confirm) != "WIPE ALL 5 TABLES: YES":
        raise HTTPException(
            status_code=400,
            detail="Invalid confirm string. Set confirm='WIPE ALL 5 TABLES: YES' to proceed.",
        )

    client = AirtableClient()
    results: Dict[str, Any] = {"dry_run": bool(payload.dry_run), "tables": {}}

    for table in payload.tables:
        table_name = _clean_text(table)
        if not table_name:
            continue
        try:
            records = client.list_records(table_name, fields=[], max_records=payload.max_records_per_table)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to list records for table '{table_name}': {exc}")

        record_ids = [r.get("id") for r in records if isinstance(r, dict) and r.get("id")]
        if payload.dry_run:
            results["tables"][table_name] = {"found": len(record_ids), "deleted": 0}
            continue

        deleted_count = 0
        try:
            if record_ids:
                deleted = client.delete_records(table_name, record_ids)
                deleted_records = deleted.get("records") or []
                deleted_count = len(deleted_records)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to delete records for table '{table_name}': {exc}")

        results["tables"][table_name] = {"found": len(record_ids), "deleted": deleted_count}

    return {"ok": True, **results}


def run_automated_workflow():
    if not AUTOMATION_CONFIG["enabled"] or not AUTOMATION_CONFIG["brand_payload"]:
        return
    
    print(f"[{datetime.now()}] Starting scheduled workflow run...")
    try:
        # Re-use the bootstrap logic
        payload = WorkflowBootstrapRequest(**AUTOMATION_CONFIG["brand_payload"])
        workflow_bootstrap_and_run(payload)
        AUTOMATION_CONFIG["last_run"] = datetime.now().isoformat()
        print(f"[{datetime.now()}] Scheduled workflow completed successfully.")
    except Exception as e:
        print(f"[{datetime.now()}] Scheduled workflow failed: {e}")

class AutomationSettings(BaseModel):
    enabled: bool
    interval_hours: int = 24
    brand_payload: Optional[Dict[str, Any]] = None

@app.post("/automation/config")
def update_automation_config(settings: AutomationSettings):
    AUTOMATION_CONFIG["enabled"] = settings.enabled
    AUTOMATION_CONFIG["interval_hours"] = settings.interval_hours
    if settings.brand_payload:
        AUTOMATION_CONFIG["brand_payload"] = settings.brand_payload
    
    # Update scheduler
    scheduler.remove_all_jobs()
    if AUTOMATION_CONFIG["enabled"]:
        scheduler.add_job(
            run_automated_workflow,
            trigger=CronTrigger(hour=f"*/{AUTOMATION_CONFIG['interval_hours']}"),
            id="workflow_job"
        )
    
    return {"status": "success", "config": AUTOMATION_CONFIG}

@app.get("/automation/status")
def get_automation_status():
    return AUTOMATION_CONFIG

@app.post("/workflow/bootstrap-and-run")
def workflow_bootstrap_and_run(payload: WorkflowBootstrapRunRequest) -> Dict[str, Any]:
    client = AirtableClient()

    brand_name = _clean_text(payload.brand_name)
    vision = _clean_text(payload.vision)
    if not brand_name:
        raise HTTPException(status_code=400, detail="brand_name is required")
    if not vision:
        raise HTTPException(status_code=400, detail="vision is required")

    platforms = _normalize_platforms(payload.platforms)
    if not platforms:
        platforms = ["LinkedIn"]

    generated_pillars: List[Dict[str, Any]] = []
    if payload.manual_pillars:
        # If user provided manual pillars, generate themes for them
        for name in payload.manual_pillars:
            pillar_context_prompt = (
                f"Pillar: {name}\n"
                f"Brand: {payload.brand_name}\n"
                f"Vision: {payload.vision}\n"
                "Task: Return a JSON object with visual identity for this pillar.\n"
                "Rules:\n"
                "- NEVER use generic words like 'AI', 'robot', or 'futuristic'.\n"
                "- Use specific artistic styles (e.g. Glassmorphism, Brutalist, Analog Film).\n"
                "- Describe specific textures, lighting, and camera settings.\n"
                "JSON schema:\n"
                "{\n"
                "  \"image_theme\": \"...\",\n"
                "  \"video_theme\": \"...\",\n"
                "  \"tone\": \"Professional|Expressive|Minimalist|Energetic\",\n"
                "  \"styles_to_use\": [\"Style 1\", \"Style 2\"]\n"
                "}"
            )
            try:
                # Use _hf_generate_json helper which has the system persona
                theme_data = _hf_generate_json(
                    prompt=pillar_context_prompt, 
                    token=os.getenv("HUGGINGFACE_API_TOKEN", ""), 
                    model=os.getenv("HUGGINGFACE_MODEL_TEXT", "") or os.getenv("HUGGINGFACE_MODEL", "")
                )
                generated_pillars.append({
                    "name": name,
                    "image_theme": theme_data.get("image_theme", ""),
                    "video_theme": theme_data.get("video_theme", ""),
                    "tone": theme_data.get("tone", "Professional"),
                    "styles_to_use": theme_data.get("styles_to_use", [])
                })
            except Exception as e:
                print(f"Error generating theme for manual pillar '{name}': {e}")
                generated_pillars.append({"name": name, "image_theme": "", "video_theme": "", "tone": "Professional", "styles_to_use": []})
    else:
        # Auto-generate pillars with themes
        generated_pillars = _generate_pillars_via_hf(
            brand_name=brand_name,
            vision=vision,
            region=payload.region,
            target_audience=payload.target_audience,
            services=payload.services,
            products=payload.products,
            count=payload.pillar_count,
        )

    if not generated_pillars:
        # Fallback if generation failed
        fallback_names = [
            "Positioning & Differentiation",
            "Customer Pain Points",
            "How-To & Playbooks",
            "Case Studies & Wins",
            "Tools & Templates",
            "Industry Trends",
            "Behind the Scenes",
            "Founder Lessons",
        ][: max(3, min(20, int(payload.pillar_count or 8)))]
        generated_pillars = [{"name": n, "image_theme": "Modern minimalist", "tone": "Professional", "styles_to_use": ["Corporate"]} for n in fallback_names]

    pillars: List[str] = [p.get("name", "") for p in generated_pillars if isinstance(p, dict) and _clean_text(p.get("name"))]
    pillars_created_ids: List[str] = []

    if payload.save_pillars:
        pillars_brand_field = _resolve_existing_field(client, payload.pillars_table, ["Brand", "Client", "Account"])
        records_to_create: List[Dict[str, Any]] = []
        for pillar in generated_pillars:
            fields = {
                payload.pillars_name_field: pillar["name"],
                "Image Theme": pillar.get("image_theme") or "",
                "Video Theme": pillar.get("video_theme") or "",
                "Tone": pillar.get("tone") or "Professional",
                "Styles": ", ".join(pillar.get("styles_to_use", [])) if isinstance(pillar.get("styles_to_use"), list) else (pillar.get("styles_to_use") or ""),
            }
            if pillars_brand_field and (payload.brand_name or "").strip():
                fields[pillars_brand_field] = payload.brand_name
            records_to_create.append({"fields": fields})
        
        try:
            # Create records and ensure we have the IDs
            created_resp = client.create_records(payload.pillars_table, records_to_create)
            created_records = (created_resp or {}).get("records") or []
            if isinstance(created_records, list):
                pillars_created_ids = [r.get("id") for r in created_records if isinstance(r, dict) and r.get("id")]
            # Re-fetch only what we need to verify creation
            pillar_records = client.list_records(payload.pillars_table, max_records=500)
        except Exception as exc:
            print(f"Error saving enriched pillars: {exc}")
            # Fallback: if custom fields fail, try just the Name and Brand
            minimal_records: List[Dict[str, Any]] = []
            for p in generated_pillars:
                mf: Dict[str, Any] = {payload.pillars_name_field: p["name"]}
                if pillars_brand_field and (payload.brand_name or "").strip():
                    mf[pillars_brand_field] = payload.brand_name
                minimal_records.append({"fields": mf})
            created_resp = client.create_records(payload.pillars_table, minimal_records)
            created_records = (created_resp or {}).get("records") or []
            if isinstance(created_records, list):
                pillars_created_ids = [r.get("id") for r in created_records if isinstance(r, dict) and r.get("id")]
            pillar_records = client.list_records(payload.pillars_table, max_records=500)

    # 2) Run research and save trends
    research_payload = ResearchRunRequest(
        brand_name=brand_name,
        vision=vision,
        region=payload.region,
        target_audience=payload.target_audience,
        demographics=payload.demographics,
        services=payload.services,
        products=payload.products,
        min_relevance_score=payload.min_relevance_score,
        blocked_keywords=payload.blocked_keywords,
        blocked_domains=payload.blocked_domains,
        save_trends=payload.save_trends,
        trends_table=payload.trends_table,
        max_trends_to_save=payload.max_trends_to_save,
    )
    dashboard = run_research(research_payload)
    saved_trend_ids = ((dashboard.get("airtable_save") or {}).get("record_ids")) or []
    if not isinstance(saved_trend_ids, list):
        saved_trend_ids = []
    saved_trend_ids = [rid for rid in saved_trend_ids if isinstance(rid, str) and rid.strip()]

    # 3) Auto-create generator records (top N trends)
    generator_ids: List[str] = []
    generated_ids: List[str] = []
    scheduler_ids: List[str] = []
    errors: List[Dict[str, Any]] = []

    if payload.auto_create_generators and saved_trend_ids:
        max_generators = int(payload.max_generators or 0)
        if max_generators <= 0:
            max_generators = 6
        max_generators = min(50, max_generators)
        for rid in saved_trend_ids[:max_generators]:
            try:
                sent = send_to_generator(SendToGeneratorRequest(research_record_id=rid))
                gen_id = _clean_text(sent.get("generator_record_id"))
                if gen_id:
                    generator_ids.append(gen_id)
            except Exception as exc:
                errors.append({"step": "send_to_generator", "research_record_id": rid, "error": str(exc)})

    # 4) Auto-generate content drafts
    if payload.auto_generate_content and generator_ids:
        for gen_id in generator_ids:
            try:
                out = generator_generate(
                    GeneratorGenerateRequest(
                        generator_record_id=gen_id,
                        provider=payload.provider,
                        dry_run=payload.dry_run,
                        platforms=platforms,
                        brand_name=brand_name,
                        pov=payload.pov,
                    )
                )
                if out.get("ok"):
                    generated_ids.append(gen_id)
            except Exception as exc:
                errors.append({"step": "generator_generate", "generator_record_id": gen_id, "error": str(exc)})

    # 5) Optionally send to scheduler
    if payload.auto_send_to_scheduler and generator_ids:
        for gen_id in generator_ids:
            try:
                out = generator_send_to_scheduler(SchedulerCreateRequest(generator_record_id=gen_id))
                sched_id = _clean_text(out.get("scheduler_record_id"))
                if sched_id:
                    scheduler_ids.append(sched_id)
            except Exception as exc:
                errors.append({"step": "send_to_scheduler", "generator_record_id": gen_id, "error": str(exc)})

    return {
        "ok": True,
        "dry_run": bool(payload.dry_run),
        "brand_name": brand_name,
        "pillars": pillars,
        "pillars_table": payload.pillars_table,
        "pillars_created_record_ids": pillars_created_ids,
        "research": {"saved_trend_ids": saved_trend_ids, "count": len(saved_trend_ids)},
        "generators": {"created_generator_ids": generator_ids, "count": len(generator_ids)},
        "generated": {"generator_ids": generated_ids, "count": len(generated_ids)},
        "scheduler": {"scheduler_record_ids": scheduler_ids, "count": len(scheduler_ids)},
        "errors": errors,
        "dashboard": dashboard,
    }


@app.get("/pillars")
def list_pillars(
    table: str = "01 — Content Pillars",
    name_field: str = "Name",
    max_records: int = 500,
) -> Dict[str, Any]:
    client = AirtableClient()
    try:
        records = client.list_records(table, fields=[name_field], max_records=max_records)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    pillars = []
    for record in records:
        fields = record.get("fields", {})
        value = fields.get(name_field)
        if isinstance(value, str) and value.strip():
            pillars.append(value.strip())

    pillars = sorted(list(dict.fromkeys(pillars)))
    return {"table": table, "count": len(pillars), "pillars": pillars}


@app.post("/research/run")
def run_research(payload: ResearchRunRequest) -> Dict[str, Any]:
    client = AirtableClient()

    # Pull pillar names dynamically (not hardcoded)
    try:
        pillar_records = client.list_records(payload.pillars_table, fields=[payload.pillars_name_field], max_records=500)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to load pillars: {exc}")

    pillar_names: List[str] = []
    pillar_id_by_name: Dict[str, str] = {}
    for record in pillar_records:
        fields = record.get("fields", {})
        value = fields.get(payload.pillars_name_field)
        if isinstance(value, str) and value.strip():
            name = value.strip()
            pillar_names.append(name)
            if record.get("id"):
                pillar_id_by_name[name] = record["id"]

    ctx = BrandContext(
        brand_name=payload.brand_name,
        vision=payload.vision,
        services=payload.services,
        products=payload.products,
        region=payload.region,
        target_audience=payload.target_audience,
        demographics=payload.demographics,
        perspective_keywords=[],
    )

    llm = None
    hf_token = os.getenv("HUGGINGFACE_API_TOKEN", "")
    hf_model = os.getenv("HUGGINGFACE_MODEL", "")
    if hf_token and hf_model:
        llm = {"token": hf_token, "model": hf_model}

    api_keys = {
        "serper": os.getenv("SERPER_API_KEY", ""),
        "exa": os.getenv("EXA_API_KEY", ""),
        "newsapi": os.getenv("NEWSAPI_API_KEY", "") or os.getenv("NEWSAPI_KEY", ""),
        "instagram": os.getenv("INSTAGRAM_API_KEY", ""),
    }

    dashboard = run_research_dashboard(
        ctx,
        pillars=pillar_names,
        llm=llm,
        api_keys=api_keys,
        instagram_base_url=os.getenv("INSTAGRAM_API_URL", ""),
        min_relevance_score=payload.min_relevance_score,
        blocked_keywords=payload.blocked_keywords,
        blocked_domains=payload.blocked_domains,
    )

    if payload.save_trends:
        records_to_create: List[Dict[str, Any]] = []
        trend_cards = dashboard.get("trend_cards", []) or []
        if not trend_cards:
            dashboard["airtable_save"] = {
                "table": payload.trends_table,
                "created": 0,
                "record_ids": [],
                "skipped": "No trend cards to save",
            }
            return dashboard

        max_to_save = int(payload.max_trends_to_save or 20)
        if max_to_save <= 0:
            max_to_save = 20
        max_to_save = min(200, max_to_save)
        for card in trend_cards[:max_to_save]:
            samples = card.get("sample_results", [])
            urls = [sample.get("url", "") for sample in samples if isinstance(sample, dict) and sample.get("url")]
            sources = [sample.get("source", "") for sample in samples if isinstance(sample, dict) and sample.get("source")]

            mapped_sources = []
            for source in sources:
                mapped = SOURCE_PLATFORM_MAP.get(str(source).lower())
                if mapped:
                    mapped_sources.append(mapped)
            mapped_sources = list(dict.fromkeys(mapped_sources))[:10]

            linked_pillar_ids: List[str] = []
            recommended = card.get("recommended_pillars") or []
            if isinstance(recommended, list):
                for pillar_name in recommended:
                    if not pillar_name:
                        continue
                    record_id = pillar_id_by_name.get(pillar_name.strip())
                    if record_id:
                        linked_pillar_ids.append(record_id)
            elif isinstance(recommended, str) and recommended.strip():
                record_id = pillar_id_by_name.get(recommended.strip())
                if record_id:
                    linked_pillar_ids.append(record_id)

            # Airtable linked-record fields reject duplicate record IDs.
            if linked_pillar_ids:
                linked_pillar_ids = list(dict.fromkeys(linked_pillar_ids))

            # Airtable expects select/multi-select values as strings and linked records as record IDs
            new_status = _normalize_choice(payload.trend_brief_status_value_new, BRIEF_STATUS_CHOICES) or "New"
            fields: Dict[str, Any] = {
                payload.trend_topic_field: card.get("topic_title"),
                payload.trend_type_field: "General Trend",
                payload.trend_source_platform_field: mapped_sources,
                payload.trend_score_field: clamp(float(card.get("trend_score") or 1.0), 1.0, 10.0),
                payload.trend_geo_field: payload.region or "",
                payload.trend_demo_field: payload.demographics or "",
                payload.trend_notes_field: "\n".join(urls),
                payload.trend_brief_status_field: new_status,
            }
            if linked_pillar_ids:
                fields[payload.trend_linked_pillar_field] = linked_pillar_ids

            records_to_create.append({"fields": fields})

        try:
            created = client.create_records(payload.trends_table, records_to_create)
            created_records = created.get("records", [])
            dashboard["airtable_save"] = {
                "table": payload.trends_table,
                "created": len(created_records),
                "record_ids": [record.get("id") for record in created_records if isinstance(record, dict) and record.get("id")],
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to save trends: {exc}")

    return dashboard


@app.post("/research/send-to-generator")
def send_to_generator(payload: SendToGeneratorRequest) -> Dict[str, Any]:
    client = AirtableClient()

    try:
        research = client.get_record(payload.research_table, payload.research_record_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to load research record: {exc}")

    research_fields = (research or {}).get("fields", {}) or {}
    topic = research_fields.get("Topic / Trend") or research_fields.get("Topic") or ""
    brief = research_fields.get("Brief / Notes") or research_fields.get("Brief") or ""
    linked_pillar = research_fields.get("Linked Pillar")

    topic = _clean_text(topic)
    brief = _clean_text(brief)
    if not topic:
        raise HTTPException(status_code=400, detail="Research record is missing a Topic / Trend value")

    generator_fields: Dict[str, Any] = {
        payload.generator_topic_field: topic,
        payload.generator_brief_field: brief,
    }
    if payload.generator_status_field and payload.generator_status_value:
        generator_fields[payload.generator_status_field] = payload.generator_status_value
    if payload.generator_pillar_link_field and linked_pillar:
        generator_fields[payload.generator_pillar_link_field] = linked_pillar
    if payload.generator_to_research_link_field:
        generator_fields[payload.generator_to_research_link_field] = [payload.research_record_id]

    try:
        created = client.create_records(payload.generator_table, [{"fields": generator_fields}])
        created_records = created.get("records", [])
        if not created_records:
            raise RuntimeError("No generator record created")
        generator_record_id = created_records[0].get("id")
        if not generator_record_id:
            raise RuntimeError("Created generator record missing id")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to create generator record: {exc}")

    try:
        # Append semantics to avoid overwriting existing generator links
        existing = client.get_record(payload.research_table, payload.research_record_id)
        existing_links = (existing.get("fields", {}) or {}).get(payload.research_to_generator_link_field)
        merged_links = _append_linked_record_ids(existing_links, [generator_record_id])
        updates: Dict[str, Any] = {payload.research_to_generator_link_field: merged_links}
        sent_status = _normalize_choice(payload.research_brief_status_value_sent, BRIEF_STATUS_CHOICES)
        if sent_status:
            updates[payload.research_brief_status_field] = sent_status
        client.update_record(payload.research_table, payload.research_record_id, updates)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to link generator record back to research: {exc}")

    return {
        "ok": True,
        "research_table": payload.research_table,
        "research_record_id": payload.research_record_id,
        "generator_table": payload.generator_table,
        "generator_record_id": generator_record_id,
    }
@app.post("/generator/generate")
def generator_generate(payload: GeneratorGenerateRequest) -> Dict[str, Any]:
    client = AirtableClient()

    try:
        generator = client.get_record(payload.generator_table, payload.generator_record_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to load generator record: {exc}")

    fields = (generator or {}).get("fields", {}) or {}

    post_title = _clean_text(fields.get(payload.post_title_field))
    hook = _clean_text(fields.get(payload.hook_field))
    script_body = _clean_text(fields.get(payload.script_field))
    caption = _clean_text(fields.get(payload.caption_field))
    cta = _clean_text(fields.get(payload.cta_field))
    brief_parts = [part for part in (hook, script_body, caption, cta) if part]
    brief = "\n\n".join(brief_parts)
    topic = post_title
    if not topic:
        raise HTTPException(status_code=400, detail=f"Generator record missing '{payload.post_title_field}'")

    brand_name = _clean_text(payload.brand_name) or _clean_text(fields.get("Brand"))

    all_platforms = payload.platforms
    if not all_platforms:
        all_platforms = ["LinkedIn"]
    all_platforms = _normalize_platforms(all_platforms)
    if not all_platforms:
        all_platforms = ["LinkedIn"]

    # Load pillar visual context if available
    visual_context = None
    pillar_ids = _ensure_list(fields.get(payload.generator_pillar_link_field))
    if pillar_ids:
        try:
            # Get the first linked pillar's data
            pillar_record = client.get_record(payload.pillars_table, pillar_ids[0])
            p_fields = pillar_record.get("fields", {})
            visual_context = {
                "image_theme": p_fields.get("Image Theme", ""),
                "video_theme": p_fields.get("Video Theme", ""),
                "tone": p_fields.get("Tone", ""),
                "styles_to_use": [s.strip() for s in str(p_fields.get("Styles", "")).split(",") if s.strip()]
            }
        except Exception:
            pass

    prompt = _draft_prompt(
        brand_name=brand_name,
        topic=topic,
        brief=brief,
        platforms=all_platforms,
        pov=payload.pov,
        visual_context=visual_context
    )

    content_type_default = _normalize_choice(payload.content_type, CONTENT_TYPE_CHOICES) or "Text / Thread"
    generated: Dict[str, Any]

    if payload.dry_run:
        generated = _stub_generation(topic=topic, platforms=all_platforms, content_type=content_type_default)
    else:
        provider = (_clean_text(payload.provider) or os.getenv("TEXT_LLM_PROVIDER", "gemini")).strip().lower()
        
        # Inject strict ChatML format for Hugging Face
        if provider in {"hf", "huggingface"}:
            hf_token = os.getenv("HUGGINGFACE_API_TOKEN", "")
            hf_model = (
                _clean_text(payload.hf_model)
                or os.getenv("HUGGINGFACE_MODEL_TEXT", "")
                or os.getenv("HUGGINGFACE_MODEL", "")
            )

            try:
                # Use the standard helper which wraps prompts with a strict system persona and parses JSON robustly.
                generated = _hf_generate_json(prompt=prompt, token=hf_token, model=hf_model)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Hugging Face high-fidelity generation failed: {exc}")
        
        elif provider in {"gemini", "google"}:
            google_key = os.getenv("GOOGLE_API_KEY", "")
            if not google_key:
                raise HTTPException(status_code=400, detail="GOOGLE_API_KEY is not set")

            gemini_model = os.getenv("GEMINI_MODEL_TEXT", "") or "gemini-3.1-pro-preview"
            # Gemini works better with a single block prompt containing the persona
            final_prompt = (
                "SYSTEM: You are a master visual prompt engineer. You never use generic words. "
                "You use cinematic, technical, and atmospheric descriptions.\n\n"
                f"USER: {prompt}"
            )
            try:
                generated = _gemini_generate_json(prompt=final_prompt, api_key=google_key, model=gemini_model)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Gemini generation failed: {exc}")
        else:
            raise HTTPException(status_code=400, detail="Invalid provider. Allowed: gemini|hf")

    if not isinstance(generated, dict):
        raise HTTPException(status_code=400, detail="Generation did not return a JSON object")

    update_fields: Dict[str, Any] = {}

    def _stringify_text(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, dict):
            for key in ("paragraph", "text", "content", "value"):
                if key in value:
                    extracted = _clean_text(value.get(key))
                    if extracted:
                        return extracted
            return _clean_text(json.dumps(value, ensure_ascii=False))
        if isinstance(value, list):
            parts: List[str] = []
            for item in value:
                if isinstance(item, dict):
                    for key in ("paragraph", "text", "content", "value"):
                        if key in item:
                            extracted = _clean_text(item.get(key))
                            if extracted:
                                parts.append(extracted)
                                break
                    else:
                        text = _clean_text(json.dumps(item, ensure_ascii=False))
                        if text:
                            parts.append(text)
                else:
                    text = _clean_text(item)
                    if text:
                        parts.append(text)
            return "\n".join(parts).strip()
        return _clean_text(value)

    def should_update(field_key: str) -> bool:
        if not payload.regenerate_fields:
            return True
        return field_key in payload.regenerate_fields

    post_title_out = _clean_text(generated.get("post_title"))
    if post_title_out and should_update(payload.post_title_field):
        update_fields[payload.post_title_field] = post_title_out

    wow_choice = _normalize_choice(generated.get("wow_factor_choice"), WOW_FACTOR_CHOICES)
    if wow_choice and should_update(payload.wow_factor_field):
        update_fields[payload.wow_factor_field] = wow_choice

    platforms_out = _normalize_platforms(generated.get("target_platforms"))
    if should_update(payload.target_platform_field):
        # Always honor requested platforms to ensure the system behaves predictably.
        update_fields[payload.target_platform_field] = all_platforms

    content_type_out = _normalize_choice(generated.get("content_type"), CONTENT_TYPE_CHOICES) or content_type_default
    if content_type_out and should_update(payload.content_type_field):
        update_fields[payload.content_type_field] = content_type_out

    hook_out = _clean_text(generated.get("hook"))
    if hook_out and should_update(payload.hook_field):
        update_fields[payload.hook_field] = hook_out

    script_out = _stringify_text(generated.get("script_body_copy"))
    if script_out and should_update(payload.script_field):
        update_fields[payload.script_field] = script_out

    cta_out = _clean_text(generated.get("cta"))
    if cta_out and should_update(payload.cta_field):
        update_fields[payload.cta_field] = cta_out

    caption_out = _stringify_text(generated.get("caption"))
    if caption_out and _contains_spammy_phrases(caption_out):
        caption_out = ""
    if "Twitter / X" in all_platforms and caption_out:
        caption_out = _truncate_text(caption_out, 280)
    if should_update(payload.caption_field):
        if caption_out:
            update_fields[payload.caption_field] = caption_out
        else:
            # Ensure caption is never empty; derive from other fields.
            fallback_parts: List[str] = []
            if hook_out:
                fallback_parts.append(hook_out)
            if script_out:
                fallback_parts.append(script_out)
            if cta_out:
                fallback_parts.append(cta_out)
            fallback_caption = "\n\n".join([p for p in fallback_parts if p]).strip()
            if fallback_caption:
                if "Twitter / X" in all_platforms:
                    fallback_caption = _truncate_text(fallback_caption, 280)
                update_fields[payload.caption_field] = fallback_caption

    hashtags_out = generated.get("hashtags")
    if should_update(payload.hashtags_field):
        hashtag_limit = 5
        if "Instagram" in all_platforms:
            hashtag_limit = 15
        elif "LinkedIn" in all_platforms:
            hashtag_limit = 5
        normalized_tags = _normalize_hashtags(hashtags_out, limit=hashtag_limit)
        if normalized_tags:
            update_fields[payload.hashtags_field] = "\n".join(normalized_tags)

    image_prompt_out = _clean_text(generated.get("image_generation_prompt"))
    if image_prompt_out and should_update(payload.image_prompt_field):
        update_fields[payload.image_prompt_field] = image_prompt_out

    video_prompt_out = _clean_text(generated.get("video_generation_prompt"))
    if video_prompt_out and should_update(payload.video_prompt_field):
        update_fields[payload.video_prompt_field] = video_prompt_out

    if payload.generator_status_field and payload.generator_status_value:
        update_fields[payload.generator_status_field] = payload.generator_status_value

    try:
        updated = client.update_record(payload.generator_table, payload.generator_record_id, update_fields)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to update generator record: {exc}")

    return {
        "ok": True,
        "generator_table": payload.generator_table,
        "generator_record_id": payload.generator_record_id,
        "updated_fields": list(update_fields.keys()),
        "record": updated,
    }


@app.post("/generator/send-to-scheduler")
def generator_send_to_scheduler(payload: SchedulerCreateRequest) -> Dict[str, Any]:
    client = AirtableClient()
    try:
        generator = client.get_record(payload.generator_table, payload.generator_record_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to load generator record: {exc}")

    generator_fields = (generator or {}).get("fields", {}) or {}
    title = _clean_text(generator_fields.get(payload.generator_post_title_field))
    if not title:
        raise HTTPException(status_code=400, detail=f"Generator record missing '{payload.generator_post_title_field}'")

    platforms = _normalize_platforms(generator_fields.get(payload.generator_target_platform_field))
    scheduler_fields: Dict[str, Any] = {
        payload.scheduler_post_title_field: title,
        payload.scheduler_linked_content_field: [payload.generator_record_id],
        payload.scheduler_approval_status_field: payload.scheduler_approval_status_value,
    }
    if platforms:
        scheduler_fields[payload.scheduler_publish_platform_field] = platforms

    scheduler_pillar_field = _clean_text(payload.scheduler_pillar_link_field)
    if not scheduler_pillar_field:
        scheduler_pillar_field = _resolve_existing_field(
            client,
            payload.scheduler_table,
            ["Linked Pillar", "Pillar", "Content Pillar"],
        )
    if scheduler_pillar_field:
        pillar_value = generator_fields.get(payload.generator_pillar_link_field)
        if pillar_value:
            scheduler_fields[scheduler_pillar_field] = pillar_value

    scheduler_brand_field = _clean_text(payload.scheduler_brand_field)
    if not scheduler_brand_field:
        scheduler_brand_field = _resolve_existing_field(client, payload.scheduler_table, ["Brand"]) 
    if scheduler_brand_field:
        brand_value = _clean_text(generator_fields.get(payload.generator_brand_field))
        if brand_value:
            scheduler_fields[scheduler_brand_field] = brand_value

    try:
        try:
            created = client.create_records(payload.scheduler_table, [{"fields": scheduler_fields}])
        except Exception as exc:
            message = str(exc)
            retry_fields = dict(scheduler_fields)
            removed_any = False
            if scheduler_pillar_field and "UNKNOWN_FIELD_NAME" in message:
                retry_fields.pop(scheduler_pillar_field, None)
                removed_any = True
            if scheduler_brand_field and "UNKNOWN_FIELD_NAME" in message:
                retry_fields.pop(scheduler_brand_field, None)
                removed_any = True
            if removed_any:
                created = client.create_records(payload.scheduler_table, [{"fields": retry_fields}])
            else:
                raise

        records = created.get("records", [])
        if not records or not records[0].get("id"):
            raise RuntimeError("No scheduler record created")
        scheduler_record_id = records[0]["id"]
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to create scheduler record: {exc}")

    try:
        existing_links = generator_fields.get(payload.generator_scheduler_link_field)
        merged = _append_linked_record_ids(existing_links, [scheduler_record_id])
        client.update_record(payload.generator_table, payload.generator_record_id, {payload.generator_scheduler_link_field: merged})
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to link scheduler record back to generator: {exc}")

    # Auto-progress linked research brief statuses to "Used" (append-safe; only updates status field)
    used_status = _normalize_choice(payload.research_brief_status_value_used, BRIEF_STATUS_CHOICES)
    linked_research_ids = _ensure_list(generator_fields.get(payload.generator_linked_research_field))
    linked_research_ids = [rid for rid in linked_research_ids if isinstance(rid, str) and rid.strip()]
    if used_status and linked_research_ids:
        try:
            batch = [{"id": rid, "fields": {payload.research_brief_status_field: used_status}} for rid in linked_research_ids]
            client.update_records(payload.research_table, batch)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Scheduler created, but failed to update linked research brief statuses: {exc}")

    return {
        "ok": True,
        "generator_record_id": payload.generator_record_id,
        "scheduler_table": payload.scheduler_table,
        "scheduler_record_id": scheduler_record_id,
    }


@app.post("/analytics/upsert")
def analytics_upsert(payload: AnalyticsUpsertRequest) -> Dict[str, Any]:
    client = AirtableClient()

    platform = _normalize_choice(payload.platform, TARGET_PLATFORM_CHOICES)
    if not platform:
        raise HTTPException(status_code=400, detail=f"Invalid platform. Allowed: {sorted(TARGET_PLATFORM_CHOICES)}")

    try:
        generator = client.get_record(payload.generator_table, payload.generator_record_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to load generator record: {exc}")

    generator_fields = (generator or {}).get("fields", {}) or {}
    title = _clean_text(generator_fields.get(payload.generator_post_title_field))
    if not title:
        title = payload.generator_record_id

    # Upsert key: (Linked Content contains generator_record_id) AND (Platform matches) AND (Published Date matches)
    date_text = _clean_text(payload.published_date)
    if not date_text:
        raise HTTPException(status_code=400, detail="published_date is required (YYYY-MM-DD)")

    formula = (
        "AND(" 
        f"{{{payload.analytics_platform_field}}}='{platform}'," 
        f"{{{payload.analytics_published_date_field}}}='{date_text}'," 
        f"FIND('{payload.generator_record_id}', ARRAYJOIN({{{payload.analytics_linked_content_field}}}))"
        ")"
    )

    try:
        existing = client.list_records(payload.analytics_table, max_records=1, filter_by_formula=formula)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to query analytics records: {exc}")

    fields: Dict[str, Any] = {
        payload.analytics_post_title_field: title,
        payload.analytics_linked_content_field: [payload.generator_record_id],
        payload.analytics_platform_field: platform,
        payload.analytics_published_date_field: date_text,
    }

    analytics_pillar_field = _clean_text(payload.analytics_pillar_link_field)
    if not analytics_pillar_field:
        analytics_pillar_field = _resolve_existing_field(
            client,
            payload.analytics_table,
            ["Linked Pillar", "Pillar", "Content Pillar"],
        )
    if analytics_pillar_field:
        pillar_value = generator_fields.get(payload.generator_pillar_link_field)
        if pillar_value:
            fields[analytics_pillar_field] = pillar_value

    analytics_brand_field = _clean_text(payload.analytics_brand_field)
    if not analytics_brand_field:
        analytics_brand_field = _resolve_existing_field(client, payload.analytics_table, ["Brand"]) 
    if analytics_brand_field:
        brand_value = _clean_text(generator_fields.get(payload.generator_brand_field))
        if brand_value:
            fields[analytics_brand_field] = brand_value

    # Optional metrics
    if payload.impressions is not None:
        fields[payload.analytics_impressions_field] = payload.impressions
    if payload.reach is not None:
        fields[payload.analytics_reach_field] = payload.reach
    if payload.likes is not None:
        fields[payload.analytics_likes_field] = payload.likes
    if payload.comments is not None:
        fields[payload.analytics_comments_field] = payload.comments
    if payload.shares is not None:
        fields[payload.analytics_shares_field] = payload.shares
    if payload.saves is not None:
        fields[payload.analytics_saves_field] = payload.saves
    if payload.link_clicks is not None:
        fields[payload.analytics_link_clicks_field] = payload.link_clicks
    if payload.engagement_rate is not None:
        fields[payload.analytics_engagement_rate_field] = payload.engagement_rate
    if payload.follower_change is not None:
        fields[payload.analytics_follower_change_field] = payload.follower_change
    if payload.performance_rating:
        fields[payload.analytics_performance_rating_field] = payload.performance_rating
    if payload.insights:
        fields[payload.analytics_insights_field] = payload.insights

    try:
        if existing:
            record_id = existing[0].get("id")
            if not record_id:
                raise RuntimeError("Existing analytics record missing id")
            try:
                updated = client.update_record(payload.analytics_table, record_id, fields)
            except Exception as exc:
                message = str(exc)
                retry_fields = dict(fields)
                removed_any = False
                if analytics_pillar_field and "UNKNOWN_FIELD_NAME" in message:
                    retry_fields.pop(analytics_pillar_field, None)
                    removed_any = True
                if analytics_brand_field and "UNKNOWN_FIELD_NAME" in message:
                    retry_fields.pop(analytics_brand_field, None)
                    removed_any = True
                if removed_any:
                    updated = client.update_record(payload.analytics_table, record_id, retry_fields)
                else:
                    raise
            analytics_record_id = record_id
        else:
            try:
                created = client.create_records(payload.analytics_table, [{"fields": fields}])
            except Exception as exc:
                message = str(exc)
                retry_fields = dict(fields)
                removed_any = False
                if analytics_pillar_field and "UNKNOWN_FIELD_NAME" in message:
                    retry_fields.pop(analytics_pillar_field, None)
                    removed_any = True
                if analytics_brand_field and "UNKNOWN_FIELD_NAME" in message:
                    retry_fields.pop(analytics_brand_field, None)
                    removed_any = True
                if removed_any:
                    created = client.create_records(payload.analytics_table, [{"fields": retry_fields}])
                else:
                    raise
            created_records = created.get("records", [])
            if not created_records or not created_records[0].get("id"):
                raise RuntimeError("No analytics record created")
            analytics_record_id = created_records[0]["id"]
            updated = created_records[0]
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to upsert analytics record: {exc}")

    # Link back to generator (append)
    try:
        existing_links = generator_fields.get(payload.generator_analytics_link_field)
        merged = _append_linked_record_ids(existing_links, [analytics_record_id])
        client.update_record(payload.generator_table, payload.generator_record_id, {payload.generator_analytics_link_field: merged})
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to link analytics record back to generator: {exc}")

    return {
        "ok": True,
        "analytics_table": payload.analytics_table,
        "analytics_record_id": analytics_record_id,
        "generator_record_id": payload.generator_record_id,
        "record": updated,
    }
