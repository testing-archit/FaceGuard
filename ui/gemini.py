"""Generate review guidance from aggregate FaceGuard statistics."""

import json
import ssl
from datetime import datetime, timedelta, timezone
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import certifi

MODEL = "gemini-3.5-flash-lite"
LIVE_MODEL = "models/gemini-3.8-live"
API = "https://generativelanguage.googleapis.com/v1beta"

INSTRUCTIONS = (
    "You are the review assistant for FaceGuard, a local photo and video redaction app. "
    "Use only the provided aggregate statistics and settings. Write one short summary "
    "followed by up to three specific checklist items. Use plain text, with each checklist "
    "item on its own line starting with a dash. Treat zero detections as a reason for "
    "manual review. When appropriate, suggest using the timeline flag buttons, drawing a "
    "manual box, increasing padding, or switching to Solid and Rectangle. "
    "An export self-check is a detector scan inside hidden regions. Never infer that "
    "there are no missed faces or that the media is safe to publish."
)


class GeminiError(RuntimeError):
    """A Gemini request failed or did not return a usable review."""


def post(api_key: str, method: str, payload: dict) -> dict:
    request = Request(f"{API}/{method}", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    request.add_unredirected_header("x-goog-api-key", api_key)
    tls = ssl.create_default_context()
    tls.load_verify_locations(cafile=certifi.where())
    try:
        with urlopen(request, timeout=20, context=tls) as response:
            return json.load(response)
    except HTTPError as exc:
        if exc.code in (401, 403):
            message = "Google rejected the Gemini API key or its permissions."
        elif exc.code == 429:
            message = "Gemini reached a rate or quota limit. Try again later."
        else:
            message = f"Gemini returned HTTP {exc.code}."
        raise GeminiError(message) from None
    except (URLError, TimeoutError):
        raise GeminiError("Could not reach Gemini. Check your internet connection and try again.") from None
    except (ValueError, UnicodeError):
        raise GeminiError("Gemini returned an unreadable response.") from None


def generate_review(api_key: str, statistics: dict) -> str:
    result = post(api_key, f"models/{MODEL}:generateContent", {
        "systemInstruction": {"parts": [{"text": INSTRUCTIONS}]},
        "contents": [{"role": "user", "parts": [{"text": json.dumps(statistics)}]}],
        "generationConfig": {"maxOutputTokens": 768, "thinkingConfig": {"thinkingLevel": "MINIMAL"}},
    })
    try:
        candidate = result["candidates"][0]
        parts = candidate["content"]["parts"]
        review = "\n".join(part.get("text", "") for part in parts if not part.get("thought")).strip()
    except (KeyError, IndexError, TypeError, AttributeError):
        review = ""
    if not review:
        raise GeminiError("Gemini did not return a review. Try again.")
    return review


def create_live_token(api_key: str, statistics: dict) -> str:
    instructions = (
        "You are FaceGuard's voice review assistant. Answer spoken questions about "
        "how to review faces, adjust masks, and export media. Give short answers. "
        "Your only knowledge of the user's media is the aggregate review snapshot below. "
        "You cannot see the media or change settings. Recommend manual review for missed "
        "faces and never certify an export as safe. A self-check only scans inside masks. "
        "Useful controls include timeline flags, manual boxes, Solid and Rectangle, and padding. "
        f"Review snapshot: {json.dumps(statistics)}"
    )
    expiry = datetime.now(timezone.utc) + timedelta(minutes=10)
    result = post(api_key, "auth_tokens", {
        "uses": 1,
        "expireTime": expiry.isoformat(timespec="seconds").replace("+00:00", "Z"),
        "bidiGenerateContentSetup": {
            "model": LIVE_MODEL,
            "generationConfig": {"responseModalities": ["AUDIO"]},
            "systemInstruction": {"parts": [{"text": instructions}]},
            "outputAudioTranscription": {},
        },
    })
    token = result.get("name", "") if isinstance(result, dict) else ""
    if not isinstance(token, str) or not token.startswith("auth_tokens/"):
        raise GeminiError("Gemini did not issue a Live session token. Try again.")
    return token
