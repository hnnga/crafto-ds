"""Gemini is optional until an S2 round is requested."""

import json
import os
import re
import time
from io import BytesIO
from pathlib import Path


def load_key():
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        path = Path(os.getenv("GEMINI_KEY_FILE", "key.json"))
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data = data.get("api_key") or data.get("api_keys")
            key = data[0] if isinstance(data, list) and data else data
    if not isinstance(key, str) or not key.strip():
        raise MissingKey("Set GEMINI_API_KEY or GEMINI_KEY_FILE to use S2.")
    return key.strip()


class MissingKey(RuntimeError):
    pass


def _vlm_image(path, fast):
    """Compress only the copy sent to Gemini. All local operators keep the original."""
    raw = Path(path).read_bytes()
    if fast:
        from PIL import Image

        with Image.open(BytesIO(raw)) as image:
            resize = max(image.size) > 1024
            image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            buffer = BytesIO()
            image.convert("RGB").save(buffer, "JPEG", quality=92, subsampling=0)
            if resize or buffer.tell() < len(raw):
                return buffer.getvalue(), "image/jpeg"
    return raw, "image/png"


class Gemini:
    def __init__(self, vlm, llm, *, fast_s2=False):
        self.models = {"vlm": vlm, "llm": llm}
        self.calls = {"vlm": 0, "llm": 0}
        self.fast_s2 = fast_s2
        self.last_vlm = None
        self.low_thinking = fast_s2 and bool(
            re.fullmatch(r"(?:models/)?gemini-3(?:\.\d+)?-flash(?:-lite)?(?:-preview)?", vlm)
        )

    def ask(self, role, instruction, data, images=(), *, response_json_schema=None):
        key = load_key()
        from google import genai
        from google.genai import types

        fast = role == "vlm" and self.fast_s2
        contents = []
        image_bytes = 0
        for path in images:
            payload, mime = _vlm_image(path, fast)
            contents.append(types.Part.from_bytes(data=payload, mime_type=mime))
            image_bytes += len(payload)
        contents.append(json.dumps(data, ensure_ascii=False))
        if role == "vlm":
            self.last_vlm = {
                "image_bytes": image_bytes,
                "thinking_level": "LOW" if self.low_thinking else "default",
            }
        config = types.GenerateContentConfig(
            system_instruction=instruction,
            temperature=0.1,
            response_mime_type="application/json",
            response_json_schema=response_json_schema,
            thinking_config=types.ThinkingConfig(thinking_level="LOW")
            if fast and self.low_thinking
            else None,
        )
        # Account for each attempt ourselves, including failed requests.
        options = types.HttpOptions(
            timeout=120000, retry_options=types.HttpRetryOptions(attempts=1)
        )
        with genai.Client(api_key=key, http_options=options) as client:
            for attempt in range(3):
                self.calls[role] += 1
                try:
                    result = client.models.generate_content(
                        model=self.models[role], contents=contents, config=config
                    )
                    return json.loads(result.text or "")
                except genai.errors.APIError as exc:
                    # Some model aliases accept only the provider default.
                    if (
                        attempt < 2
                        and exc.code == 400
                        and config.thinking_config
                        and "thinking" in str(exc).lower()
                    ):
                        self.low_thinking = False
                        self.last_vlm["thinking_level"] = "default"
                        config = config.model_copy(update={"thinking_config": None})
                        continue
                    if attempt == 2 or exc.code not in (429, 500, 502, 503, 504):
                        raise
                    time.sleep(2**attempt)
