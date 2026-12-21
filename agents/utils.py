"""Gemini is optional until an S2 round is requested."""

import json
import os
import time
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


class Gemini:
    def __init__(self, vlm, llm):
        self.models = {"vlm": vlm, "llm": llm}
        self.calls = {"vlm": 0, "llm": 0}

    def ask(self, role, instruction, data, images=(), *, response_json_schema=None):
        key = load_key()
        from google import genai
        from google.genai import types

        contents = [
            types.Part.from_bytes(data=Path(p).read_bytes(), mime_type="image/png") for p in images
        ]
        contents.append(json.dumps(data, ensure_ascii=False))
        config = types.GenerateContentConfig(
            system_instruction=instruction,
            temperature=0.1,
            response_mime_type="application/json",
            response_json_schema=response_json_schema,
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
                    if attempt == 2 or exc.code not in (429, 500, 502, 503, 504):
                        raise
                    time.sleep(2**attempt)
