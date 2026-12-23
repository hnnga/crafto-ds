from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from google import genai
from PIL import Image

from agents.utils import Gemini, MissingKey


class Calls(TestCase):
    def test_missing_credentials(self):
        api = Gemini("test", "test")
        with (
            patch.dict("os.environ", {}, clear=True),
            patch("agents.utils.Path.is_file", return_value=False),
            self.assertRaises(MissingKey),
        ):
            api.ask("vlm", "test", {})
        self.assertEqual(api.calls, {"vlm": 0, "llm": 0})

    @patch("agents.utils.time.sleep")
    @patch("google.genai.Client")
    @patch("agents.utils.load_key", return_value="test")
    def test_retries_counted(self, load, client, sleep):
        api = Gemini("test", "test")
        send = client.return_value.__enter__.return_value.models.generate_content
        send.side_effect = [
            genai.errors.APIError(429, {"message": "retry"}),
            SimpleNamespace(text='{"ok":true}'),
        ]
        self.assertEqual(api.ask("llm", "plan", {}), {"ok": True})
        self.assertEqual(api.calls, {"vlm": 0, "llm": 2})
        self.assertEqual(client.call_args.kwargs["http_options"].retry_options.attempts, 1)
        sleep.assert_called_once()

    @patch("google.genai.Client")
    @patch("agents.utils.load_key", return_value="test")
    def test_fast_vlm_only_changes_api_copy_and_handles_unsupported_thinking(self, load, client):
        api = Gemini("gemini-3.8-flash", "test", fast_s2=True)
        send = client.return_value.__enter__.return_value.models.generate_content
        send.side_effect = [
            genai.errors.APIError(400, {"message": "Thinking level unsupported"}),
            SimpleNamespace(text="{}"),
            SimpleNamespace(text="{}"),
            SimpleNamespace(text="{}"),
        ]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.png"
            Image.new("RGB", (1200, 1800), "red").save(path)
            original = path.read_bytes()
            api.ask("vlm", "inspect", {}, [path] * 3)
            self.assertEqual(path.read_bytes(), original)
            first = send.call_args_list[0].kwargs
            self.assertEqual(first["model"], "gemini-3.8-flash")
            self.assertEqual(first["config"].thinking_config.thinking_level, "LOW")
            self.assertEqual(len(first["contents"]), 4)
            image = first["contents"][0].inline_data
            self.assertEqual(image.mime_type, "image/jpeg")
            with Image.open(BytesIO(image.data)) as scaled:
                self.assertEqual(max(scaled.size), 1024)
            self.assertIsNone(send.call_args.kwargs["config"].thinking_config)
            self.assertEqual(api.last_vlm["image_bytes"], 3 * len(image.data))
            api.ask("vlm", "inspect", {}, [path])
            self.assertIsNone(send.call_args.kwargs["config"].thinking_config)
            self.assertEqual(api.calls, {"vlm": 3, "llm": 0})
            Gemini("gemini-3.8-flash", "test").ask("vlm", "inspect", {}, [path])
            self.assertEqual(send.call_args.kwargs["contents"][0].inline_data.data, original)
