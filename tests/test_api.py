from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from google import genai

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
