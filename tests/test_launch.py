import unittest
from unittest.mock import patch

from app import main


class Launch(unittest.TestCase):
    @patch("app.build_ui")
    def test_public_launcher_allows_gradio_to_find_a_free_port(self, build):
        main(["--server-name", "127.0.0.1", "--server-port", "7860", "--share"])
        build.return_value.queue.return_value.launch.assert_called_once_with(
            server_name="127.0.0.1", server_port=None, share=True, show_error=True
        )

    @patch("app.build_ui")
    def test_default_search_and_fixed_ports(self, build):
        for argv, port in [
            ([], None),
            (["--server-port", "7860"], 7860),
            (["--share", "--server-port", "8200"], 8200),
        ]:
            with self.subTest(argv=argv):
                main(argv)
                options = build.return_value.queue.return_value.launch.call_args.kwargs
                self.assertEqual(options["server_port"], port)
                self.assertEqual(options["share"], "--share" in argv)
