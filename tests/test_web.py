import base64
import io
import json
import threading
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer

from PIL import Image

from lettuce_ai.inference import Analyzer, csv_text
from lettuce_ai.web import make_handler


class WebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analyzer = Analyzer()
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(cls.analyzer, 0))
        cls.port = cls.server.server_port
        cls.server.RequestHandlerClass = make_handler(cls.analyzer, cls.port)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def request(self, path, body=None, origin=True, host=None):
        c = HTTPConnection("127.0.0.1", self.port, timeout=5)
        headers = {"Host": host or f"127.0.0.1:{self.port}", "Content-Type": "application/json"}
        if origin:
            headers["Origin"] = f"http://127.0.0.1:{self.port}"
        c.request("POST" if body is not None else "GET", path,
                  body=json.dumps(body) if body is not None else None, headers=headers)
        response = c.getresponse()
        data = response.read()
        result = response.status, data
        c.close()
        return result

    def test_page_and_status(self):
        status, html = self.request("/")
        self.assertEqual(status, 200)
        self.assertIn('lang="ko"', html.decode())
        self.assertFalse(json.loads(self.request("/api/status")[1])["model_ready"])

    def test_upload_does_not_invent_predictions(self):
        buffer = io.BytesIO()
        Image.new("RGB", (8, 8), "green").save(buffer, format="PNG")
        status, body = self.request("/api/analyze", {"image": base64.b64encode(buffer.getvalue()).decode()})
        result = json.loads(body)
        self.assertEqual(status, 200)
        self.assertEqual(result["status"], "model_not_ready")
        self.assertEqual(result["instances"], [])
        self.assertTrue(result["overlay"].startswith("data:image/png;base64,"))
        self.assertIsNone(result["model_version"])

    def test_cross_origin_blocked(self):
        self.assertEqual(self.request("/api/analyze", {"image": ""}, origin=False)[0], 403)
        self.assertEqual(self.request("/", host="external.invalid")[0], 403)

    def test_malformed_upload_and_json_type(self):
        self.assertEqual(self.request("/api/analyze", {"image": "not valid base64"})[0], 400)
        self.assertEqual(self.request("/api/analyze", ["unexpected"])[0], 400)

    def test_csv_null_age_is_blank(self):
        out = csv_text([{"instance_id": 1, "stage": "VG", "score": 0.9, "age_days": None}])
        self.assertEqual(len(out.splitlines()), 2)
        self.assertNotIn("None", out)

    def test_threshold_bounds(self):
        with self.assertRaises(ValueError):
            self.analyzer.analyze(Image.new("RGB", (2, 2)), float("nan"))


if __name__ == "__main__":
    unittest.main()
