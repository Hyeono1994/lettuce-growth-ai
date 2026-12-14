"""Loopback-only demo application. Uploads remain in memory."""
from __future__ import annotations

import argparse
import base64
import binascii
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from .inference import Analyzer

MAX_BODY = 20 * 1024 * 1024
MAX_PIXELS = 16_000_000


def make_handler(analyzer, port):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass  # No filenames or upload content in access logs.

        def send(self, status, payload, mime="application/json; charset=utf-8"):
            body = payload.encode("utf-8") if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data: blob:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def valid_host(self):
            return self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}

        def do_GET(self):
            if not self.valid_host():
                self.send(403, {"error": "local host required"})
            elif self.path == "/":
                self.send(200, (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8"), "text/html; charset=utf-8")
            elif self.path == "/api/status":
                self.send(200, {"model_ready": analyzer.model is not None, "model_version": analyzer.version,
                                "age_ready": analyzer.age_predictor is not None, "model_task": analyzer.task, "research_mode": analyzer.research,
                                "stage_ready": analyzer.stage_predictor is not None,
                                "stage_model_version": analyzer.stage_predictor.version if analyzer.stage_predictor else None,
                                "age_model_version": analyzer.age_predictor.version if analyzer.age_predictor else None,
                                "age_evaluation": analyzer.age_evaluation,
                                "data_integrity_warning": analyzer.data_integrity_warning})
            else:
                self.send(404, {"error": "not found"})

        def do_POST(self):
            origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
            if not self.valid_host() or self.headers.get("Origin") not in origins:
                self.send(403, {"error": "local same-origin request required"})
                return
            if self.path != "/api/analyze":
                self.send(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_BODY:
                    self.send(413, {"error": "요청 크기는 20 MiB 이하여야 합니다."})
                    return
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("JSON request required")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("JSON object required")
                raw = base64.b64decode(payload["image"], validate=True)
                with Image.open(io.BytesIO(raw)) as original:
                    if original.format not in {"JPEG", "PNG", "WEBP"}:
                        raise ValueError("JPG/PNG/WEBP 이미지만 지원합니다.")
                    if original.width * original.height > MAX_PIXELS:
                        raise ValueError("이미지는 1,600만 화소 이하여야 합니다.")
                    image = ImageOps.exif_transpose(original).convert("RGB")
                threshold = float(payload.get("threshold", 0.5))
                with lock:
                    result = analyzer.analyze(image, threshold)
                self.send(200, result)
            except (ValueError, KeyError, TypeError, binascii.Error, OSError, UnidentifiedImageError, Image.DecompressionBombError):
                self.send(400, {"error": "이미지 형식·크기 또는 분석 설정을 확인해 주세요."})
            except Exception:
                self.send(500, {"error": "모델 분석에 실패했습니다. 모델과 실행 환경을 점검해 주세요."})
    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--weights", default=None)
    p.add_argument('--stage-weights', default=None)
    p.add_argument('--stage-backbone', default=None, help='verified local DINOv2 bundle for a research stage head')
    p.add_argument('--age-weights', default=None)
    p.add_argument('--identity-status',default=None)
    p.add_argument('--age-evaluation',default=None)
    p.add_argument("--device", default="cpu")
    p.add_argument("--research", action="store_true", help="explicitly load a local pilot, keeping delivery approval false")
    args = p.parse_args()
    analyzer = Analyzer(args.weights, args.device, allow_research=args.research, stage_weights=args.stage_weights,
                        age_weights=args.age_weights, identity_status=args.identity_status,
                        age_evaluation=args.age_evaluation, stage_backbone=args.stage_backbone)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(analyzer, args.port))
    print(f"Lettuce AI: http://127.0.0.1:{args.port} (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
