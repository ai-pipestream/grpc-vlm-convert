"""Unit tests for the request-side guards of server.py.

No model and no GPU: torch and transformers are stubbed before the server
module is imported, so only fastapi and pillow (both in requirements.txt)
are needed:

    python -m unittest test_server        (from this directory)
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import pathlib
import sys
import types
import unittest
from typing import Any
from unittest import mock


def _stub_model_stack() -> None:
    torch = types.ModuleType("torch")
    torch.inference_mode = lambda: (lambda function: function)
    sys.modules.setdefault("torch", torch)
    transformers = types.ModuleType("transformers")
    transformers.AutoModelForImageTextToText = object
    transformers.AutoProcessor = object
    sys.modules.setdefault("transformers", transformers)


_stub_model_stack()
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import server  # noqa: E402
from fastapi import HTTPException  # noqa: E402
from PIL import Image  # noqa: E402


def png_bytes(width: int, height: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (200, 10, 10)).save(buffer, format="PNG")
    return buffer.getvalue()


def data_uri(raw: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(raw).decode()


class DecodeImageTest(unittest.TestCase):
    def status_of(self, url: str) -> int:
        with self.assertRaises(HTTPException) as caught:
            server.decode_image(url)
        return caught.exception.status_code

    def test_data_uri_decodes(self) -> None:
        image = server.decode_image(data_uri(png_bytes(4, 3)))
        self.assertEqual(image.size, (4, 3))

    def test_remote_urls_are_not_fetched_by_default(self) -> None:
        with mock.patch("urllib.request.urlopen") as urlopen:
            for url in ("http://169.254.169.254/latest/meta-data/", "https://example.com/a.png"):
                self.assertEqual(self.status_of(url), 400)
            urlopen.assert_not_called()

    def test_remote_fetch_when_allowed_is_capped(self) -> None:
        class Response:
            def __init__(self) -> None:
                self.asked = None

            def __enter__(self) -> "Response":
                return self

            def __exit__(self, *exc: object) -> None:
                return None

            def read(self, size: int) -> bytes:
                self.asked = size
                return b"x" * size

        response = Response()
        with mock.patch.object(server, "ALLOW_REMOTE_IMAGES", True), \
                mock.patch.object(server, "MAX_IMAGE_BYTES", 64), \
                mock.patch("urllib.request.urlopen", return_value=response):
            self.assertEqual(self.status_of("http://images.test/big.png"), 413)
        self.assertEqual(response.asked, 65, "reads one byte past the cap, never the whole body")

    def test_bad_base64_and_non_images_are_client_errors(self) -> None:
        self.assertEqual(self.status_of("data:image/png;base64,abc"), 400)
        self.assertEqual(self.status_of(data_uri(b"not an image at all")), 400)
        self.assertEqual(self.status_of("data:image/png,rawbytes"), 400)

    def test_byte_cap(self) -> None:
        with mock.patch.object(server, "MAX_IMAGE_BYTES", 32):
            self.assertEqual(self.status_of(data_uri(png_bytes(64, 64))), 413)

    def test_pixel_cap_is_a_hard_limit(self) -> None:
        # PIL only warns between one and two times MAX_IMAGE_PIXELS; the
        # server makes that range an error too.
        with mock.patch.object(Image, "MAX_IMAGE_PIXELS", 100):
            self.assertEqual(self.status_of(data_uri(png_bytes(12, 12))), 413)  # 144 px
            self.assertEqual(self.status_of(data_uri(png_bytes(20, 20))), 413)  # 400 px
            self.assertEqual(server.decode_image(data_uri(png_bytes(8, 8))).size, (8, 8))


class GuardTest(unittest.TestCase):
    def run_guard(self, path: str, headers: dict[str, str], api_key: str = "",
                  max_body_bytes: int = 1000) -> tuple[int | None, bool]:
        reached = []

        async def inner(scope: dict[str, Any], receive: Any, send: Any) -> None:
            reached.append(scope["path"])
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        sent: list[dict[str, Any]] = []

        async def send(message: dict[str, Any]) -> None:
            sent.append(message)

        async def receive() -> dict[str, Any]:
            return {"type": "http.request", "body": b"", "more_body": False}

        guard = server.Guard(inner, max_body_bytes=max_body_bytes, api_key=api_key)
        scope = {
            "type": "http", "method": "POST", "path": path,
            "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
        }
        asyncio.run(guard(scope, receive, send))
        status = sent[0]["status"] if sent else None
        return status, bool(reached)

    def test_oversized_body_is_refused_before_it_is_read(self) -> None:
        status, reached = self.run_guard("/v1/chat/completions", {"Content-Length": "1001"})
        self.assertEqual((status, reached), (413, False))
        status, reached = self.run_guard("/v1/chat/completions", {"Content-Length": "1000"})
        self.assertEqual((status, reached), (200, True))

    def test_chunked_bodies_are_refused(self) -> None:
        status, reached = self.run_guard("/v1/chat/completions",
                                         {"Transfer-Encoding": "chunked"})
        self.assertEqual((status, reached), (411, False))

    def test_api_key_guards_the_api_but_not_health(self) -> None:
        key = "north-key-9f3"
        for headers in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": key}):
            status, reached = self.run_guard("/v1/chat/completions", headers, api_key=key)
            self.assertEqual((status, reached), (401, False), headers)
        status, reached = self.run_guard("/v1/chat/completions",
                                         {"Authorization": "Bearer " + key}, api_key=key)
        self.assertEqual((status, reached), (200, True))
        status, reached = self.run_guard("/health", {}, api_key=key)
        self.assertEqual((status, reached), (200, True))

    def test_refusal_body_is_json_whatever_the_detail_says(self) -> None:
        # The refusal is what a client parses to learn why it was turned
        # away; a quote or a backslash in the reason must not break it.
        sent: list[dict[str, Any]] = []

        async def send(message: dict[str, Any]) -> None:
            sent.append(message)

        detail = 'header "X-Thing" is malformed: \\ and a\nnewline'
        asyncio.run(server.Guard.refuse(send, 400, detail))
        body = sent[1]["body"]
        self.assertEqual(json.loads(body), {"detail": detail})
        headers = dict(sent[0]["headers"])
        self.assertEqual(headers[b"content-length"], str(len(body)).encode())

    def test_no_key_configured_leaves_the_api_open(self) -> None:
        status, reached = self.run_guard("/v1/models", {})
        self.assertEqual((status, reached), (200, True))


class FakeDevice:
    """torch.device's type and index, enough for the placement code."""

    def __init__(self, spec: str) -> None:
        kind, _, index = spec.partition(":")
        self.type = kind
        self.index = int(index) if index else None

    def __str__(self) -> str:
        return self.type if self.index is None else f"{self.type}:{self.index}"


def fake_torch(cuda: bool = False, xpu: bool = False) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        device=FakeDevice,
        cuda=types.SimpleNamespace(is_available=lambda: cuda,
                                   get_device_name=lambda device=None: "Fake RTX"),
        xpu=types.SimpleNamespace(is_available=lambda: xpu,
                                  get_device_name=lambda device=None: "Fake Arc"),
    )


class FakeModel:
    def __init__(self, *devices: str) -> None:
        self.weights = [types.SimpleNamespace(device=FakeDevice(spec)) for spec in devices]

    def parameters(self) -> list[types.SimpleNamespace]:
        return self.weights


class PickDeviceTest(unittest.TestCase):
    def pick(self, value: str | None, cuda: bool = False, xpu: bool = False) -> str:
        environ = {} if value is None else {"NORTH_DEVICE": value}
        with mock.patch.dict("os.environ", environ, clear=True), \
                mock.patch.object(server, "torch", fake_torch(cuda=cuda, xpu=xpu)):
            return str(server.pick_device())

    def test_unset_without_an_accelerator_refuses_to_start(self) -> None:
        # A GPU image started without its GPU must not serve from the CPU.
        with self.assertRaises(SystemExit):
            self.pick(None)
        with self.assertRaises(SystemExit):
            self.pick("")

    def test_auto_without_an_accelerator_refuses_to_start(self) -> None:
        with self.assertRaises(SystemExit) as caught:
            self.pick("auto")
        self.assertIn("NORTH_DEVICE=cpu", str(caught.exception))

    def test_auto_takes_cuda_then_xpu(self) -> None:
        self.assertEqual(self.pick("auto", cuda=True, xpu=True), "cuda")
        self.assertEqual(self.pick(None, xpu=True), "xpu")

    def test_cpu_runs_only_when_named(self) -> None:
        self.assertEqual(self.pick("cpu"), "cpu")
        self.assertEqual(self.pick("cpu", cuda=True), "cpu")

    def test_a_named_accelerator_must_be_present(self) -> None:
        for value in ("cuda", "cuda:1"):
            with self.assertRaises(SystemExit):
                self.pick(value, xpu=True)
        with self.assertRaises(SystemExit):
            self.pick("xpu", cuda=True)
        self.assertEqual(self.pick("cuda:1", cuda=True), "cuda:1")

    def test_unknown_values_are_refused(self) -> None:
        for value in ("gpu", "cuda:x", "CUDA", "cuda,cpu", "mps"):
            with self.assertRaises(SystemExit, msg=value):
                self.pick(value, cuda=True)

    def test_each_image_names_its_device(self) -> None:
        here = pathlib.Path(__file__).resolve().parent
        for dockerfile, device in (("Dockerfile.cuda", "cuda"), ("Dockerfile.xpu", "xpu"),
                                   ("Dockerfile.cpu", "cpu")):
            text = (here / dockerfile).read_text()
            self.assertIn(f"NORTH_DEVICE={device}", text, dockerfile)
            self.assertNotIn("NORTH_DEVICE=auto", text, dockerfile)


class PlacementTest(unittest.TestCase):
    def test_the_device_is_read_back_from_the_weights(self) -> None:
        report = server.weight_placement(FakeModel("cuda:0", "cuda:0"), FakeDevice("cuda"))
        self.assertEqual((report.off_device, report.total, str(report.device)), (0, 2, "cuda:0"))

    def test_weights_off_the_device_are_counted(self) -> None:
        report = server.weight_placement(FakeModel("cuda:0", "cpu", "cpu"), FakeDevice("cuda"))
        self.assertEqual((report.off_device, report.total), (2, 3))
        report = server.weight_placement(FakeModel("cuda:1"), FakeDevice("cuda:0"))
        self.assertEqual(report.off_device, 1)

    def test_weights_off_the_device_stop_startup(self) -> None:
        with self.assertRaises(SystemExit) as caught:
            server.require_placement(FakeModel("cuda:0", "cpu"), FakeDevice("cuda"))
        self.assertIn("1 of 2", str(caught.exception))
        with self.assertRaises(SystemExit):
            server.require_placement(FakeModel(), FakeDevice("cuda"))
        self.assertEqual(str(server.require_placement(FakeModel("xpu:0"), FakeDevice("xpu"))), "xpu:0")

    def engine(self, requested: str, *weights: str) -> types.SimpleNamespace:
        return types.SimpleNamespace(device=FakeDevice(requested), model=FakeModel(*weights),
                                     device_name=lambda: "Fake RTX")

    def test_health_reports_the_device_the_weights_are_on(self) -> None:
        with mock.patch.object(server, "engine", self.engine("cuda", "cuda:0")):
            body = server.health()
        self.assertEqual((body["status"], body["device"], body["requested"]), ("ok", "cuda:0", "cuda"))

    def test_health_fails_when_weights_left_the_device(self) -> None:
        with mock.patch.object(server, "engine", self.engine("cuda", "cuda:0", "cpu")):
            response = server.health()
        self.assertEqual(response.status_code, 503)
        body = json.loads(response.body)
        self.assertEqual((body["status"], body["off_device_weights"], body["weights"]),
                         ("off_device", 1, 2))

    def test_chat_refuses_when_weights_left_the_device(self) -> None:
        with mock.patch.object(server, "engine", self.engine("cuda", "cpu")):
            with self.assertRaises(HTTPException) as caught:
                server.require_engine()
        self.assertEqual(caught.exception.status_code, 503)


class ComposeTest(unittest.TestCase):
    def test_ports_are_published_on_loopback_by_default(self) -> None:
        compose = (pathlib.Path(__file__).resolve().parent / "compose.yaml").read_text()
        ports = [line.strip() for line in compose.splitlines() if line.strip().startswith("ports:")]
        self.assertEqual(len(ports), 3)
        for line in ports:
            self.assertIn('"${NORTH_PUBLISH_ADDRESS:-127.0.0.1}:8086:8080"', line)


if __name__ == "__main__":
    unittest.main()
