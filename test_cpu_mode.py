# screenpipe — AI that knows everything you've seen, said, or heard
# https://screenpipe.com
import unittest
from unittest.mock import patch
from fastapi import HTTPException
import server


class Session:
    def get_providers(self):
        return ["CPUExecutionProvider"]


class CpuModeTests(unittest.IsolatedAsyncioTestCase):
    async def test_cpu_health_requires_both_models_without_generative_upstreams(self):
        with patch.object(server, "PRIVACY_ONLY", True), patch.object(server, "_session", Session()), patch.object(server, "_image_session", Session()):
            self.assertEqual(server._ort_providers(), ["CPUExecutionProvider"])
            self.assertTrue((await server.healthz())["privacy_only"])
            with patch.object(server, "_image_session", None):
                with self.assertRaises(HTTPException) as failure:
                    await server.healthz()
                self.assertEqual(failure.exception.status_code, 503)

    async def test_cpu_mode_never_opens_chat_upstreams(self):
        with patch.object(server, "PRIVACY_ONLY", True), patch.object(server.httpx, "AsyncClient") as client:
            await server._open_gemma_proxy()
            await server._open_glm_proxy()
            client.assert_not_called()

    def test_gpu_provider_order_preserved(self):
        with patch.object(server, "PRIVACY_ONLY", False):
            self.assertEqual(server._ort_providers(), ["CUDAExecutionProvider", "CPUExecutionProvider"])

    async def test_disconnected_or_timed_out_filter_callers_are_skipped_before_onnx_inference(self):
        import asyncio
        import threading

        gate = threading.Event()
        seen_batches = []

        def fake_opf(texts):
            seen_batches.append(list(texts))
            if texts == ["blocker"]:
                gate.wait(timeout=2.0)
            return [
                [{"entity_group": "private_email", "start": 8, "end": 25, "score": 0.99}]
                if "alice@example.com" in t else []
                for t in texts
            ]

        with patch.object(server, "_session", Session()), \
             patch.object(server, "BATCH_WINDOW_MS", 5), \
             patch.object(server, "_opf_on_batch", side_effect=fake_opf):
            await server._start_text_batcher()
            try:
                first_task = asyncio.create_task(
                    server.filter_pii(server.FilterRequest(text="blocker"))
                )
                await asyncio.sleep(0.03)
                # Enqueue 4 requests whose HTTP callers disconnect/time out while worker is busy
                for i in range(4):
                    with self.assertRaises(asyncio.TimeoutError):
                        await asyncio.wait_for(
                            server.filter_pii(server.FilterRequest(text=f"zombie-{i}")),
                            timeout=0.01,
                        )
                live_task = asyncio.create_task(
                    server.filter_pii(server.FilterRequest(text="Contact alice@example.com now"))
                )
                await asyncio.sleep(0.02)
                gate.set()
                await first_task
                res = await live_task
                self.assertEqual(res.redacted, "Contact [EMAIL] now")
                flat_seen = [t for b in seen_batches for t in b]
                for i in range(4):
                    self.assertNotIn(f"zombie-{i}", flat_seen)
            finally:
                gate.set()
                if server._text_batch_task is not None:
                    server._text_batch_task.cancel()

    async def test_filter_queue_overload_sheds_503_with_structured_header(self):
        import asyncio

        with patch.object(server, "_session", Session()), \
             patch.object(server, "TEXT_QUEUE_MAX_SIZE", 2, create=True):
            q = asyncio.Queue()
            loop = asyncio.get_running_loop()
            await q.put(("live-1", loop.create_future()))
            await q.put(("live-2", loop.create_future()))
            with patch.object(server, "_text_batch_queue", q):
                with self.assertRaises(HTTPException) as failure:
                    await server.filter_pii(server.FilterRequest(text="overflow"))
                self.assertEqual(failure.exception.status_code, 503)
                self.assertEqual(
                    (failure.exception.headers or {}).get("x-screenpipe-text-pii-error"),
                    "model_unavailable",
                )
