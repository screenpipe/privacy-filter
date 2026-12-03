# screenpipe — AI that knows everything you've seen, said, or heard
# https://screenpipe.com
import asyncio
import threading
import unittest
from unittest.mock import patch
from fastapi import HTTPException
import numpy as np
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

    def test_coalescing_checks_every_onnx_input_and_preserves_the_window_mapping(self):
        feed = {
            "input_ids": np.array([[6, 7], [8, 9], [6, 7], [6, 7]], dtype=np.int64),
            "attention_mask": np.array([[1, 1], [1, 1], [1, 0], [1, 1]], dtype=np.int64),
        }
        with patch.object(server, "TEXT_DEDUP_WINDOWS", True):
            unique, mapping = server._coalesce_text_windows(feed, 4)
        self.assertEqual(mapping, [0, 1, 2, 0])
        self.assertEqual(len(unique["input_ids"]), 3)
        for name, values in feed.items():
            np.testing.assert_array_equal(unique[name][mapping], values)

    async def test_disconnected_or_timed_out_filter_callers_are_skipped_before_onnx_inference(self):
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
                await server._stop_text_batcher()

    async def test_one_builder_can_dispatch_to_two_inference_workers(self):
        loop = asyncio.get_running_loop()
        first_started = asyncio.Event()
        release_first = threading.Event()

        def first_worker(texts):
            self.assertEqual(texts, ["first request"])
            loop.call_soon_threadsafe(first_started.set)
            if not release_first.wait(timeout=2):
                raise RuntimeError("second worker did not finish before the first")
            return [[]]

        def second_worker(texts):
            self.assertEqual(texts, ["Contact alice@example.com now"])
            return [[{"entity_group": "private_email", "start": 8, "end": 25, "score": 0.99}]]

        with patch.object(server, "_session", Session()), \
             patch.object(server, "_opf_on_batch", first_worker), \
             patch.object(server, "_extra_text_workers", [second_worker]), \
             patch.object(server, "BATCH_MAX_SIZE", 1):
            completed_before = server._text_filter_counts["completed"]
            queued_before = sum(server._text_queue_wait_counts)
            await server._start_text_batcher()
            first = asyncio.create_task(server.filter_pii(server.FilterRequest(text="first request")))
            try:
                await asyncio.wait_for(first_started.wait(), timeout=1)
                second = await asyncio.wait_for(
                    server.filter_pii(server.FilterRequest(text="Contact alice@example.com now")),
                    timeout=1,
                )
                self.assertFalse(first.done())
                self.assertEqual(second.redacted, "Contact [EMAIL] now")
                release_first.set()
                self.assertEqual((await first).redacted, "first request")
                stats = (await server.health())["text_filter_stats"]
                self.assertEqual(stats["workers"], 2)
                self.assertEqual(stats["completed"] - completed_before, 2)
                self.assertEqual(sum(stats["queue_wait_counts"]) - queued_before, 2)
            finally:
                release_first.set()
                await asyncio.gather(first, return_exceptions=True)
                await server._stop_text_batcher()

    async def test_filter_queue_overload_sheds_503_with_structured_header(self):
        with patch.object(server, "_session", Session()), \
             patch.object(server, "TEXT_QUEUE_MAX_SIZE", 2, create=True):
            q = asyncio.Queue()
            loop = asyncio.get_running_loop()
            await q.put(("live-1", loop.create_future(), loop.time()))
            await q.put(("live-2", loop.create_future(), loop.time()))
            with patch.object(server, "_text_batch_queue", q):
                rejected_before = server._text_filter_counts["queue_full"]
                with self.assertRaises(HTTPException) as failure:
                    await server.filter_pii(server.FilterRequest(text="overflow"))
                self.assertEqual(server._text_filter_counts["queue_full"] - rejected_before, 1)
                self.assertEqual(failure.exception.status_code, 503)
                self.assertEqual(
                    (failure.exception.headers or {}).get("x-screenpipe-text-pii-error"),
                    "model_unavailable",
                )
