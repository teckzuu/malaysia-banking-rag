"""Regression checks for the demo listener, multilingual search and evaluation."""
import os
import socket
import unittest
from importlib.util import find_spec
from unittest.mock import AsyncMock, call, patch

from demo import HOST, bind_demo
from offline_policy import LocalPreview, expand_query


class LauncherTests(unittest.TestCase):
    def test_conflict_and_requested_port(self):
        with socket.socket() as busy:
            busy.bind((HOST, 0))
            busy.listen()
            port = busy.getsockname()[1]
            with patch.dict(os.environ, DEMO_PORT=str(port)), bind_demo() as listener:
                self.assertEqual(listener.getsockname()[0], HOST)
                self.assertNotEqual(listener.getsockname()[1], port)
        with patch.dict(os.environ, DEMO_PORT=str(port)), bind_demo() as listener:
            self.assertEqual(listener.getsockname(), (HOST, port))

    def test_automatic_and_invalid_port(self):
        with patch.dict(os.environ, DEMO_PORT="0"), bind_demo() as listener:
            self.assertGreater(listener.getsockname()[1], 0)
        for invalid in ("abc", "-1", "65536"):
            with patch.dict(os.environ, DEMO_PORT=invalid), self.assertRaises(SystemExit):
                bind_demo()


QUERIES = (
    "如何冻结我的账户？",
    "我的账户可能被盗用，怎么紧急锁定？",
    "怎样暂停所有转出交易？",
    "如何凍結我的帳戶？",
    "能不能先把网银锁住？",
)


class RetrievalTests(unittest.IsolatedAsyncioTestCase):
    async def test_offline_paraphrases(self):
        preview = LocalPreview()
        for question in QUERIES:
            with self.subTest(question=question):
                data = await preview.ask(question, "public")
                self.assertEqual(data["safe_query"], question)
                self.assertIn("Kill Switch", data["passages"][0]["text"])
                self.assertIn("outgoing", data["answer"])

    async def test_other_intents(self):
        for question in ("我的账户被冻结了，如何解冻？", "冻结信用卡", "如何申请个人贷款？"):
            self.assertEqual(expand_query(question), question)
        data = await LocalPreview().ask("如何申请个人贷款？", "public")
        self.assertIn("贷款", data["passages"][0]["title"])

    @unittest.skipUnless(find_spec("jieba"), "Use the full retrieval environment")
    def test_hybrid_without_network(self):
        from ingest import RAW_DOCUMENTS, chunk_documents
        from retriever import HybridRetriever

        with patch.dict(os.environ, EMBEDDING_API_KEY=""):
            engine = HybridRetriever(chunk_documents(RAW_DOCUMENTS))
        for question in QUERIES:
            with self.subTest(question=question):
                results, degraded = engine.search(question)
                self.assertFalse(degraded)
                self.assertIn("Kill Switch", results[0][0].text)


@unittest.skipUnless(find_spec("openai"), "Use the full evaluation environment")
class RetryTests(unittest.IsolatedAsyncioTestCase):
    def limited(self, hint="0", code="rate_limit_exceeded"):
        import httpx
        from openai import RateLimitError

        response = httpx.Response(429, headers={"retry-after": hint},
                                  request=httpx.Request("POST", "https://example.invalid"))
        return RateLimitError("limited", response=response, body={"code": code})

    async def test_recovers_and_respects_retry_after(self):
        from eval_rag import with_backoff

        op = AsyncMock(side_effect=[self.limited("6"), self.limited("bad"), "ok"])
        with patch("asyncio.sleep", new_callable=AsyncMock) as sleep:
            self.assertEqual(await with_backoff(op), "ok")
            self.assertEqual(sleep.await_args_list, [call(6), call(4)])

    async def test_bounded(self):
        from eval_rag import with_backoff
        from openai import RateLimitError

        op = AsyncMock(side_effect=self.limited())
        with patch("asyncio.sleep", new_callable=AsyncMock) as sleep:
            with self.assertRaises(RateLimitError):
                await with_backoff(op)
            self.assertEqual(op.await_count, 4)
            self.assertEqual(sleep.await_args_list, [call(2), call(4), call(8)])

    async def test_no_retry_for_quota_long_wait_or_other_error(self):
        from eval_rag import with_backoff

        for error in (self.limited(code="insufficient_quota"), self.limited("120"), ValueError()):
            op = AsyncMock(side_effect=error)
            with patch("asyncio.sleep", new_callable=AsyncMock) as sleep:
                with self.assertRaises(type(error)):
                    await with_backoff(op)
                sleep.assert_not_awaited()
