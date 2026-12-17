"""Offline HTTP contract checks. Do not load model credentials or embeddings."""
import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import app


class Stub:
    async def ask(self, raw_query, user_role):
        return {"answer": user_role, "sources": [], "passages": []}


class AccessTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app.app)
        self.addCleanup(self.client.close)
        for ctx in (patch.object(app, "rag_engine", Stub()),
                    patch.dict(os.environ, STAFF_ACCESS_KEY="test-only")):
            ctx.start()
            self.addCleanup(ctx.stop)

    def ask(self, key="", **fields):
        return self.client.post("/api/ask", json={"query": "loan", **fields},
                                headers={"Authorization": "Bearer " + key} if key else {})

    def test_public(self):
        self.assertEqual(self.ask().json()["answer"], "public")
        self.assertEqual(self.ask(user_role="vip_staff").status_code, 403)

    def test_key(self):
        self.assertEqual(self.ask("wrong").status_code, 403)
        self.assertEqual(self.ask("test-only").json()["answer"], "vip_staff")
        with patch.dict(os.environ, STAFF_ACCESS_KEY=""):
            self.assertEqual(self.ask("test-only").status_code, 403)

    def test_ui(self):
        self.assertIn("Policy Desk", self.client.get("/").text)
        self.assertIn("total_cases", self.client.get("/api/evaluation").json())
        self.assertEqual(self.ask(query=" ").status_code, 422)

    def test_local_documents(self):
        with patch.dict(os.environ, POLICY_OFFLINE="1"), TestClient(app.app) as api:
            def search(query, key=""):
                return api.post("/api/ask", json={"query": query}, headers={
                    "Authorization": "Bearer " + key if key else ""
                }).json()

            public = search("高净值客户跨境汇款特别豁免规则")
            staff = search("高净值客户跨境汇款特别豁免规则", "test-only")
            self.assertFalse(any("VIP" in p["title"] for p in public["passages"]))
            self.assertIn("VIP", staff["passages"][0]["title"])
            loan = search("First Home Loan 990101-01-1234")
            self.assertIn("Home Loan", loan["passages"][0]["title"])
            self.assertIn("[MYKAD_REDACTED]", loan["safe_query"])
