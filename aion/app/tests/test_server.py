"""Live smoke test: boot the real server and hit its routes end to end."""

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from aion.app import api
from aion.app.server import build_server


class ServerSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        api.set_workspace_root(Path(cls._tmp.name))
        cls.httpd = build_server("127.0.0.1", 0)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=5)
        api.set_workspace_root(None)
        cls._tmp.cleanup()

    def _url(self, path):
        return f"http://127.0.0.1:{self.port}{path}"

    def _get(self, path):
        with urllib.request.urlopen(self._url(path), timeout=5) as resp:
            return resp.status, resp.read(), resp.headers.get("Content-Type", "")

    def _post(self, path, payload):
        req = urllib.request.Request(
            self._url(path), data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read())
            finally:
                e.close()

    def test_health_and_labs(self):
        status, body, _ = self._get("/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["status"], "ok")
        status, body, _ = self._get("/api/labs")
        self.assertEqual(status, 200)
        self.assertIn("projects", {l["id"] for l in json.loads(body)["labs"]})

    def test_index_and_static(self):
        status, body, ctype = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", ctype)
        _s, _b, ctype = self._get("/static/app.js")
        self.assertIn("javascript", ctype)

    def test_scratch_tokenize(self):
        status, body = self._post("/api/tokenize", {"text": "Hello WORLD"})
        self.assertEqual(status, 200)
        self.assertEqual(body["tokens"], ["hello", "world"])

    def test_project_and_dataset_flow(self):
        self.assertEqual(self._post("/api/projects/create", {"name": "SrvProj"})[0], 200)
        self._post("/api/datasets/create", {"project_id": "srvproj", "name": "C"})
        imp = self._post("/api/datasets/import_text",
                         {"project_id": "srvproj", "dataset_id": "c",
                          "text": "the cat\nthe dog", "split": "lines"})
        self.assertEqual(imp[0], 200)
        self.assertEqual(imp[1]["job"]["result"]["imported"], 2)
        an = self._post("/api/datasets/analyze",
                        {"project_id": "srvproj", "dataset_id": "c"})
        self.assertEqual(an[1]["statistics"]["documents"], 2)

    def test_duplicate_project_conflicts(self):
        self._post("/api/projects/create", {"name": "Dup"})
        status, body = self._post("/api/projects/create", {"name": "Dup"})
        self.assertEqual(status, 409)

    def test_unknown_project_404(self):
        status, _ = self._post("/api/projects/get", {"id": "ghost"})
        self.assertEqual(status, 404)

    def test_bad_input_400(self):
        status, _ = self._post("/api/projects/create", {"name": ""})
        self.assertEqual(status, 400)

    def test_unknown_endpoint_404(self):
        status, _ = self._post("/api/nope", {})
        self.assertEqual(status, 404)

    def test_inference_sse_streaming_and_evaluation_lab(self):
        from aion.engine import AionLM, AionLMConfig, AionModelStore
        from aion.tokenizers.bpe import ByteLevelBPETokenizer, CHAT_SPECIAL_TOKENS
        from aion.tokenizers.store import TokenizerStore
        from aion.workspace.store import ProjectStore

        self.assertEqual(self._post("/api/projects/create", {"name": "ChatProj"})[0], 200)
        self._post("/api/datasets/create", {"project_id": "chatproj", "name": "Notes"})
        self._post(
            "/api/datasets/import_text",
            {
                "project_id": "chatproj",
                "dataset_id": "notes",
                "text": "AION is an independent sovereign AI assistant.\nNever share your MoMo PIN over SMS.",
                "split": "lines",
            },
        )

        # Save a tiny AionLM + chat tokenizer directly into the project
        project = ProjectStore(Path(self._tmp.name)).open("chatproj")
        tok = ByteLevelBPETokenizer()
        res = tok.train(
            ["AION is an independent sovereign AI assistant. Never share your MoMo PIN."],
            vocab_size=290,
            extra_specials=CHAT_SPECIAL_TOKENS,
        )
        tok_manifest = TokenizerStore(project.dir("tokenizers")).save(tok, res, name="chat-tok")
        cfg = AionLMConfig(
            vocab_size=tok.vocab_size, d_model=32, n_layers=2, n_heads=4,
            n_kv_heads=2, d_ff=64, max_seq_len=128,
        )
        model = AionLM(cfg, seed=7)
        # Brief 6-step SFT so the smoke model emits real text tokens instead of random specials
        from aion.chat import ChatTemplate
        from aion.engine import SFTConfig, SFTTrainer
        ex = ChatTemplate.encode_sft_example(
            [
                {"role": "system", "content": "You are AION."},
                {"role": "user", "content": "What about MoMo PIN?"},
                {"role": "assistant", "content": "Never share your MoMo PIN over SMS."},
            ],
            tok,
            max_seq_len=128,
        )
        SFTTrainer(
            model, [ex] * 4, pad_id=tok.pad_id,
            config=SFTConfig(epochs=6, batch_size=4, learning_rate=1e-2, precision="fp32"),
        ).train()
        m_manifest = AionModelStore(project.dir("models")).save(
            model, name="AION-Smoke", stage="sft", tokenizer_id=tok_manifest["id"]
        )
        mid = m_manifest["id"]

        # Verify labs registry shows inference + evaluation active
        _, labs_raw, _ = self._get("/api/labs")
        labs_by_id = {l["id"]: l for l in json.loads(labs_raw)["labs"]}
        self.assertEqual(labs_by_id["inference"]["status"], "active")
        self.assertEqual(labs_by_id["evaluation"]["status"], "active")

        # List models + create chat session
        st, models_res = self._post("/api/models/list", {"project_id": "chatproj"})
        self.assertEqual(st, 200)
        self.assertEqual(models_res["models"][0]["id"], mid)

        st, sess_res = self._post(
            "/api/chat/sessions/create",
            {"project_id": "chatproj", "model_id": mid},
        )
        self.assertEqual(st, 200)
        sid = sess_res["session"]["id"]

        # Hit live SSE /api/chat/stream with RAG enabled
        req = urllib.request.Request(
            self._url("/api/chat/stream"),
            data=json.dumps({
                "project_id": "chatproj",
                "session_id": sid,
                "model_id": mid,
                "message": "What about MoMo PIN?",
                "max_new_tokens": 12,
                "temperature": 0.0,
                "use_rag": True,
            }).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
            raw_sse = resp.read().decode("utf-8")
        self.assertIn("event: start", raw_sse)
        self.assertIn("event: citations", raw_sse)
        self.assertIn("event: token", raw_sse)
        self.assertIn("event: done", raw_sse)

        # Feedback + Flywheel export
        st, fb = self._post(
            "/api/chat/feedback",
            {"project_id": "chatproj", "session_id": sid, "message_index": 1, "rating": "up"},
        )
        self.assertEqual(st, 200)
        st, fly = self._post("/api/chat/flywheel/export", {"project_id": "chatproj"})
        self.assertEqual(st, 200)
        self.assertEqual(fly["sft_count"], 1)

        # Evaluation Lab: dataset eval + side-by-side compare
        st, ev = self._post(
            "/api/eval/run",
            {"project_id": "chatproj", "model_id": mid, "dataset_id": "notes", "max_chunks": 2},
        )
        self.assertEqual(st, 200)
        self.assertGreater(ev["evaluation"]["bits_per_char"], 0.0)

        st, cmp_res = self._post(
            "/api/eval/compare",
            {
                "project_id": "chatproj",
                "model_a_id": mid,
                "model_b_id": mid,
                "prompt": "Hello AION",
                "max_new_tokens": 8,
            },
        )
        self.assertEqual(st, 200)
        self.assertIn("a", cmp_res)
        self.assertIn("b", cmp_res)

        # Public showcase routes: /chat, /api/public/models, /api/public/chat/stream
        st, html, ctype = self._get("/chat")
        self.assertEqual(st, 200)
        self.assertIn("text/html", ctype)
        self.assertIn(b"Meet AION.", html)

        st, pub_raw, _ = self._get("/api/public/models")
        self.assertEqual(st, 200)
        pub_models = json.loads(pub_raw)["models"]
        self.assertTrue(any(m["id"] == mid for m in pub_models))

        pub_req = urllib.request.Request(
            self._url("/api/public/chat/stream"),
            data=json.dumps({
                "model_id": mid,
                "session_id": "pub-smoke-1",
                "messages": [{"role": "user", "content": "What about MoMo PIN?"}],
                "max_new_tokens": 10,
                "temperature": 0.0,
            }).encode(),
            headers={
                "Content-Type": "application/json",
                "X-Forwarded-For": "203.0.113.42",
            },
            method="POST",
        )
        with urllib.request.urlopen(pub_req, timeout=10) as resp:
            self.assertEqual(resp.status, 200)
            pub_sse = resp.read().decode("utf-8")
        self.assertIn("event: start", pub_sse)
        self.assertIn("event: token", pub_sse)
        self.assertIn("event: done", pub_sse)
        self.assertIn('"record_id"', pub_sse)

        # Extract record_id from the final SSE done event and submit public feedback
        done_lines = [ln for ln in pub_sse.splitlines() if ln.startswith("data:") and '"record_id"' in ln]
        done_payload = json.loads(done_lines[-1][len("data:"):].strip())
        rec_id = done_payload["record_id"]
        self.assertTrue(rec_id.startswith("rec-"))

        st, fb_pub = self._post("/api/public/chat/feedback", {"record_id": rec_id, "rating": "up"})
        self.assertEqual(st, 200)
        self.assertTrue(fb_pub["ok"])

        # Verify automatic telemetry recorded the online public discussion & unified flywheel
        st, tel_sum = self._post("/api/telemetry/summary", {"project_id": "chatproj"})
        self.assertEqual(st, 200)
        self.assertGreaterEqual(tel_sum["online_turns"], 1)
        self.assertEqual(tel_sum["thumbs_up"], 1)

        st, tel_sess = self._post("/api/telemetry/sessions", {"project_id": "chatproj"})
        self.assertEqual(st, 200)
        self.assertTrue(any(s["session_id"] == "pub-smoke-1" for s in tel_sess["sessions"]))

        # Offline real-time query triggers immediate self-awareness abstention with suggestions
        rt_req = urllib.request.Request(
            self._url("/api/public/chat/stream"),
            data=json.dumps({
                "model_id": mid,
                "messages": [{"role": "user", "content": "What is the price of Bitcoin today?"}],
                "max_new_tokens": 16,
            }).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(rt_req, timeout=10) as resp:
            self.assertEqual(resp.status, 200)
            rt_sse = resp.read().decode("utf-8")
        self.assertIn('"abstained": true', rt_sse)
        self.assertIn('"offline_realtime"', rt_sse)
        self.assertIn('"suggestions"', rt_sse)

    def test_public_only_mode_locks_internal_routes(self):
        pub_srv = build_server("127.0.0.1", 0, public_only=True, public_project="chatproj")
        pub_port = pub_srv.server_address[1]
        t = threading.Thread(target=pub_srv.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{pub_port}/", timeout=5) as r:
                self.assertEqual(r.status, 200)
                self.assertIn(b"Meet AION.", r.read())

            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(f"http://127.0.0.1:{pub_port}/api/labs", timeout=5)
            self.assertEqual(ctx.exception.code, 403)
            ctx.exception.close()

            req = urllib.request.Request(
                f"http://127.0.0.1:{pub_port}/api/projects/list",
                data=b"{}", headers={"Content-Type": "application/json"}, method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx2:
                urllib.request.urlopen(req, timeout=5)
            self.assertEqual(ctx2.exception.code, 403)
            ctx2.exception.close()

            # Telemetry read endpoints must also be strictly locked in --public mode
            req_tel = urllib.request.Request(
                f"http://127.0.0.1:{pub_port}/api/telemetry/summary",
                data=b'{"project_id":"chatproj"}',
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx3:
                urllib.request.urlopen(req_tel, timeout=5)
            self.assertEqual(ctx3.exception.code, 403)
            ctx3.exception.close()
        finally:
            pub_srv.shutdown()
            pub_srv.server_close()
            t.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
