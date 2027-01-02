"""Unit tests for automatic discussion recording, gap analysis, and flywheel export."""

import os
import tempfile
import unittest
from pathlib import Path

from aion.chat.telemetry import DiscussionRecorder, classify_request_source


class TestTelemetry(unittest.TestCase):

    def test_classify_request_source_local_vs_online(self):
        src_local, h1 = classify_request_source(client_ip="127.0.0.1", host_header="127.0.0.1:7071")
        self.assertEqual(src_local, "local")
        self.assertNotIn("127.0.0.1", h1)

        src_cf, h2 = classify_request_source(
            client_ip="127.0.0.1",
            host_header="demo.trycloudflare.com",
            cf_ip="198.51.100.7",
        )
        self.assertEqual(src_cf, "online")
        self.assertNotIn("198.51.100.7", h2)

        src_xff, _ = classify_request_source(
            client_ip="127.0.0.1",
            host_header="127.0.0.1:7071",
            forwarded_for="203.0.113.9, 10.0.0.1",
        )
        self.assertEqual(src_xff, "online")

    def test_record_feedback_review_gaps_and_flywheel(self):
        with tempfile.TemporaryDirectory() as tmp:
            mirror = Path(tmp) / "cloud_mirror"
            prev_env = os.environ.get("AION_TELEMETRY_DIR")
            os.environ["AION_TELEMETRY_DIR"] = str(mirror)
            try:
                rec = DiscussionRecorder(Path(tmp) / "telemetry")
                r1 = rec.record_turn(
                    session_id="pub-sess-1",
                    user_message="What is Project AION?",
                    assistant_reply="Project AION builds sovereign AI models from scratch.",
                    model_id="aion-v2",
                    model_name="AION-0.3-155M-v2",
                    param_count=113_273_600,
                    surface="public",
                    source="online",
                    client_hash="abc123def456",
                    turn_index=1,
                    abstained=False,
                    raw_entropy=0.12,
                    raw_top1_prob=0.98,
                )
                r2 = rec.record_turn(
                    session_id="pub-sess-1",
                    user_message="Explain Kubernetes networking policies in detail",
                    assistant_reply="I haven't been trained deeply on that yet.",
                    model_id="aion-v2",
                    model_name="AION-0.3-155M-v2",
                    param_count=113_273_600,
                    surface="public",
                    source="online",
                    client_hash="abc123def456",
                    turn_index=2,
                    abstained=True,
                    calibration_reason="low_confidence",
                    raw_entropy=3.15,
                    raw_top1_prob=0.38,
                    raw_preview="Kubernetes is a delicious soup...",
                )
                # Verify mirror received both records
                self.assertTrue((mirror / "discussions.jsonl").is_file())
                self.assertEqual(len((mirror / "discussions.jsonl").read_text(encoding="utf-8").splitlines()), 2)

                # Visitor rates r1 up and r2 down
                rec.set_feedback(r1["id"], "up")
                rec.set_feedback(r2["id"], "down")

                # Founder writes an ideal correction for r2
                rec.set_review(
                    r2["id"],
                    status="corrected_dpo",
                    ideal_reply="Kubernetes NetworkPolicies control pod-to-pod traffic using label selectors.",
                )

                sessions = rec.list_sessions()
                self.assertEqual(len(sessions), 1)
                self.assertEqual(sessions[0]["turn_count"], 2)
                self.assertEqual(sessions[0]["thumbs_up"], 1)
                self.assertEqual(sessions[0]["thumbs_down"], 1)

                summary = rec.analyze_training_gaps()
                self.assertEqual(summary["total_turns"], 2)
                self.assertEqual(summary["online_turns"], 2)
                self.assertEqual(summary["abstained_turns"], 1)
                self.assertEqual(summary["ready_for_sft"], 2)   # r1 (up) + r2 (corrected)
                self.assertEqual(summary["ready_for_dpo"], 1)   # r2 (ideal vs raw_preview)
                kws = {k["keyword"] for k in summary["top_gap_keywords"]}
                self.assertIn("kubernetes", kws)

                fly = rec.export_flywheel()
                self.assertEqual(fly["sft_count"], 2)
                self.assertEqual(fly["dpo_count"], 1)
                self.assertEqual(fly["dpo"][0]["rejected"], "Kubernetes is a delicious soup...")
            finally:
                if prev_env is None:
                    os.environ.pop("AION_TELEMETRY_DIR", None)
                else:
                    os.environ["AION_TELEMETRY_DIR"] = prev_env


if __name__ == "__main__":
    unittest.main()
