import json
from pathlib import Path
import tempfile
import unittest

from sfp_rat.common import read_json, redact
from sfp_rat.data import build_dataset
from sfp_rat.history import codex_sessions, normalize_export


class DataTests(unittest.TestCase):
    def test_codex_duplicate_user_and_final_phase(self):
        rows = [
            {"type": "session_meta", "payload": {"id": "one"}},
            {"type": "event_msg", "payload": {"type": "user_message", "message": "解释梯度累积"}},
            {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "解释梯度累积"}]}},
            {"type": "response_item", "payload": {"type": "message", "role": "assistant", "phase": "commentary", "content": [{"type": "output_text", "text": "我先思考一下"}]}},
            {"type": "response_item", "payload": {"type": "message", "role": "assistant", "phase": "final_answer", "content": [{"type": "output_text", "text": "多个批次累积梯度，再更新参数。"}]}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rollout-test.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            sessions = list(codex_sessions(path))
        self.assertEqual(len(sessions), 1)
        self.assertEqual(len(sessions[0]["messages"]), 2)
        self.assertEqual(sessions[0]["messages"][-1]["content"], "多个批次累积梯度，再更新参数。")

    def test_codex_abort_does_not_train_partial_answer(self):
        rows = [
            {"type": "event_msg", "payload": {"type": "user_message", "message": "解释问题"}},
            {"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "未完成"}]}},
            {"type": "event_msg", "payload": {"type": "turn_aborted"}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rollout-test.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            self.assertEqual(list(codex_sessions(path)), [])

    def test_opencode_parts_filter_tools_and_reasoning(self):
        value = {"info": {"id": "s1"}, "messages": [
            {"info": {"role": "user"}, "parts": [{"type": "text", "text": "解释问题"}]},
            {"info": {"role": "assistant"}, "parts": [
                {"type": "reasoning", "text": "内部内容"},
                {"type": "tool", "text": "执行日志"},
                {"type": "text", "text": "这是最终回答。"},
            ]},
        ]}
        result = list(normalize_export(value, "opencode", "x"))
        self.assertEqual(result[0]["messages"][-1]["content"], "这是最终回答。")

    def test_export_with_negative_feedback_filters_previous_target(self):
        session = {"source": "demo", "session_id": "a", "messages": [
            {"role": "user", "content": "解释梯度累积"},
            {"role": "assistant", "content": "错误的回答。"},
            {"role": "user", "content": "你搞错了，重新解释梯度累积。"},
            {"role": "assistant", "content": "先累积几个小批次的梯度，再更新参数。"},
        ]}
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "data"
            build_dataset([session], output, voice_ratio=0)
            data = read_json(output / "train.json")
            report = read_json(output / "report.json")
        self.assertEqual(len(data), 1)
        self.assertEqual(len(data[0]["conversations"]), 2)
        self.assertEqual(report["explicit_negative_followup"], 1)

    def test_multiturn_export_keeps_history_and_separate_target(self):
        session = {"session_id": "a", "messages": [
            {"role": "user", "content": "解释一个概念"},
            {"role": "assistant", "content": "这是第一条回答。"},
            {"role": "user", "content": "继续展开它的作用"},
            {"role": "assistant", "content": "这是下一条回答。"},
        ]}
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "data"
            build_dataset([session, session], output, voice_ratio=0)
            data = read_json(output / "train.json")
            corpus = read_json(output / "corpus.json")
        self.assertEqual(sorted(len(row["conversations"]) for row in data), [2, 4])
        self.assertEqual(len(corpus["messages"]), 4)
        self.assertEqual(len(corpus["targets"]), 2)

    def test_redaction(self):
        self.assertNotIn("person@example.com", redact("联系 person@example.com"))
        self.assertNotIn("secret-value", redact("api_key=secret-value"))


if __name__ == "__main__":
    unittest.main()
