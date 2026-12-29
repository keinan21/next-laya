#!/usr/bin/env python3
"""Stdlib tests for the Next-Laya Decision Index adapter.

These tests run without torch, transformers, or laya installed.  Only the
stdlib and the Decision Index kit (for ``Engine``, ``Unsupported`` and
``validate``) are required.  The tests inject a fake tokenizer, a faithful
minimal copy of Laya 0.7.0's pure prompt builders, and fake logits.
"""

from __future__ import annotations

import ast
import copy
import importlib.util
import json
import math
import os
import subprocess
import sys
import types
import unittest
from pathlib import Path

import jev_next_laya_engine as jev
from decision_index.engines import Unsupported, validate


# ---------------------------------------------------------------------------
# Fake tokenizer / fake Laya primitives (no torch, transformers, or laya)
# ---------------------------------------------------------------------------


class FakeTokenizer:
    mask_token = "[MASK]"
    mask_token_id = 1
    pad_token_id = 0
    sep_token_id = 2
    cls_token_id = 3

    def __init__(self):
        self._vocab = {}
        self.calls = []

    def _id(self, token):
        value = self._vocab.get(token)
        if value is None:
            value = 10 + len(self._vocab)
            self._vocab[token] = value
        return value

    def __call__(self, text, add_special_tokens=False, truncation=False, max_length=None, **kwargs):
        self.calls.append(
            {
                "text": text,
                "add_special_tokens": add_special_tokens,
                "truncation": truncation,
                "max_length": max_length,
            }
        )
        tokens = str(text).split()
        if truncation and max_length is not None:
            tokens = tokens[: int(max_length)]
        return {"input_ids": [self._id(token) for token in tokens]}


class FakeDevice:
    def __init__(self, kind="cpu"):
        self.type = kind
        self.index = 0 if kind == "cuda" else None

    def __str__(self):
        return "cpu" if self.type == "cpu" else "cuda:0"


class FakeCommon:
    """Faithful pure subset of laya.common (0.7.0) used by the adapter."""

    QTYPES = {"choice": 0, "score": 1, "noul": 2}
    _DEFAULT_NOUL_LABELS = {"false": "false", "true": "true"}

    @staticmethod
    def encode_text(tok, text, **kwargs):
        return tok(text, **kwargs)

    @staticmethod
    def serialize_state(state):
        if isinstance(state, str):
            return state
        return json.dumps(state, ensure_ascii=False)

    @staticmethod
    def render_criterion(value):
        if isinstance(value, str):
            return value
        return json.dumps(value, ensure_ascii=False, separators=(", ", ": "), default=str)

    @classmethod
    def render_options(cls, q):
        t, crit = q["t"], q.get("crit")
        if t == "choice":
            return [
                str(k) if v is None or v == "" else "%s: %s" % (k, cls.render_criterion(v))
                for k, v in crit.items()
            ]
        crit = crit or {}
        false_label = cls._DEFAULT_NOUL_LABELS["false"]
        true_label = cls._DEFAULT_NOUL_LABELS["true"]
        false_crit, true_crit = crit.get("false"), crit.get("true")
        return [
            false_label
            + ": "
            + (
                cls.render_criterion(false_crit)
                if false_crit not in (None, "")
                else "no, the statement does not hold"
            ),
            true_label
            + ": "
            + (
                cls.render_criterion(true_crit)
                if true_crit not in (None, "")
                else "yes, the statement holds"
            ),
        ]

    @classmethod
    def build_head(cls, tok, q, head_max_len=192, option_order=None):
        mask_tok = tok.mask_token
        opts = cls.render_options(q)
        order = option_order if option_order is not None else list(range(len(opts)))
        ins = str(q["ins"]).replace(mask_tok, " ")
        head_ids = cls.encode_text(
            tok, "%s question: %s" % (q["t"], ins), add_special_tokens=False
        )["input_ids"]
        opt_ids = []
        for i in order:
            opt_tokens = cls.encode_text(
                tok,
                " " + opts[i].replace(mask_tok, " "),
                add_special_tokens=False,
                truncation=True,
                max_length=48,
            )["input_ids"]
            opt_ids.append([tok.mask_token_id] + opt_tokens)
        opt_budget = head_max_len - sum(len(o) for o in opt_ids)
        per_option = None
        if opt_budget < 16:
            per = max(4, (head_max_len - 16) // max(1, len(opt_ids)))
            per_option = per
            opt_ids = [o[:per] for o in opt_ids]
            opt_budget = head_max_len - sum(len(o) for o in opt_ids)
        head_ids = head_ids[: max(8, opt_budget)]
        ids = [tok.cls_token_id] + list(head_ids) + [tok.sep_token_id]
        markers = []
        for option_ids in opt_ids:
            markers.append(len(ids))
            ids.extend(option_ids)
        ids.append(tok.sep_token_id)
        return ids, markers, {
            "options": len(opt_ids),
            "options_distinct": len({tuple(o) for o in opt_ids}),
            "tokens_per_option": per_option,
        }

    @classmethod
    def build_sequence(
        cls,
        tok,
        state,
        q,
        max_len=512,
        head_max_len=192,
        option_order=None,
        truncate_left=False,
        state_ids=None,
        return_stats=False,
        return_truncation_stats=False,
        return_layout=False,
    ):
        ids, markers, stats = cls.build_head(
            tok, q, head_max_len, option_order=option_order
        )
        room = max(0, max_len - len(ids) - 1)
        if state_ids is None:
            state_ids = cls.encode_text(
                tok,
                cls.serialize_state(state).replace(tok.mask_token, " "),
                add_special_tokens=False,
            )["input_ids"]
        st = state_ids[max(0, len(state_ids) - room) :] if truncate_left else state_ids[:room]
        ids = ids + list(st) + [tok.sep_token_id]
        ids = ids[:max_len]
        markers = [m for m in markers if m < max_len]
        extra = ()
        if return_truncation_stats:
            extra = (
                {
                    "state_tokens": len(state_ids),
                    "state_tokens_used": len(st),
                    "state_tokens_dropped": len(state_ids) - len(st),
                    "truncated": len(st) < len(state_ids),
                },
            )
        if not return_stats:
            return (ids, markers) + extra
        return (ids, markers, stats) + extra

    @classmethod
    def state_room(cls, tok, q, max_len=512, head_max_len=192):
        head, _, _ = cls.build_head(tok, q, head_max_len)
        return max(0, max_len - len(head) - 1)


class FakeTrain:
    @staticmethod
    def to_internal(qid, question):
        if question.get("type") not in ("choice", "noul"):
            raise ValueError("question %r: unknown type %r" % (qid, question.get("type")))
        ins = question["instructions"]
        if not isinstance(ins, str):
            ins = json.dumps(ins, ensure_ascii=False)
        crit = question.get("criteria")
        if question.get("type") == "noul" and isinstance(crit, dict):
            crit = {str(k).lower(): v for k, v in crit.items()}
        return {"t": question["type"], "ins": ins, "crit": crit}


def make_engine(logits_fn=None, tok=None, common=None, train=None):
    """Build a NextLayaEngine instance without loading torch/laya/model.

    The adapter's public __call__ path, schema validation, native prompt
    guards and response assembly all execute; only the raw GPU forward is
    replaced by a logits supplier.
    """
    engine = jev.NextLayaEngine.__new__(jev.NextLayaEngine)
    engine._tok = tok or FakeTokenizer()
    engine._laya_common = common or FakeCommon
    engine._laya_train = train or FakeTrain
    engine._torch = object()
    engine._device = FakeDevice("cpu")
    engine._device_str = "cpu"
    engine._amp = False
    engine._batch_size = 16
    engine._model = object()
    engine._config = {}
    engine._forward_calls = []

    def _forward(records):
        engine._forward_calls.append([record["qid"] for record in records])
        if logits_fn is None:
            return [[0.0] * record["k"] for record in records]
        return logits_fn(records)

    engine._forward_records = _forward
    return engine


def fixed_logits(mapping):
    def _fn(records):
        return [list(mapping[record["qid"]]) for record in records]

    return _fn


def choice_question(keys=("z", "a", "m"), descriptions=None, instructions="Pick one"):
    descriptions = descriptions or {}
    criteria = {key: descriptions.get(key, "desc %s" % key) for key in keys}
    return {
        "q": {
            "type": "choice",
            "instructions": instructions,
            "criteria": criteria,
        }
    }


class NextLayaAdapterTests(unittest.TestCase):
    # -- 1. import / lazy imports ------------------------------------------

    def test_import_is_lazy_and_compiles(self):
        source_path = Path(jev.__file__)
        source = source_path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        forbidden = {"torch", "transformers", "laya", "safetensors", "huggingface_hub", "numpy"}
        top_level = []
        for node in tree.body:
            if isinstance(node, ast.Import):
                top_level.extend(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_level.append(node.module.split(".")[0])
        self.assertFalse(forbidden & set(top_level), top_level)
        self.assertNotIn("torch", vars(jev))
        self.assertNotIn("laya", vars(jev))
        self.assertNotIn("transformers", vars(jev))
        self.assertIsInstance(jev.NextLayaEngine, type)
        self.assertEqual(jev.NextLayaEngine.name, "next-laya")
        self.assertEqual(jev.LATENCY_DESCRIPTION, jev.NextLayaEngine.latency)
        self.assertEqual(
            jev.LATENCY_DESCRIPTION,
            "In-process request wall time including prompt construction "
            "and device synchronization; excludes model loading.",
        )
        result = subprocess.run(
            [sys.executable, "-m", "py_compile", str(source_path)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_constructor_rejects_bad_options_without_loading(self):
        self.assertTrue(jev._is_allowed_device("cuda:1"))
        self.assertTrue(jev._is_allowed_device("cuda:0"))
        for bad in ("cuda:-1", "cuda:", "cuda:01", "cuda:x", "tpu", None):
            self.assertFalse(jev._is_allowed_device(bad), bad)
        with self.assertRaises(ValueError):
            jev.NextLayaEngine(unknown_option=1)
        with self.assertRaises(ValueError):
            jev.NextLayaEngine(device="tpu")
        with self.assertRaises(ValueError):
            jev.NextLayaEngine(amp="yes")
        with self.assertRaises(ValueError):
            jev.NextLayaEngine(batch_size=0)
        with self.assertRaises(ValueError):
            jev.NextLayaEngine(batch_size=True)
        with self.assertRaises(ValueError):
            jev.NextLayaEngine(checkpoint="a", repo_id="b")
        with self.assertRaises(ValueError):
            jev.NextLayaEngine(checkpoint="")
        with self.assertRaises(ValueError):
            jev.NextLayaEngine(revision="")

    # -- 2. choice mapping order -------------------------------------------

    def test_choice_mapping_order_and_original_keys(self):
        state = "The sky is blue."
        questions = choice_question(keys=("z", "a", "m"))
        original = copy.deepcopy(questions)
        engine = make_engine(fixed_logits({"q": [0.0, 3.0, 1.0]}))
        response, raw = engine(state, questions)
        answer = response["answers"]["q"]
        self.assertEqual(answer["type"], "choice")
        self.assertEqual(answer["choice"], "a")
        self.assertEqual(list(answer["probabilities"]), ["z", "a", "m"])
        expected = jev.softmax_logits([0.0, 3.0, 1.0])
        for key, prob in zip(("z", "a", "m"), expected):
            self.assertAlmostEqual(answer["probabilities"][key], prob, places=15)
        validate(questions, response)
        self.assertEqual(questions, original)
        self.assertEqual(engine._forward_calls, [["q"]])
        json.dumps(response, allow_nan=False)
        json.dumps(raw, allow_nan=False)

        spec = jev.choice_spec("q", original["q"])
        self.assertEqual(spec["keys"], ["z", "a", "m"])
        self.assertEqual(spec["labels"], ["A", "B", "C"])
        self.assertEqual(list(spec["criteria"]), ["A", "B", "C"])
        self.assertEqual(spec["criteria_original"], original["q"]["criteria"])
        self.assertEqual(jev.canonical_choice_labels(3), ["A", "B", "C"])
        self.assertEqual(jev.canonical_choice_labels(28)[-1], "AB")

    def test_choice_none_and_empty_descriptions_preserved(self):
        spec = jev.choice_spec(
            "q",
            {
                "type": "choice",
                "instructions": "Pick",
                "criteria": {"z": None, "a": ""},
            },
        )
        self.assertEqual(list(spec["criteria"].values()), [None, ""])
        rendered = FakeCommon.render_options(FakeTrain.to_internal("q", spec["external"]))
        self.assertEqual(rendered, ["A", "B"])

    # -- 3. noul mapping ----------------------------------------------------

    def test_noul_mapping_order_and_p_true(self):
        for criteria in (
            {"true": "The statement holds.", "false": "The statement does not hold."},
            {"false": "The statement does not hold.", "true": "The statement holds."},
        ):
            questions = {
                "n": {
                    "type": "noul",
                    "instructions": "Is the text supported?",
                    "criteria": criteria,
                }
            }
            engine = make_engine(fixed_logits({"n": [0.0, 1.0]}))
            response, raw = engine("state", questions)
            answer = response["answers"]["n"]
            self.assertEqual(set(answer), {"type", "noul"})
            self.assertEqual(answer["type"], "noul")
            expected = jev.softmax_logits([0.0, 1.0])[1]
            self.assertEqual(answer["noul"], expected)
            self.assertNotEqual(round(answer["noul"], 4), answer["noul"])
            self.assertGreater(answer["noul"], 0.5)
            validate(questions, response)
            self.assertEqual(raw["questions"]["n"]["options"], 2)
            self.assertEqual(raw["questions"]["n"]["type"], "noul")
            json.dumps(response, allow_nan=False)
            json.dumps(raw, allow_nan=False)

            spec = jev.noul_spec("n", questions["n"])
            self.assertEqual(list(spec["criteria"]), ["true", "false"] if "true" in criteria and list(criteria)[0] == "true" else ["false", "true"])
            qi = FakeTrain.to_internal("n", spec["external"])
            rendered = FakeCommon.render_options(qi)
            self.assertEqual(len(rendered), 2)
            self.assertTrue(rendered[0].startswith("false: "))
            self.assertTrue(rendered[1].startswith("true: "))
            self.assertEqual(rendered[0], "false: The statement does not hold.")
            self.assertEqual(rendered[1], "true: The statement holds.")

    def test_noul_empty_and_one_sided_and_literal_descriptions(self):
        for question in (
            {"type": "noul", "instructions": "Is this true?"},
            {"type": "noul", "instructions": "Is this true?", "criteria": {}},
            {"type": "noul", "instructions": "Is this true?", "criteria": {"TRUE": "The claim is right"}},
            {"type": "noul", "instructions": "Is this true?", "criteria": {"false": "no", "true": "YES"}},
            {"type": "noul", "instructions": "Is this true?", "criteria": {"false": " true ", "true": "false"}},
        ):
            spec = jev.noul_spec("n", question)
            qi = FakeTrain.to_internal("n", spec["external"])
            rendered = FakeCommon.render_options(qi)
            self.assertEqual(len(rendered), 2)
            self.assertTrue(rendered[0].startswith("false: "))
            self.assertTrue(rendered[1].startswith("true: "))
            if "criteria" not in question or question["criteria"] == {}:
                self.assertEqual(rendered[0], "false: no, the statement does not hold")
                self.assertEqual(rendered[1], "true: yes, the statement holds")
            if question.get("criteria") == {"TRUE": "The claim is right"}:
                self.assertEqual(rendered[0], "false: no, the statement does not hold")
                self.assertEqual(rendered[1], "true: The claim is right")
                self.assertEqual(spec["criteria"], {"true": "The claim is right"})
            if question.get("criteria") in (
                {"false": "no", "true": "YES"},
                {"false": " true ", "true": "false"},
            ):
                self.assertEqual(spec["criteria"], {"false": None, "true": None})
                self.assertEqual(rendered[0], "false: no, the statement does not hold")
                self.assertEqual(rendered[1], "true: yes, the statement holds")

            engine = make_engine(fixed_logits({"n": [0.0, 1.0]}))
            response, _ = engine("state", {"n": question})
            validate({"n": question}, response)
            json.dumps(response, allow_nan=False)

    # -- 4. softmax / tie break --------------------------------------------

    def test_softmax_extreme_tie_and_nonfinite(self):
        self.assertEqual(jev.softmax_logits([1000, -1000]), [1.0, 0.0])
        tie = jev.softmax_logits([0.0, 0.0, 0.0])
        for value in tie:
            self.assertAlmostEqual(value, 1.0 / 3.0, places=15)
        self.assertAlmostEqual(sum(tie), 1.0, places=15)
        answer = jev.format_choice_answer(["z", "a", "m"], tie)
        self.assertEqual(answer["choice"], "z")
        self.assertEqual(list(answer["probabilities"]), ["z", "a", "m"])
        for bad in ([float("nan"), 0.0], [float("inf"), 0.0], [float("-inf"), 0.0]):
            with self.assertRaises(RuntimeError):
                jev.softmax_logits(bad)
        with self.assertRaises(ValueError):
            jev.softmax_logits([])

    def test_format_edge_cases(self):
        with self.assertRaises(RuntimeError):
            jev.format_noul_answer([0.5])
        with self.assertRaises(RuntimeError):
            jev.format_noul_answer([float("nan"), 1.0])
        with self.assertRaises(RuntimeError):
            jev.format_choice_answer(["a", "b"], [0.6, 0.6])
        with self.assertRaises(RuntimeError):
            jev.format_choice_answer(["a", "a"], [0.5, 0.5])
        self.assertEqual(jev.format_noul_answer([0.2, 0.8])["noul"], 0.8)

    # -- 5. guard branches --------------------------------------------------

    def _assert_unsupported_reason(self, fn, reason, qid="q"):
        with self.assertRaises(Unsupported) as ctx:
            fn()
        exc = ctx.exception
        self.assertIs(type(exc), Unsupported)
        self.assertIn(qid, str(exc))
        self.assertIn(reason, str(exc))
        return exc

    def _valid_stats(self, k=2):
        return {
            "options": k,
            "options_distinct": k,
            "tokens_per_option": None,
        }

    def _valid_state_stats(self, n=3):
        return {
            "state_tokens": n,
            "state_tokens_used": n,
            "state_tokens_dropped": 0,
            "truncated": False,
        }

    def test_guard_helpers_all_branches(self):
        # state drop
        for state_stats in (
            {"state_tokens": 5, "state_tokens_used": 4, "state_tokens_dropped": 1, "truncated": True},
            {"state_tokens": 5, "state_tokens_used": 4, "state_tokens_dropped": 0, "truncated": False},
            {"state_tokens": 5, "state_tokens_used": 5, "state_tokens_dropped": 1, "truncated": False},
        ):
            self._assert_unsupported_reason(
                lambda ss=state_stats: jev.guard_native_sequence(
                    "q", 2, [1, 2, 3], [1, 2], self._valid_stats(2), ss, 5
                ),
                "state_truncated",
            )
        # option > 48 tokens
        self._assert_unsupported_reason(
            lambda: jev.guard_option_tokens("q", [10, 49]), "option_truncated"
        )
        self.assertEqual(jev.guard_option_tokens("q", [10, 48]), [11, 49])
        # head-budget option cut
        self._assert_unsupported_reason(
            lambda: jev.guard_option_head_budget("q", [130, 120], 256),
            "option_head_budget",
        )
        budget = jev.guard_option_head_budget("q", [3, 3], 256)
        self.assertIsNone(budget["per_option"])
        self.assertEqual(budget["effective_opt_budget"], 250)
        # instruction cut
        self._assert_unsupported_reason(
            lambda: jev.guard_instruction_length("q", 9, 8), "instruction_truncated"
        )
        self.assertEqual(jev.guard_instruction_length("q", 8, 8), 8)
        # marker count mismatch
        self._assert_unsupported_reason(
            lambda: jev.guard_native_sequence(
                "q", 2, [1, 2], [1], self._valid_stats(2), self._valid_state_stats(), 3
            ),
            "option_markers_dropped",
        )
        # options collapsed
        bad_stats = self._valid_stats(2)
        bad_stats["options_distinct"] = 1
        self._assert_unsupported_reason(
            lambda bs=bad_stats: jev.guard_native_sequence(
                "q", 2, [1, 2], [1, 2], bs, self._valid_state_stats(), 3
            ),
            "options_collapsed",
        )
        # marker beyond max_len
        self._assert_unsupported_reason(
            lambda: jev.guard_native_sequence(
                "q", 2, [1, 2], [10, 512], self._valid_stats(2), self._valid_state_stats(), 3
            ),
            "head_beyond_max_len",
        )

    def test_engine_guard_failures_never_call_forward(self):
        # State truncation: 600 state tokens do not fit in 512.
        engine = make_engine(fixed_logits({"q": [0.0, 1.0]}))
        with self.assertRaises(Unsupported) as ctx:
            engine(" ".join("state%d" % i for i in range(600)), choice_question(keys=("z", "a")))
        self.assertIs(type(ctx.exception), Unsupported)
        self.assertIn("state_truncated", str(ctx.exception))
        self.assertEqual(engine._forward_calls, [])

        # Option > 48 tokens.
        long_desc = " ".join("word%d" % i for i in range(60))
        engine = make_engine(fixed_logits({"q": [0.0, 1.0]}))
        with self.assertRaises(Unsupported) as ctx:
            engine("state", choice_question(keys=("z", "a"), descriptions={"z": long_desc}))
        self.assertIs(type(ctx.exception), Unsupported)
        self.assertIn("option_truncated", str(ctx.exception))
        self.assertEqual(engine._forward_calls, [])

        # Head-budget option cut: 10 options ending at sum(opt_len)=241 > 240.
        keys = tuple("k%d" % i for i in range(10))
        descriptions = {}
        for index, key in enumerate(keys):
            word_count = 23 if index == 0 else 22  # marker-inclusive 25 vs 24
            descriptions[key] = " ".join("w%d" % j for j in range(word_count))
        engine = make_engine(fixed_logits({"q": [0.0] * 10}))
        with self.assertRaises(Unsupported) as ctx:
            engine("state", choice_question(keys=keys, descriptions=descriptions))
        self.assertIs(type(ctx.exception), Unsupported)
        self.assertIn("option_head_budget", str(ctx.exception))
        self.assertEqual(engine._forward_calls, [])

        # Instruction cut: >250 head tokens after short options.
        long_ins = " ".join("word%d" % i for i in range(260))
        engine = make_engine(fixed_logits({"q": [0.0, 1.0]}))
        with self.assertRaises(Unsupported) as ctx:
            engine(
                "state",
                choice_question(
                    keys=("z", "a"),
                    descriptions={"z": "one", "a": "two"},
                    instructions=long_ins,
                ),
            )
        self.assertIs(type(ctx.exception), Unsupported)
        self.assertIn("instruction_truncated", str(ctx.exception))
        self.assertEqual(engine._forward_calls, [])

    # -- 6. atomic multi-question ------------------------------------------

    def test_atomic_multi_question(self):
        long_desc = " ".join("word%d" % i for i in range(60))
        questions = {
            "first": {
                "type": "choice",
                "instructions": "Pick one",
                "criteria": {"a": "alpha", "b": "beta"},
            },
            "second": {
                "type": "choice",
                "instructions": "Pick one",
                "criteria": {"a": long_desc, "b": "beta"},
            },
        }
        engine = make_engine(fixed_logits({"first": [1.0, 0.0], "second": [1.0, 0.0]}))
        with self.assertRaises(Unsupported) as ctx:
            engine("state", questions)
        self.assertIs(type(ctx.exception), Unsupported)
        self.assertIn("second", str(ctx.exception))
        self.assertIn("option_truncated", str(ctx.exception))
        self.assertEqual(engine._forward_calls, [])
        self.assertNotIn("response", ctx.exception.__dict__)

        broken = {
            "first": {
                "type": "choice",
                "instructions": "Pick one",
                "criteria": {"a": "alpha", "b": "beta"},
            },
            "second": {
                "type": "choice",
                "instructions": "Pick one",
                "criteria": {"only": "one option"},
            },
        }
        engine = make_engine(fixed_logits({"first": [1.0, 0.0]}))
        with self.assertRaises(ValueError) as ctx:
            engine("state", broken)
        self.assertIs(type(ctx.exception), ValueError)
        self.assertEqual(engine._forward_calls, [])

        # A state that fits the first question but not the second must still
        # refuse the whole request before any forward.
        long_state = " ".join("t%d" % i for i in range(490))
        mixed = {
            "short": {
                "type": "choice",
                "instructions": "Pick one",
                "criteria": {"a": "a", "b": "b"},
            },
            "long": {
                "type": "choice",
                "instructions": "Pick one",
                "criteria": {"a": " ".join("u%d" % j for j in range(30)), "b": "b"},
            },
        }
        engine = make_engine(fixed_logits({"short": [1.0, 0.0], "long": [1.0, 0.0]}))
        with self.assertRaises(Unsupported) as ctx:
            engine(long_state, mixed)
        self.assertIs(type(ctx.exception), Unsupported)
        self.assertIn("long", str(ctx.exception))
        self.assertEqual(engine._forward_calls, [])

    # -- 7. schema failures -------------------------------------------------

    def test_schema_failures_are_plain_value_error(self):
        cases = []
        cases.append(("empty questions", "state", {}))
        cases.append(("questions not dict", "state", []))
        cases.append(("question not dict", "state", {"q": "x"}))
        cases.append(("missing type", "state", {"q": {"instructions": "x", "criteria": {"a": 1, "b": 2}}}))
        cases.append(("unknown type", "state", {"q": {"type": "score", "instructions": "x", "criteria": [1, 2]}}))
        cases.append(("missing instructions", "state", {"q": {"type": "choice", "criteria": {"a": 1, "b": 2}}}))
        cases.append(("none instructions", "state", {"q": {"type": "choice", "instructions": None, "criteria": {"a": 1, "b": 2}}}))
        for ins in ("", "   ", [], {}):
            cases.append(("empty instructions %r" % (ins,), "state", {"q": {"type": "choice", "instructions": ins, "criteria": {"a": 1, "b": 2}}}))
        cases.append(("tuple instructions", "state", {"q": {"type": "choice", "instructions": ("a",), "criteria": {"a": 1, "b": 2}}}))
        for criteria in (None, [], "ab", {}, {"a": 1}, {("%d" % i): i for i in range(256)}):
            cases.append(("bad choice criteria", "state", {"q": {"type": "choice", "instructions": "Pick", "criteria": criteria}}))
        for key in (1, None, "", ("x",)):
            cases.append(("bad choice key", "state", {"q": {"type": "choice", "instructions": "Pick", "criteria": {key: "d", "b": "d"}}}))
        cases.append(("bad noul criteria list", "state", {"q": {"type": "noul", "instructions": "Pick", "criteria": ["true", "false"]}}))
        cases.append(("unknown noul key", "state", {"q": {"type": "noul", "instructions": "Pick", "criteria": {"maybe": "x"}}}))
        cases.append(("noul key collision", "state", {"q": {"type": "noul", "instructions": "Pick", "criteria": {"true": "x", "True": "y"}}}))
        cases.append(("noul key collision case", "state", {"q": {"type": "noul", "instructions": "Pick", "criteria": {"FALSE": "x", "false": "y"}}}))
        cases.append(("empty qid", "state", {"": {"type": "noul", "instructions": "Pick"}}))
        cases.append(("bad state type", 5, {"q": {"type": "noul", "instructions": "Pick"}}))
        cases.append(("non-json state", {"x": {1, 2}}, {"q": {"type": "noul", "instructions": "Pick"}}))

        for name, state, questions in cases:
            with self.subTest(name=name):
                with self.assertRaises(ValueError) as ctx:
                    jev.validate_request(state, questions)
                self.assertIs(type(ctx.exception), ValueError)

                # The engine path must also not turn malformed schema into
                # Unsupported, nor call the forward pass.
                engine = make_engine()
                with self.assertRaises(ValueError) as engine_ctx:
                    engine(state, questions)
                self.assertIs(type(engine_ctx.exception), ValueError)
                self.assertEqual(engine._forward_calls, [])

    # -- 8. JSON / edge behaviors ------------------------------------------

    def test_empty_state_and_non_string_instructions_and_mask(self):
        instructions = {"task": "pilih", "detail": "warna langit"}
        questions = choice_question(
            keys=("z", "a"),
            descriptions={"z": "langit", "a": "rumput"},
            instructions=instructions,
        )
        tok = FakeTokenizer()
        engine = make_engine(fixed_logits({"q": [0.0, 1.0]}), tok=tok)
        response, raw = engine("", questions)
        validate(questions, response)
        json.dumps(response, allow_nan=False)
        json.dumps(raw, allow_nan=False)
        self.assertEqual(raw["state_tokens"], 0)
        self.assertEqual(raw["questions"]["q"]["state_tokens_used"], 0)
        self.assertEqual(raw["questions"]["q"]["state_tokens_dropped"], 0)
        head_texts = [call["text"] for call in tok.calls if call["text"].startswith("choice question: ")]
        self.assertTrue(head_texts)
        self.assertEqual(
            head_texts[-1],
            "choice question: " + json.dumps(instructions, ensure_ascii=False),
        )

        # Literal [MASK] text is replaced by Laya's mask sanitization.
        tok = FakeTokenizer()
        engine = make_engine(fixed_logits({"q": [0.0, 1.0]}), tok=tok)
        response, _ = engine("alpha [MASK] beta", questions)
        validate(questions, response)
        self.assertEqual(tok.calls[0]["text"], "alpha   beta")
        for call in tok.calls:
            self.assertNotIn("[MASK]", call["text"])

        # JSON object state is serialized by Laya.
        state_obj = {"claim": "x", "evidence": ["a", "b"]}
        tok = FakeTokenizer()
        engine = make_engine(fixed_logits({"q": [0.0, 1.0]}), tok=tok)
        response, raw = engine(state_obj, questions)
        validate(questions, response)
        self.assertEqual(
            tok.calls[0]["text"],
            json.dumps(state_obj, ensure_ascii=False),
        )
        json.dumps(raw, allow_nan=False)

    def test_response_envelope_raw_usage_and_protocol_contract(self):
        cases = [
            (
                "choice-3",
                "The sky is blue.",
                choice_question(keys=("z", "a", "m")),
                {"q": [0.0, 2.0, -1.0]},
            ),
            (
                "choice-2",
                "",
                choice_question(keys=("a", "b")),
                {"q": [1.0, 1.0]},
            ),
            (
                "noul-truefirst",
                {"claim": "x"},
                {
                    "q": {
                        "type": "noul",
                        "instructions": "Does the evidence support the claim?",
                        "criteria": {"true": "yes", "false": "no"},
                    }
                },
                {"q": [0.0, 1.0]},
            ),
            (
                "noul-emptycrit",
                "",
                {"q": {"type": "noul", "instructions": "Is this true?"}},
                {"q": [2.0, 0.0]},
            ),
        ]
        for name, state, questions, logits_map in cases:
            with self.subTest(name=name):
                engine = make_engine(fixed_logits(logits_map))
                response, raw = engine(state, questions)
                self.assertEqual(set(response), {"model", "answers", "usage"})
                self.assertEqual(response["model"], "next-laya")
                self.assertEqual(list(response["answers"]), list(questions))
                self.assertEqual(
                    set(response["usage"]), {"input_tokens", "questions"}
                )
                self.assertEqual(response["usage"]["questions"], len(questions))
                self.assertEqual(
                    response["usage"]["input_tokens"],
                    sum(
                        raw["questions"][qid]["input_tokens"]
                        for qid in questions
                    ),
                )
                validate(questions, response)
                for qid, question in questions.items():
                    answer = response["answers"][qid]
                    self.assertEqual(answer["type"], question["type"])
                    if question["type"] == "choice":
                        self.assertEqual(
                            set(answer["probabilities"]), set(question["criteria"])
                        )
                        self.assertAlmostEqual(
                            sum(answer["probabilities"].values()), 1.0, places=12
                        )
                        for prob in answer["probabilities"].values():
                            self.assertTrue(math.isfinite(prob))
                            self.assertGreaterEqual(prob, 0.0)
                            self.assertLessEqual(prob, 1.0)
                        best = max(
                            answer["probabilities"],
                            key=lambda key: answer["probabilities"][key],
                        )
                        self.assertEqual(answer["choice"], best)
                    else:
                        self.assertTrue(math.isfinite(answer["noul"]))
                        self.assertGreaterEqual(answer["noul"], 0.0)
                        self.assertLessEqual(answer["noul"], 1.0)
                json.dumps(response, allow_nan=False)
                json.dumps(raw, allow_nan=False)
                self.assertEqual(raw["state_tokens"], 0 if not state else raw["state_tokens"])
                self.assertEqual(raw["max_len"], 512)
                self.assertEqual(raw["head_max_len"], 256)
                self.assertEqual(raw["option_layout"], "sequential")
                self.assertEqual(raw["temperature_applied"], 1.0)
                self.assertEqual(raw["device"], "cpu")
                self.assertEqual(list(raw["questions"]), list(questions))

    # -- 9. no calibration / locked config / provenance ---------------------

    def test_no_calibration_despite_huge_config_temperature(self):
        cfg = {
            "head_layers": 2,
            "max_len": 512,
            "head_max_len": 256,
            "option_layout": "sequential",
            "temperature": [9999.0, 9999.0, 9999.0],
            "temperature_by_options": {"noul:2": 9999.0},
        }
        self.assertIs(jev.verify_locked_config(cfg), cfg)
        for bad_key, bad_value in (
            ("head_layers", 3),
            ("max_len", 1024),
            ("head_max_len", 192),
            ("option_layout", "parallel"),
        ):
            bad = dict(cfg)
            bad[bad_key] = bad_value
            with self.assertRaises(RuntimeError):
                jev.verify_locked_config(bad)
            with self.assertRaises(RuntimeError):
                jev.verify_locked_config({k: v for k, v in cfg.items() if k != bad_key})

        question = {"n": {"type": "noul", "instructions": "Is this true?"}}
        engine = make_engine(fixed_logits({"n": [0.0, 1.0]}))
        engine._config = cfg
        response, raw = engine("state", question)
        raw_softmax = jev.softmax_logits([0.0, 1.0])
        self.assertEqual(response["answers"]["n"]["noul"], raw_softmax[1])
        self.assertNotEqual(
            response["answers"]["n"]["noul"],
            round(raw_softmax[1], 4),
        )
        self.assertEqual(raw["temperature_applied"], 1.0)

        provenance = jev.build_provenance(
            jev.PINNED_REVISION, jev.WEIGHTS_SHA256, jev.WEIGHTS_BYTES, "0.7.0"
        )
        self.assertEqual(
            provenance,
            {
                "kind": "model",
                "model_id": "keinan21/next-laya",
                "revision": "11c55a83a8f7c8552911e27071a0be7d75eac527",
                "weights_path": "model.safetensors",
                "weights_sha256": "85f24b4c3cfec19c52e11870dfc7d6daa0fa3b113760778088c7630041eae06f",
                "weights_bytes": 287471824,
                "laya_version": "0.7.0",
                "encoder": "RikkaBotan/NexteraBERTv2-base",
                "encoder_revision": "4c7e93dfc8480cfd9e1d91e8070866242ea0da9c",
                "head_layers": 2,
                "max_len": 512,
                "head_max_len": 256,
                "option_layout": "sequential",
                "temperature_applied": 1.0,
                "training_data": "DecisionBank-260k English arm 2 (transfer regime; not Decision Index)",
                "training_seed": 20261224,
                "license_status": "other/research-only pending clearance; mixed DecisionBank sources",
            },
        )
        json.dumps(provenance, allow_nan=False)

    # -- optional pinned-Laya integration without model download -----------

    @unittest.skipUnless(
        importlib.util.find_spec("laya") is not None
        and importlib.util.find_spec("torch") is not None,
        "laya/torch not installed in this CPU-only test environment",
    )
    def test_pinned_laya_fitting_row_reports_zero_truncation(self):
        import laya
        from laya import common, train

        version = getattr(laya, "__version__", None)
        if version is not None and version != "0.7.0":
            self.skipTest("laya %r is not the pinned 0.7.0" % (version,))
        tok = FakeTokenizer()
        state = "The sky is blue."
        request = jev.validate_request(
            state,
            {
                "q": {
                    "type": "choice",
                    "instructions": "Which color is the sky?",
                    "criteria": {"blue": "blue", "red": "red"},
                }
            },
        )
        prepared = jev.prepare_native_records(state, request, tok, common, train)
        record = prepared["records"][0]
        self.assertEqual(record["diag"]["state_tokens_dropped"], 0)
        self.assertEqual(record["diag"]["options"], 2)
        self.assertEqual(record["diag"]["options_distinct"], 2)
        self.assertEqual(len(record["item"]["ids"]), record["diag"]["input_tokens"])


if __name__ == "__main__":
    unittest.main()
