#!/usr/bin/env python3
"""Decision Index engine adapter for keinan21/next-laya (DecisionBank arm 2).

This module implements the ``decision_index.engines.Engine`` contract using the
pinned Laya 0.7.0 native rendering (MAX_LEN=512, HEAD_MAX_LEN=256, sequential
option layout).  It intentionally refuses every request that would require
silently truncating state text, instructions, or option text, and it returns
raw softmax probabilities (temperature 1.0, no calibration, no rounding).

Only stdlib modules and ``decision_index.engines`` are imported at module import
time.  Torch, transformers, safetensors, huggingface_hub, and laya are imported
lazily when the engine is constructed or when runtime methods are called.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import platform
import sys
from collections.abc import Mapping
from importlib import metadata as importlib_metadata
from pathlib import Path

from decision_index.engines import Engine, Unsupported

MODEL_NAME = "next-laya"
MODEL_REPO = "keinan21/next-laya"
PINNED_REVISION = "11c55a83a8f7c8552911e27071a0be7d75eac527"
WEIGHTS_PATH = "model.safetensors"
WEIGHTS_BYTES = 287471824
WEIGHTS_SHA256 = "85f24b4c3cfec19c52e11870dfc7d6daa0fa3b113760778088c7630041eae06f"
ENCODER_REPO = "RikkaBotan/NexteraBERTv2-base"
ENCODER_REVISION = "4c7e93dfc8480cfd9e1d91e8070866242ea0da9c"
PINNED_LAYA_VERSION = "0.7.0"

MAX_LEN = 512
HEAD_MAX_LEN = 256
HEAD_LAYERS = 2
OPTION_LAYOUT = "sequential"
MAX_OPTION_TOKENS = 48
MIN_OPTION_HEAD_BUDGET = 16
MIN_INSTRUCTION_HEAD = 8
MIN_OPTIONS = 2
MAX_OPTIONS = 255
DEFAULT_BATCH_SIZE = 16
DEFAULT_CHECKPOINT = MODEL_REPO
ALLOWED_DEVICES = ("auto", "cuda", "cuda:0", "cpu")
ALLOWED_OPTIONS = frozenset({"checkpoint", "repo_id", "revision", "device", "amp", "batch_size"})


def _is_allowed_device(device_option) -> bool:
    """Accept the legacy names plus explicit CUDA indices such as ``cuda:1``."""
    if device_option in ALLOWED_DEVICES:
        return True
    if isinstance(device_option, str) and device_option.startswith("cuda:"):
        suffix = device_option[len("cuda:") :]
        return bool(suffix) and suffix.isdigit() and str(int(suffix)) == suffix
    return False

LATENCY_DESCRIPTION = (
    "In-process request wall time including prompt construction "
    "and device synchronization; excludes model loading."
)


# ---------------------------------------------------------------------------
# Pure helpers: schema, labels, guards, softmax, response construction
# ---------------------------------------------------------------------------

def canonical_choice_labels(count: int) -> list[str]:
    """Deterministic option labels: A..Z, then AA, AB, ... (bijective base-26)."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("option count must be a non-negative integer")
    labels = []
    for index in range(count):
        value = index
        label = ""
        while True:
            label = chr(ord("A") + (value % 26)) + label
            value = value // 26 - 1
            if value < 0:
                break
        labels.append(label)
    return labels


def laya_instruction_text(instructions) -> str:
    """The exact instruction string Laya's ``_to_internal`` produces."""
    if isinstance(instructions, str):
        return instructions
    return json.dumps(instructions, ensure_ascii=False)


def validate_instructions(qid: str, instructions) -> object:
    """Mirror Laya's ``_check_question`` instruction checks; return raw value."""
    if instructions is None:
        raise ValueError(f"{qid}: instructions must not be None")
    if isinstance(instructions, str) and not instructions.strip():
        raise ValueError(f"{qid}: instructions must not be empty")
    if isinstance(instructions, (list, dict)) and not instructions:
        raise ValueError(f"{qid}: instructions must not be empty")
    if not isinstance(instructions, (str, dict, list, int, float)):
        raise ValueError(
            f"{qid}: instructions must be a string, dict, list, or number, "
            f"got {type(instructions).__name__}"
        )
    return instructions


def normalize_noul_criteria(qid: str, criteria) -> dict:
    """Normalize Decision Index noul criteria to Laya's lowercase true/false keys."""
    if criteria is None:
        return {}
    if not isinstance(criteria, dict):
        raise ValueError(
            f"{qid}: noul criteria must be a dict keyed only 'true'/'false' or omitted"
        )
    normalized = {}
    seen = {}
    for key, value in criteria.items():
        norm = str(key).lower()
        if norm not in ("true", "false"):
            raise ValueError(
                f"{qid}: unknown noul criteria key {key!r}; only 'true'/'false' allowed"
            )
        if norm in seen:
            raise ValueError(
                f"{qid}: noul criteria keys {seen[norm]!r} and {key!r} collide as {norm!r}"
            )
        seen[norm] = key
        if isinstance(value, str) and value.strip().lower() in ("yes", "no", "true", "false"):
            value = None
        normalized[norm] = value
    return normalized


def choice_spec(qid: str, question: dict) -> dict:
    """Validate one choice question and return its normalized external spec."""
    if not isinstance(question, dict):
        raise ValueError(f"{qid}: question definition must be a dict")
    if "instructions" not in question:
        raise ValueError(f"{qid}: missing 'instructions'")
    instructions = validate_instructions(qid, question.get("instructions"))
    criteria = question.get("criteria")
    if not isinstance(criteria, dict):
        raise ValueError(f"{qid}: choice criteria must be a dict of option_key -> description")
    if not (MIN_OPTIONS <= len(criteria) <= MAX_OPTIONS):
        raise ValueError(
            f"{qid}: choice criteria must contain 2..255 options, got {len(criteria)}"
        )
    keys = list(criteria.keys())
    for key in keys:
        if not isinstance(key, str) or not key:
            raise ValueError(f"{qid}: choice option keys must be non-empty strings, got {key!r}")
    labels = canonical_choice_labels(len(keys))
    canonical = {labels[i]: criteria[keys[i]] for i in range(len(keys))}
    external = {"type": "choice", "instructions": instructions, "criteria": canonical}
    return {
        "qid": qid,
        "type": "choice",
        "instructions": instructions,
        "instructions_internal": laya_instruction_text(instructions),
        "keys": keys,
        "labels": labels,
        "criteria": canonical,
        "criteria_original": {key: criteria[key] for key in keys},
        "external": external,
    }


def noul_spec(qid: str, question: dict) -> dict:
    """Validate one noul question and return its normalized external spec."""
    if not isinstance(question, dict):
        raise ValueError(f"{qid}: question definition must be a dict")
    if "instructions" not in question:
        raise ValueError(f"{qid}: missing 'instructions'")
    instructions = validate_instructions(qid, question.get("instructions"))
    criteria = normalize_noul_criteria(qid, question.get("criteria"))
    external = {"type": "noul", "instructions": instructions, "criteria": criteria}
    return {
        "qid": qid,
        "type": "noul",
        "instructions": instructions,
        "instructions_internal": laya_instruction_text(instructions),
        "keys": None,
        "labels": None,
        "criteria": criteria,
        "criteria_original": None,
        "external": external,
    }


def validate_request(state, questions) -> dict:
    """Validate and normalize a whole Decision Index request.

    Schema/type failures raise plain ``ValueError``.  Capacity checks happen
    later and raise ``decision_index.engines.Unsupported``.
    """
    if not isinstance(state, (str, dict, list)):
        raise ValueError(f"state must be a string, dict, or list, got {type(state).__name__}")
    if not isinstance(state, str):
        try:
            json.dumps(state, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"state is not JSON-serializable: {exc}") from exc
    if not isinstance(questions, dict) or not questions:
        raise ValueError("questions must be a non-empty mapping of qid -> question")
    specs = []
    for qid, question in questions.items():
        if not isinstance(qid, str) or not qid.strip():
            raise ValueError(f"question id must be a non-empty string, got {qid!r}")
        if not isinstance(question, dict):
            raise ValueError(f"{qid}: question definition must be a dict")
        qtype = question.get("type")
        if qtype == "choice":
            spec = choice_spec(qid, question)
        elif qtype == "noul":
            spec = noul_spec(qid, question)
        else:
            raise ValueError(f"{qid}: unknown or unsupported question type {qtype!r}")
        specs.append(spec)
    return {"state": state, "questions": specs, "qids": [spec["qid"] for spec in specs]}


def guard_option_tokens(qid: str, full_option_lengths) -> list[int]:
    """Refuse Laya's silent 48-token option cap; return marker-inclusive lengths."""
    lengths = []
    for index, token_count in enumerate(full_option_lengths):
        if token_count > MAX_OPTION_TOKENS:
            raise Unsupported(
                f"{qid}: option_truncated: option {index} needs {token_count} tokens "
                f"> {MAX_OPTION_TOKENS} (native Laya cap)"
            )
        lengths.append(1 + int(token_count))  # +1 for the [MASK] marker
    if not lengths:
        raise RuntimeError(f"{qid}: question has no rendered options")
    return lengths


def guard_option_head_budget(qid: str, option_lengths, head_max_len: int = HEAD_MAX_LEN) -> dict:
    """Detect and refuse Laya's head-budget option re-slicing."""
    if not option_lengths:
        raise RuntimeError(f"{qid}: question has no option token lengths")
    option_lengths = [int(x) for x in option_lengths]
    opt_budget = int(head_max_len) - sum(option_lengths)
    per_option = None
    if opt_budget < MIN_OPTION_HEAD_BUDGET:
        k = len(option_lengths)
        per_option = max(4, (int(head_max_len) - 16) // max(1, k))
        too_long = [(i, length) for i, length in enumerate(option_lengths) if length > per_option]
        if too_long:
            i, length = too_long[0]
            raise Unsupported(
                f"{qid}: option_head_budget: option {i} has {length} tokens; "
                f"head budget would slice options to {per_option} tokens"
            )
    effective_opt_budget = int(head_max_len) - sum(option_lengths)
    return {
        "opt_budget": opt_budget,
        "per_option": per_option,
        "effective_opt_budget": effective_opt_budget,
        "option_lengths": option_lengths,
    }


def guard_instruction_length(qid: str, full_head_len: int, effective_opt_budget: int) -> int:
    """Detect and refuse Laya's silent instruction truncation."""
    limit = max(MIN_INSTRUCTION_HEAD, int(effective_opt_budget))
    if int(full_head_len) > limit:
        raise Unsupported(
            f"{qid}: instruction_truncated: instruction head needs {full_head_len} "
            f"tokens, native limit is {limit}"
        )
    return limit


def guard_native_sequence(
    qid: str,
    expected_k: int,
    seq,
    markers,
    stats: dict,
    state_stats: dict,
    state_ids_len: int,
    max_len: int = MAX_LEN,
) -> dict:
    """Verify the sequence returned by pinned Laya lost nothing."""
    if not isinstance(stats, dict):
        raise RuntimeError(f"{qid}: missing option stats from build_sequence")
    if stats.get("options") != expected_k or len(markers) != expected_k:
        raise Unsupported(
            f"{qid}: option_markers_dropped: expected {expected_k} options/markers, "
            f"got options={stats.get('options')!r}, markers={len(markers)}"
        )
    if stats.get("options_distinct") != expected_k:
        raise Unsupported(
            f"{qid}: options_collapsed: {stats.get('options_distinct')!r} distinct option "
            f"spans for {expected_k} options"
        )
    if not isinstance(state_stats, dict):
        raise RuntimeError(f"{qid}: missing state_stats from build_sequence")
    if (
        state_stats.get("truncated") is not False
        or state_stats.get("state_tokens_dropped") != 0
        or state_stats.get("state_tokens_used") != state_stats.get("state_tokens")
        or state_stats.get("state_tokens") != int(state_ids_len)
    ):
        raise Unsupported(
            f"{qid}: state_truncated: state tokens={state_stats.get('state_tokens')!r}, "
            f"used={state_stats.get('state_tokens_used')!r}, "
            f"dropped={state_stats.get('state_tokens_dropped')!r}, "
            f"truncated={state_stats.get('truncated')!r}, expected={state_ids_len}"
        )
    for index, marker in enumerate(markers):
        if (
            isinstance(marker, bool)
            or not isinstance(marker, int)
            or marker < 0
            or marker >= int(max_len)
        ):
            raise Unsupported(
                f"{qid}: head_beyond_max_len: marker {index} at {marker!r} is outside "
                f"[0, {max_len})"
            )
    return {
        "options": int(stats["options"]),
        "options_distinct": int(stats["options_distinct"]),
        "tokens_per_option": (
            None if stats.get("tokens_per_option") is None else int(stats["tokens_per_option"])
        ),
        "state_tokens": int(state_stats["state_tokens"]),
        "state_tokens_used": int(state_stats["state_tokens_used"]),
        "state_tokens_dropped": int(state_stats["state_tokens_dropped"]),
        "sequence_tokens": len(seq),
    }


def softmax_logits(logits) -> list[float]:
    """Stable fp32 softmax over raw logits (temperature 1.0, no calibration)."""
    values = [float(x) for x in logits]
    if not values:
        raise ValueError("empty logits")
    if not all(math.isfinite(x) for x in values):
        raise RuntimeError("non-finite logits")
    maximum = max(values)
    exps = [math.exp(x - maximum) for x in values]
    total = sum(exps)
    if not math.isfinite(total) or total <= 0.0:
        raise RuntimeError("bad softmax denominator")
    return [e / total for e in exps]


def format_choice_answer(keys, probs) -> dict:
    """Format a choice answer; argmax tie picks the first criteria key."""
    keys = [str(key) for key in keys]
    probs = [float(p) for p in probs]
    if not keys or len(keys) != len(probs):
        raise RuntimeError("choice keys/probabilities length mismatch")
    if len(set(keys)) != len(keys):
        raise RuntimeError("duplicate choice keys")
    for p in probs:
        if not math.isfinite(p) or not (0.0 <= p <= 1.0):
            raise RuntimeError(f"invalid choice probability {p!r}")
    if abs(sum(probs) - 1.0) > 0.01:
        raise RuntimeError(f"choice probabilities do not sum to 1: {sum(probs)!r}")
    best_i = max(range(len(probs)), key=lambda i: probs[i])
    # max() above returns the first index on an exact tie (deterministic).
    if probs[best_i] != max(probs):
        raise RuntimeError("argmax invariant failed")
    probabilities = {keys[i]: probs[i] for i in range(len(keys))}
    if list(probabilities.keys()) != keys:
        raise RuntimeError("probability key order mismatch")
    choice_key = keys[best_i]
    if choice_key not in probabilities:
        raise RuntimeError("chosen key missing from probabilities")
    return {"type": "choice", "choice": choice_key, "probabilities": probabilities}


def format_noul_answer(probs) -> dict:
    """Return P(true) from the canonical [false, true] option probabilities."""
    probs = [float(p) for p in probs]
    if len(probs) != 2:
        raise RuntimeError(f"noul requires exactly 2 options [false, true], got {len(probs)}")
    for p in probs:
        if not math.isfinite(p) or not (0.0 <= p <= 1.0):
            raise RuntimeError(f"invalid noul probability {p!r}")
    return {"type": "noul", "noul": probs[1]}


def build_response(model_name: str, qid_order, answers: dict, usage: dict) -> dict:
    """Build the exact kit response envelope preserving qid order."""
    qid_order = list(qid_order)
    if not isinstance(answers, dict) or set(answers) != set(qid_order):
        raise RuntimeError("answers do not match request qids")
    ordered = {}
    for qid in qid_order:
        ordered[qid] = answers[qid]
    if not isinstance(usage, dict):
        raise RuntimeError("usage must be a dict")
    return {
        "model": str(model_name),
        "answers": ordered,
        "usage": {
            "input_tokens": int(usage["input_tokens"]),
            "questions": int(usage["questions"]),
        },
    }


def build_raw_diagnostics(
    state_tokens: int,
    device: str,
    question_diagnostics: dict,
    max_len: int = MAX_LEN,
    head_max_len: int = HEAD_MAX_LEN,
    option_layout: str = OPTION_LAYOUT,
    temperature_applied: float = 1.0,
) -> dict:
    """JSON-safe raw diagnostics (no tensors, no logits arrays)."""
    raw_questions = {}
    for qid, diag in question_diagnostics.items():
        raw_questions[str(qid)] = {
            "type": str(diag["type"]),
            "options": int(diag["options"]),
            "input_tokens": int(diag["input_tokens"]),
            "state_tokens_used": int(diag["state_tokens_used"]),
            "state_tokens_dropped": int(diag["state_tokens_dropped"]),
            "state_room": int(diag["state_room"]),
            "options_distinct": int(diag["options_distinct"]),
            "tokens_per_option": (
                None
                if diag.get("tokens_per_option") is None
                else int(diag["tokens_per_option"])
            ),
        }
    return {
        "state_tokens": int(state_tokens),
        "max_len": int(max_len),
        "head_max_len": int(head_max_len),
        "option_layout": str(option_layout),
        "temperature_applied": float(temperature_applied),
        "device": str(device),
        "questions": raw_questions,
    }


def verify_locked_config(cfg) -> dict:
    """Assert the checkpoint config matches the locked Next-Laya arena."""
    if not isinstance(cfg, dict):
        raise RuntimeError("rl_agent_config.json must contain a JSON object")
    expected = {
        "head_layers": HEAD_LAYERS,
        "max_len": MAX_LEN,
        "head_max_len": HEAD_MAX_LEN,
        "option_layout": OPTION_LAYOUT,
    }
    for key, wanted in expected.items():
        actual = cfg.get(key)
        if actual != wanted:
            raise RuntimeError(
                f"checkpoint config {key}={actual!r} != locked value {wanted!r}"
            )
    return cfg


def build_provenance(
    revision: str,
    weights_sha256: str,
    weights_bytes: int,
    laya_version: str,
) -> dict:
    """JSON-serializable provenance written under ``model_source``."""
    return {
        "kind": "model",
        "model_id": MODEL_REPO,
        "revision": str(revision),
        "weights_path": WEIGHTS_PATH,
        "weights_sha256": str(weights_sha256),
        "weights_bytes": int(weights_bytes),
        "laya_version": str(laya_version),
        "encoder": ENCODER_REPO,
        "encoder_revision": ENCODER_REVISION,
        "head_layers": HEAD_LAYERS,
        "max_len": MAX_LEN,
        "head_max_len": HEAD_MAX_LEN,
        "option_layout": OPTION_LAYOUT,
        "temperature_applied": 1.0,
        "training_data": "DecisionBank-260k English arm 2 (transfer regime; not Decision Index)",
        "training_seed": 20261224,
        "license_status": "other/research-only pending clearance; mixed DecisionBank sources",
    }


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Native Laya preparation and response assembly (tokenizer/torch injected)
# ---------------------------------------------------------------------------

def _encode_ids(tok, text: str, common, **kwargs) -> list[int]:
    encoder = getattr(common, "encode_text", None)
    out = encoder(tok, text, **kwargs) if encoder is not None else tok(text, **kwargs)
    if isinstance(out, Mapping) or hasattr(out, "get"):
        ids = out.get("input_ids")
    elif hasattr(out, "input_ids"):
        ids = out.input_ids
    else:
        ids = out
    if not isinstance(ids, (list, tuple)):
        raise RuntimeError(f"tokenizer did not return a token list (got {type(ids).__name__})")
    return list(ids)


def _tokenizer_special_tokens_ok(tok) -> bool:
    for attr in ("mask_token", "mask_token_id", "pad_token_id", "sep_token_id", "cls_token_id"):
        if getattr(tok, attr, None) is None:
            return False
    return isinstance(getattr(tok, "mask_token", None), str) and bool(tok.mask_token)


def prepare_native_records(state, request: dict, tok, common, train) -> dict:
    """Tokenize the full state and guard/compose every question before forward.

    No model/forward call happens here.  Any capacity violation raises
    ``Unsupported`` for the whole request; schema errors already raised
    ``ValueError`` in ``validate_request``.
    """
    state_text = common.serialize_state(state).replace(tok.mask_token, " ")
    state_ids = _encode_ids(tok, state_text, common, add_special_tokens=False)
    state_ids_len = len(state_ids)
    records = []
    for spec in request["questions"]:
        qid = spec["qid"]
        qtype = spec["type"]
        qi = train.to_internal(qid, spec["external"])
        if not isinstance(qi, dict) or qi.get("t") != qtype:
            raise RuntimeError(
                f"{qid}: to_internal returned unexpected question shape {qi!r}"
            )
        if qi.get("ins") != spec["instructions_internal"]:
            raise RuntimeError(
                f"{qid}: to_internal instruction text differs from Laya JSON rendering"
            )
        rendered = common.render_options(qi)
        expected_k = len(spec["keys"]) if qtype == "choice" else 2
        if len(rendered) != expected_k:
            raise RuntimeError(
                f"{qid}: render_options returned {len(rendered)} options, expected {expected_k}"
            )

        mask_token = tok.mask_token
        full_option_lengths = [
            len(_encode_ids(tok, " " + option.replace(mask_token, " "), common, add_special_tokens=False))
            for option in rendered
        ]
        option_lengths = guard_option_tokens(qid, full_option_lengths)
        budget = guard_option_head_budget(qid, option_lengths, HEAD_MAX_LEN)

        ins_text = qi.get("ins")
        if not isinstance(ins_text, str):
            ins_text = str(ins_text)
        head_text = "%s question: %s" % (qi.get("t"), ins_text.replace(mask_token, " "))
        full_head_ids = _encode_ids(tok, head_text, common, add_special_tokens=False)
        guard_instruction_length(qid, len(full_head_ids), budget["effective_opt_budget"])

        seq, markers, stats, state_stats = common.build_sequence(
            tok,
            state,
            qi,
            max_len=MAX_LEN,
            head_max_len=HEAD_MAX_LEN,
            truncate_left=isinstance(state, list),
            state_ids=state_ids,
            return_stats=True,
            return_truncation_stats=True,
        )
        guard_native_sequence(
            qid,
            expected_k,
            seq,
            markers,
            stats,
            state_stats,
            state_ids_len,
            MAX_LEN,
        )
        room = common.state_room(tok, qi, MAX_LEN, HEAD_MAX_LEN)
        item = {
            "ids": list(seq),
            "markers": list(markers),
            "qtype": common.QTYPES[qi["t"]],
        }
        records.append(
            {
                "qid": qid,
                "type": qtype,
                "k": expected_k,
                "keys": spec["keys"],
                "item": item,
                "diag": {
                    "type": qtype,
                    "options": expected_k,
                    "input_tokens": len(item["ids"]),
                    "state_tokens_used": int(state_stats["state_tokens_used"]),
                    "state_tokens_dropped": int(state_stats["state_tokens_dropped"]),
                    "state_room": int(room),
                    "options_distinct": int(stats["options_distinct"]),
                    "tokens_per_option": (
                        None
                        if stats.get("tokens_per_option") is None
                        else int(stats["tokens_per_option"])
                    ),
                },
            }
        )
    return {"state_tokens": state_ids_len, "records": records}


def assemble_response(request: dict, prepared: dict, logits_rows, device: str):
    """Softmax raw logits, format answers, and build (response, raw)."""
    records = prepared["records"]
    if len(logits_rows) != len(records):
        raise RuntimeError(
            f"forward returned {len(logits_rows)} rows for {len(records)} questions"
        )
    answers = {}
    diagnostics = {}
    input_tokens = 0
    for record, row_logits in zip(records, logits_rows):
        if row_logits is None:
            raise RuntimeError(f"{record['qid']}: missing logits")
        values = [float(x) for x in row_logits]
        if len(values) < record["k"]:
            raise RuntimeError(
                f"{record['qid']}: logits width {len(values)} < option count {record['k']}"
            )
        probs = softmax_logits(values[: record["k"]])
        if record["type"] == "choice":
            answer = format_choice_answer(record["keys"], probs)
        elif record["type"] == "noul":
            answer = format_noul_answer(probs)
        else:
            raise RuntimeError(f"{record['qid']}: unexpected type {record['type']!r}")
        answers[record["qid"]] = answer
        diagnostics[record["qid"]] = record["diag"]
        input_tokens += int(record["diag"]["input_tokens"])
    usage = {"input_tokens": input_tokens, "questions": len(records)}
    response = build_response(MODEL_NAME, request["qids"], answers, usage)
    raw = build_raw_diagnostics(prepared["state_tokens"], device, diagnostics)
    try:
        json.dumps(raw, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"raw diagnostics are not JSON-safe: {exc}") from exc
    return response, raw


def _load_laya_parts():
    import laya
    from laya import common as laya_common
    from laya import train as laya_train

    version = getattr(laya, "__version__", None)
    if version is None:
        try:
            version = importlib_metadata.version("laya")
        except Exception:  # noqa: BLE001
            version = None
    if version != PINNED_LAYA_VERSION:
        raise RuntimeError(
            f"laya=={PINNED_LAYA_VERSION} is required, found {version!r}"
        )
    return laya_common, laya_train, version


def _disable_flex_attention(model) -> list[str]:
    touched = []
    for module_obj in model.modules():
        module = sys.modules.get(type(module_obj).__module__)
        if (
            module is not None
            and hasattr(module, "HAS_FLEX_ATTENTION")
            and getattr(module, "HAS_FLEX_ATTENTION", False)
        ):
            setattr(module, "HAS_FLEX_ATTENTION", False)
            name = module.__name__
            if name not in touched:
                touched.append(name)
    return touched


def _resolve_hub_revision(repo_id: str, revision: str) -> str:
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(repo_id, revision=revision)
        resolved = getattr(info, "sha", None)
        if resolved:
            return str(resolved)
    except Exception:  # noqa: BLE001 - snapshot_download is the authoritative check
        pass
    return str(revision)


def _verify_weights(path: Path) -> tuple[int, str]:
    if not path.exists() or not path.is_file():
        raise RuntimeError(f"missing weights file: {path}")
    size = path.stat().st_size
    digest = sha256_file(path)
    if size != WEIGHTS_BYTES:
        raise RuntimeError(
            f"model.safetensors size {size} != pinned {WEIGHTS_BYTES}"
        )
    if digest != WEIGHTS_SHA256:
        raise RuntimeError(
            f"model.safetensors sha256 {digest} != pinned {WEIGHTS_SHA256}"
        )
    return size, digest


def _package_version(name: str):
    try:
        module = sys.modules.get(name)
        if module is not None and getattr(module, "__version__", None) is not None:
            return str(module.__version__)
        return str(importlib_metadata.version(name))
    except Exception:  # noqa: BLE001
        return None


class NextLayaEngine(Engine):
    """Decision Index engine for keinan21/next-laya with strict no-truncation guards."""

    name = MODEL_NAME
    latency = LATENCY_DESCRIPTION

    def __init__(self, **options):
        unknown = sorted(set(options) - ALLOWED_OPTIONS)
        if unknown:
            raise ValueError(
                f"unknown NextLayaEngine option(s): {unknown}; allowed: {sorted(ALLOWED_OPTIONS)}"
            )
        checkpoint = options.get("checkpoint")
        repo_id = options.get("repo_id")
        if checkpoint is not None and repo_id is not None and checkpoint != repo_id:
            raise ValueError("checkpoint and repo_id disagree; pass only one (or the same value)")
        if checkpoint is None:
            checkpoint = repo_id if repo_id is not None else DEFAULT_CHECKPOINT
        if not isinstance(checkpoint, str) or not checkpoint.strip():
            raise ValueError(f"checkpoint must be a non-empty string, got {checkpoint!r}")
        revision = options.get("revision", PINNED_REVISION)
        if not isinstance(revision, str) or not revision.strip():
            raise ValueError(f"revision must be a non-empty string, got {revision!r}")
        device_option = options.get("device", "auto")
        if not _is_allowed_device(device_option):
            raise ValueError(
                f"device must be one of {ALLOWED_DEVICES} or cuda:<index>, got {device_option!r}"
            )
        amp_option = options.get("amp", True)
        if not isinstance(amp_option, bool):
            raise ValueError(f"amp must be a boolean, got {amp_option!r}")
        batch_size = options.get("batch_size", DEFAULT_BATCH_SIZE)
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError(f"batch_size must be an integer >= 1, got {batch_size!r}")

        super().__init__(**options)
        self._model = None
        self._tok = None
        self._torch = None
        self._laya_common = None
        self._laya_train = None
        self._device = None
        self._device_str = None
        self._amp = False
        self._batch_size = batch_size
        self._config = None
        self.provenance = {}
        self._load(checkpoint, revision, device_option, amp_option, batch_size)

    # -- loading ---------------------------------------------------------

    def _load(self, checkpoint, revision, device_option, amp_option, batch_size):
        import torch
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        laya_common, laya_train, laya_version = _load_laya_parts()
        self._laya_common = laya_common
        self._laya_train = laya_train
        self._torch = torch

        local = Path(checkpoint).expanduser()
        if local.exists():
            if not local.is_dir():
                raise RuntimeError(f"checkpoint path is not a directory: {checkpoint}")
            ckpt = local.resolve()
            resolved_revision = revision
        else:
            from huggingface_hub import snapshot_download

            allow_patterns = [
                "rl_agent_config.json",
                "model.safetensors",
                "tokenizer/*",
                "encoder/*",
            ]
            ckpt = Path(
                snapshot_download(
                    checkpoint,
                    revision=revision,
                    allow_patterns=allow_patterns,
                )
            )
            resolved_revision = _resolve_hub_revision(checkpoint, revision)

        weights_size, weights_sha = _verify_weights(ckpt / WEIGHTS_PATH)
        config_path = ckpt / "rl_agent_config.json"
        if not config_path.exists():
            raise RuntimeError(f"missing checkpoint config: {config_path}")
        cfg = json.loads(config_path.read_text(encoding="utf-8-sig"))
        verify_locked_config(cfg)

        tok = AutoTokenizer.from_pretrained(str(ckpt / "tokenizer"), trust_remote_code=True)
        if not _tokenizer_special_tokens_ok(tok):
            raise RuntimeError(
                "tokenizer special tokens must be non-None "
                "(mask_token, mask_token_id, pad_token_id, sep_token_id, cls_token_id)"
            )

        encoder_config = AutoConfig.from_pretrained(
            str(ckpt / "encoder"), trust_remote_code=True
        )
        encoder = AutoModel.from_config(
            encoder_config,
            trust_remote_code=True,
            attn_implementation="eager",
        )
        _disable_flex_attention(encoder)
        model = laya_common.DecisionModel(encoder, head_layers=int(cfg["head_layers"])).float()
        state_dict = load_file(str(ckpt / WEIGHTS_PATH))
        model.load_state_dict(state_dict, strict=True)
        model.eval()

        if device_option == "auto":
            requested_device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            requested_device = device_option
        if requested_device.startswith("cuda"):
            if not torch.cuda.is_available():
                raise RuntimeError(
                    f"device {device_option!r} requires CUDA, but torch.cuda.is_available() is False"
                )
            device = torch.device(requested_device)
            if device.index is None:
                device = torch.device("cuda", torch.cuda.current_device())
        else:
            device = torch.device("cpu")
        model.to(device)

        self._model = model
        self._tok = tok
        self._device = device
        self._device_str = str(device)
        self._amp = bool(amp_option) and device.type == "cuda"
        self._batch_size = int(batch_size)
        self._config = cfg
        self._checkpoint = str(ckpt)
        self._resolved_revision = str(resolved_revision)
        self._weights_bytes = int(weights_size)
        self._weights_sha256 = str(weights_sha)
        self.provenance = build_provenance(
            resolved_revision,
            weights_sha,
            weights_size,
            laya_version,
        )

    def _require_loaded(self):
        if (
            self._model is None
            or self._tok is None
            or self._laya_common is None
            or self._laya_train is None
            or self._torch is None
            or self._device is None
        ):
            raise RuntimeError("NextLayaEngine is not loaded (closed or initialization failed)")

    # -- engine API ------------------------------------------------------

    def __call__(self, state, questions):
        self._require_loaded()
        request = validate_request(state, questions)
        prepared = prepare_native_records(
            request["state"],
            request,
            self._tok,
            self._laya_common,
            self._laya_train,
        )
        logits_rows = self._forward_records(prepared["records"])
        return assemble_response(request, prepared, logits_rows, self._device_str)

    def _forward_records(self, records):
        """Run the raw model forward with batch chunking and CUDA OOM splitting."""
        if not records:
            raise RuntimeError("no questions to forward")
        torch = self._torch
        model = self._model
        common = self._laya_common
        tok = self._tok
        device = self._device
        amp_enabled = bool(self._amp) and device.type == "cuda"
        results = [None] * len(records)

        def run_chunk(indices):
            try:
                items = [records[i]["item"] for i in indices]
                batch = common.collate_items([items], tok.pad_token_id)
                if batch is None:
                    raise RuntimeError("collate_items returned None")
                marker_mask_cpu = batch["marker_mask"].detach().cpu()
                inputs = {}
                for key in ("input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype"):
                    value = batch[key]
                    if hasattr(value, "to"):
                        inputs[key] = value.to(device, non_blocking=True)
                    else:
                        inputs[key] = torch.as_tensor(value, device=device)
                autocast = (
                    torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True)
                    if amp_enabled
                    else contextlib.nullcontext()
                )
                with torch.inference_mode():
                    with autocast:
                        out = model(
                            inputs["input_ids"],
                            inputs["attention_mask"],
                            inputs["marker_pos"],
                            inputs["marker_mask"],
                            inputs["qtype"],
                        )
                if not isinstance(out, (tuple, list)) or len(out) < 1:
                    raise RuntimeError("DecisionModel.forward did not return (logits, act_logits)")
                logits = out[0]
                logits = logits.float().detach().cpu()
                if int(logits.shape[0]) != len(indices):
                    raise RuntimeError(
                        f"forward batch rows {int(logits.shape[0])} != {len(indices)}"
                    )
                marker_lists = marker_mask_cpu.tolist()
                produced = []
                for pos, idx in enumerate(indices):
                    record = records[idx]
                    k = int(record["k"])
                    row = logits[pos]
                    if int(row.dim()) != 1:
                        raise RuntimeError(f"{record['qid']}: logits row is not 1-D")
                    width = int(row.shape[0])
                    if width < k:
                        raise RuntimeError(
                            f"{record['qid']}: logits width {width} < option count {k}"
                        )
                    mask_row = [bool(x) for x in marker_lists[pos]]
                    if sum(mask_row) != k or not all(mask_row[:k]):
                        raise RuntimeError(
                            f"{record['qid']}: marker mask does not match option count {k}"
                        )
                    vals = [float(x) for x in row[:k].tolist()]
                    produced.append((idx, vals))
                return produced
            except torch.cuda.OutOfMemoryError:
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                if len(indices) == 1:
                    raise
                mid = len(indices) // 2
                return run_chunk(indices[:mid]) + run_chunk(indices[mid:])

        for start in range(0, len(records), self._batch_size):
            indices = list(range(start, min(len(records), start + self._batch_size)))
            for idx, vals in run_chunk(indices):
                results[idx] = vals
        if any(row is None for row in results):
            raise RuntimeError("forward did not produce logits for every question")
        return results

    def warmup(self):
        self._require_loaded()
        self(
            "The color is red.",
            {
                "warmup": {
                    "type": "choice",
                    "instructions": "Which color is named?",
                    "criteria": {"red": "red", "blue": "blue"},
                }
            },
        )

    def synchronize(self):
        if (
            self._torch is not None
            and self._device is not None
            and self._device.type == "cuda"
            and self._torch.cuda.is_available()
        ):
            self._torch.cuda.synchronize(self._device)

    def runtime(self):
        torch = self._torch
        if torch is None:
            try:
                import torch as torch_module

                torch = torch_module
            except Exception:  # noqa: BLE001
                torch = None
        device_type = self._device.type if self._device is not None else None
        device_name = None
        cuda_version = None
        cuda_available = None
        if torch is not None:
            cuda_available = bool(torch.cuda.is_available())
            cuda_version = getattr(getattr(torch, "version", None), "cuda", None)
            if device_type == "cuda" and cuda_available:
                try:
                    device_name = str(torch.cuda.get_device_name(self._device))
                except Exception:  # noqa: BLE001
                    device_name = None
            elif device_type == "cpu":
                device_name = "cpu"
        info = {
            "python": platform.python_version(),
            "laya": _package_version("laya"),
            "torch": (
                str(torch.__version__)
                if torch is not None and getattr(torch, "__version__", None) is not None
                else _package_version("torch")
            ),
            "transformers": _package_version("transformers"),
            "safetensors": _package_version("safetensors"),
            "huggingface_hub": _package_version("huggingface_hub"),
            "numpy": _package_version("numpy"),
            "cuda_version": None if cuda_version is None else str(cuda_version),
            "cuda_available": cuda_available,
            "device": self._device_str,
            "device_type": device_type,
            "device_name": device_name,
            "amp": bool(self._amp),
            "batch_size": int(self._batch_size),
        }
        return info

    def close(self):
        torch = getattr(self, "_torch", None)
        device = getattr(self, "_device", None)
        self._model = None
        self._tok = None
        self._laya_common = None
        self._laya_train = None
        self._config = None
        if torch is not None and device is not None and getattr(device, "type", None) == "cuda":
            cuda = getattr(torch, "cuda", None)
            initialized = getattr(cuda, "is_initialized", None)
            try:
                is_init = bool(initialized()) if callable(initialized) else bool(
                    cuda is not None and cuda.is_available()
                )
            except Exception:  # noqa: BLE001
                is_init = False
            if is_init:
                try:
                    cuda.empty_cache()
                except Exception:  # noqa: BLE001
                    pass
        self._torch = None
        self._device = None


__all__ = [
    "NextLayaEngine",
    "prepare_native_records",
    "assemble_response",
    "canonical_choice_labels",
    "laya_instruction_text",
    "validate_instructions",
    "normalize_noul_criteria",
    "choice_spec",
    "noul_spec",
    "validate_request",
    "guard_option_tokens",
    "guard_option_head_budget",
    "guard_instruction_length",
    "guard_native_sequence",
    "softmax_logits",
    "format_choice_answer",
    "format_noul_answer",
    "build_response",
    "build_raw_diagnostics",
    "verify_locked_config",
    "build_provenance",
    "sha256_file",
]
