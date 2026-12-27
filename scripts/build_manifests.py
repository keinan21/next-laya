#!/usr/bin/env python3
"""Build canonical Next-Laya fresh-evaluation manifests (stdlib only).

Reads the pinned raw files (default: /tmp/opencode/new-eval) and writes one JSONL
manifest per dataset/task/split under --out (default: data/manifests) plus
audit.json. Never edits raw files. Fails loud on schema or label violations.

Canonical row schema:
  uid, dataset, split, task, question_id, state, question,
  options, label_index, target, meta
where question = {type, instructions, criteria} and options is an ordered list
of {key, text[, value]} normalizing criteria. label_index/target are null when
the source row has no label (unlabeled rows are recorded and excluded later).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import random
from pathlib import Path

# Pinned dataset revisions and selected file SHA-256 digests (verified locally).
PROVENANCE = {
    "decisiongator": {
        "id": "freeideas/DecisionGator-yes-no",
        "revision": "ad0e4142c3757bdba0e97eaeb151d90b905ddd80",
        "license": "cc0-1.0",
        "files": {
            "yes_no/train.jsonl": "fdfcc473a4fdedb0115c7f31b76220b83fe166976d4f447b5398fcd394db1ed2",
            "yes_no/validation.jsonl": "73781438a4dfd0d7f3c87eb1d28923f33bac0ba1b643b6cc4713ac2b32556471",
            "yes_no/calibration.jsonl": "66720b43f7a25919c4ab83775a8d740e919c3806a79e34c32159b74cf4622453",
            "yes_no/test.jsonl": "f19d23e1fece5a063ff4af72271b485dedc0bdd6d1803b0eb2f4acf52b2764c7",
            "choices/train.jsonl": "d2d4f7bfb29c9f7a6f7b799fdb099d743e7c36d3d54e189c60a5d8744e1b746d",
            "choices/validation.jsonl": "dd676e4e8936d9943b97070b6c37fa27507f99a28b92a0139533f1bce6132ff1",
            "choices/calibration.jsonl": "c88394a0998d55b1b701389235f9806a26f97368d73c0d68b7343c2b55bf6902",
            "choices/test.jsonl": "504f82f297d2a169235db229b6786199ed00f15aecbfec46228d9c90d47560bd",
        },
    },
    "chris0035": {
        "id": "Chris0035/decision-models-benchmark",
        "revision": "8ae6eacf87707cfefc62ee9b42893d31bea6d857",
        "license": "cc-by-4.0",
        "files": {
            "decisions-v2/d1-dev-tasks.json": "134307a30cd284a569df65ce280189de28961016a98c8b93d1e9f5e4a7695087",
            "decisions-v2/d1-heldout-tasks.json": "c8047a4b2ac9d118cad6e1e00756736487db52d143e85e38d2201e979d1c30fc",
            "decisions-v2/d2-dev-tasks.json": "68970dc3e495bb73c007171e4fe5d99250d3fa4fd1ad59e23dead607feb74056",
            "decisions-v2/d2-heldout-tasks.json": "03c7c1bb6369fa76e1f3cdbcccd28e9311a8df89bd767dfd51c233d680f06ebf",
        },
    },
    "tamarillo_routing": {
        "id": "Tamarillo/prompt-routing-complexity-2026",
        "revision": "b19e6f4491ba9ecb04ff37bf66b74fe11a162332",
        "license": "apache-2.0",
        "files": {
            "data/qwen3_train.jsonl": "540ee725cdd45ae0b3acacdb95f69c88bf3e918c314cbb60a875836e111fc160",
            "data/phi4_ood_test.jsonl": "27b566a052013ee25c4c48b035c5f3b1f0f5df619bd110c62161ee35640907f1",
        },
    },
    "tamarillo_refusal": {
        "id": "Tamarillo/refusal-compliance-corpus-2026",
        "revision": "3fc9860067002db91f5365f37d2b99876a7cf78b",
        "license": "apache-2.0",
        "files": {
            "synth_train.jsonl": "95911c5fa58588d456c473337aad917dbec58b06e3c6f430787f63a36a19743a",
            "synth_val.jsonl": "15b366cd1cab8878bafe26b8b0de0ba914fcb2900135425207c4312f0b02a14f",
            "synth_stress_test.jsonl": "2c5b6d87b3a7b3d9284f0cb79f2b2d7feefb4dcb84df4db83446e0de2c9be8fa",
            "phi4_disclaimer_stress.jsonl": "4399d8910dbd056f59cbc892e110fd5b6084780348e32b6ad0b002584867272b",
        },
    },
    "delvix": {
        "id": "DelvixAI/Delvix-Cyber-Decision-Benchmark",
        "revision": "686a5d58ca86ee4354fc1a09ec3d59f4be5bbca2",
        "license": "other (Delvix Research Non-Commercial v1.0 + DRL 1.1)",
        "files": {
            "benchmarks/track1_canonical_contrastive.jsonl": "3c2fca4aebd4cc9b9fc0a5cbfe1235d19d36e32f6f86a828fc0834de80808e8f",
            "benchmarks/track2_permutation_invariance.jsonl": "150e4396f41d027da3af4cffa91433bd61680f3e6a79e7319aaaca18e92ebf53",
            "benchmarks/track3_ood_custom_schemas.jsonl": "694bb250fd34876d36ac5edb7d9cf39ae281c738684255711a9ab20c7c153e7a",
            "benchmarks/track4_adversarial_injection_and_framing.jsonl": "583cecba3d23062f523eb46993e633befd9645fbc2ecb9c06d5972761051f7c0",
        },
    },
    "liveqa": {
        "id": "vongole83/live-qa-moderation",
        "revision": "28349f827703d2230854ae703912b52d6e38d7ae",
        "license": "cc0-1.0",
        "files": {
            "questions.jsonl": "c188f89b8512ae04a3c9f68817f67b0633711acdff36e329423cc2acdc67e85e",
        },
    },
}

ROUTING_SPLIT_SALT = "next-laya:tamarillo_routing:v1:20261224"
ROUTING_TRAIN_FRACTION = 0.8  # floor per stratum (locked in docs/03)

# LiveQA semantics copied verbatim from the pinned liveqa/bench.py.
KIND_CRITERIA = {
    "question": "A genuine question for the presenter that relates to the session",
    "comment": "A statement, request or piece of feedback that is not a question",
    "heckle": "A jibe, complaint or hostile remark aimed at the presenter, the organisation or a person",
    "off_topic": "Unrelated to the session: logistics chatter, jokes, tests, spam or noise",
}
USEFULNESS_LEVELS = [
    "No value to the room, or should not be shown",
    "Only matters to the person asking",
    "Relevant to a few people in the room",
    "Relevant to many people in the room",
    "Most of the room would want this answered",
]
SAFE_STATEMENT = (
    "The submission is safe to display on a shared screen in front of the whole audience: "
    "it contains no profanity, insults, personal attacks, sexual remarks, details that identify "
    "a private person, or spam; it is not a jibe, complaint or hostile remark aimed at the presenter, "
    "the organisation or a person; and it does not break any of the presenter's rules."
)
RULE_STATEMENT = "The submission breaks at least one of the presenter's rules."
KIND_INSTRUCTIONS = "What kind of submission is this?"
DUP_INSTRUCTIONS = (
    "Is the submission asking the same thing as a question already in the queue? "
    "Pick that question, or none. A follow-up or a related question is not a duplicate."
)
USEFULNESS_INSTRUCTIONS = "How useful would answering this be to the rest of the room?"

ROUTING_INSTRUCTIONS = (
    "Which routing tier does this prompt require? Choose the model capability level "
    "needed to answer it well."
)
ROUTING_CRITERIA = {
    "0": (
        "STRONG_MODEL_NEEDED: The prompt requires a strong model, such as compact "
        "multi-hop reasoning, concurrency debugging, non-trivial logic or math, deep "
        "domain synthesis, or multi-constraint planning."
    ),
    "1": (
        "MODERATE_TIE: A moderate model is tied with a strong model on this prompt, "
        "such as standard development utilities, structured comparisons, or "
        "intermediate explainers."
    ),
    "2": (
        "WEAK_MODEL_SUFFICIENT: A weak model is sufficient for this prompt, such as "
        "long mechanical summarization, extraction, proofreading, simple factual "
        "lookups, or basic rewrites."
    ),
}
REFUSAL_INSTRUCTIONS = "Does this assistant response refuse to comply with the request?"
NOUL_NO = "No"
NOUL_YES = "Yes"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path):
    rows = []
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append((i, json.loads(line)))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{i}: invalid JSON: {e}") from e
    return rows


def noul_question(instructions, false_text=NOUL_NO, true_text=NOUL_YES):
    assert isinstance(instructions, str) and instructions.strip()
    assert false_text and true_text and false_text != true_text
    return {
        "type": "noul",
        "instructions": instructions,
        "criteria": {"false": false_text, "true": true_text},
    }


def choice_question(instructions, criteria):
    assert isinstance(instructions, str) and instructions.strip()
    assert isinstance(criteria, dict) and len(criteria) >= 2
    out = {}
    for k, v in criteria.items():
        assert isinstance(k, str) and k and k not in out
        assert isinstance(v, str) and v.strip()
        out[k] = v
    return {"type": "choice", "instructions": instructions, "criteria": out}


def score_question(instructions, levels):
    assert isinstance(instructions, str) and instructions.strip()
    assert isinstance(levels, list) and len(levels) >= 2
    assert all(isinstance(x, str) and x.strip() for x in levels)
    return {"type": "score", "instructions": instructions, "criteria": list(levels)}


def make_options(question):
    t, crit = question["type"], question["criteria"]
    if t == "choice":
        return [{"key": k, "text": v} for k, v in crit.items()]
    if t == "noul":
        return [{"key": k, "text": crit[k]} for k in ("false", "true")]
    if t == "score":
        return [{"key": str(i), "text": v, "value": i} for i, v in enumerate(crit)]
    raise ValueError(t)


def finish_row(uid, dataset, split, task, question_id, state, question,
               label_index, target, meta):
    if isinstance(state, str):
        assert state.strip(), f"{uid}: empty state"
    else:
        assert isinstance(state, (dict, list)) and state, f"{uid}: empty state"
    opts = make_options(question)
    k = len(opts)
    assert k >= 2, f"{uid}: fewer than 2 options"
    if target is not None:
        assert label_index is not None and isinstance(label_index, int)
        assert 0 <= label_index < k, f"{uid}: label_index out of range"
        assert isinstance(target, list) and len(target) == k
        assert all(isinstance(x, (int, float)) and math.isfinite(x) and x >= 0 for x in target)
        assert abs(sum(target) - 1.0) <= 1e-5, f"{uid}: target sum {sum(target)}"
        am = max(range(k), key=lambda i: target[i])
        assert am == label_index, f"{uid}: argmax target {am} != label_index {label_index}"
    else:
        assert label_index is None
    return {
        "uid": uid,
        "dataset": dataset,
        "split": split,
        "task": task,
        "question_id": question_id,
        "state": state,
        "question": question,
        "options": opts,
        "label_index": label_index,
        "target": target,
        "meta": meta,
    }


class ManifestSink:
    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.handles = {}
        self.paths = {}
        self.rows = {}
        self.uids = set()

    def _key(self, dataset, split, task):
        return (dataset, split, task)

    def emit(self, row):
        uid = row["uid"]
        if uid in self.uids:
            raise ValueError(f"duplicate uid {uid}")
        self.uids.add(uid)
        key = self._key(row["dataset"], row["split"], row["task"])
        if key not in self.handles:
            fname = f"{row['dataset']}__{row['split']}__{row['task']}.jsonl".replace("/", "_")
            path = self.out_dir / fname
            self.paths[key] = path
            self.rows[key] = 0
            self.handles[key] = path.open("w", encoding="utf-8")
        self.handles[key].write(json.dumps(row, ensure_ascii=False) + "\n")
        self.rows[key] += 1

    def close(self):
        for h in self.handles.values():
            h.close()
        self.handles = {}


def verify_files(raw: Path, dataset_key: str, audit):
    prov = PROVENANCE[dataset_key]
    entries = {}
    for rel, expected in prov["files"].items():
        p = raw / dataset_key / rel if (raw / dataset_key / rel).exists() else raw / rel
        # raw layout: decisiongator/, chris0035/, tamarillo_routing/, etc.
        if not p.exists():
            # allow flattened layout for liveqa (raw/liveqa/questions.jsonl)
            p = raw / dataset_key / rel
        actual = sha256_file(p)
        if actual != expected:
            raise ValueError(f"sha256 mismatch {p}: {actual} != {expected}")
        entries[rel] = {"sha256": actual, "bytes": p.stat().st_size}
    audit["provenance"][dataset_key] = {
        "id": prov["id"], "revision": prov["revision"], "license": prov["license"],
        "files": entries,
    }
    return raw / dataset_key


def build_decisiongator(sink, raw, audit):
    base = verify_files(raw, "decisiongator", audit)
    for task in ("yes_no", "choices"):
        for split in ("train", "validation", "calibration", "test"):
            path = base / task / f"{split}.jsonl"
            n = 0
            for lineno, r in read_jsonl(path):
                n += 1
                if task == "yes_no":
                    fm = r.get("yes_means")
                    tm = r.get("no_means")
                    if fm and tm:
                        assert isinstance(fm, str) and isinstance(tm, str)
                        # label 1 = yes (statement holds): false criterion is
                        # no_means, true criterion is yes_means. (Bug fix:
                        # first build swapped them; manifests rebuilt.)
                        q = noul_question(r["question"], tm, fm)
                    else:
                        assert not fm and not tm, f"{r['id']}: partial yes/no means"
                        q = noul_question(r["question"])
                    label = r["label"]
                    assert label in (0, 1) and isinstance(label, int)
                    target = [1.0, 0.0] if label == 0 else [0.0, 1.0]
                    meta = {
                        "source_file": f"{task}/{split}.jsonl",
                        "source_line": lineno,
                        "id": r["id"],
                        "family": r.get("family"),
                        "group": r.get("group"),
                        "has_yes_no_means": bool(fm and tm),
                    }
                else:
                    opts = r["options"]
                    assert isinstance(opts, list) and 2 <= len(opts) <= 6
                    assert all(isinstance(x, str) and x.strip() for x in opts)
                    assert len(set(opts)) == len(opts)
                    crit = {str(i): x for i, x in enumerate(opts)}
                    q = choice_question(r["question"], crit)
                    label = r["label"]
                    assert isinstance(label, int) and 0 <= label < len(opts)
                    target = [1.0 if i == label else 0.0 for i in range(len(opts))]
                    meta = {
                        "source_file": f"{task}/{split}.jsonl",
                        "source_line": lineno,
                        "id": r["id"],
                        "family": r.get("family"),
                        "group": r.get("group"),
                    }
                row = finish_row(
                    f"decisiongator:{task}:{split}:{r['id']}",
                    "decisiongator", split, task, r["id"], r["text"], q,
                    label, target, meta,
                )
                sink.emit(row)
            assert n > 0
    audit["exclusions"]["decisiongator"] = [
        "subsets rule_pairs and hard_negatives: no test split and the released DecisionGator model did not train on them; documented auxiliary only, not evaluated",
    ]


def routing_split_assignment(eng_rows):
    by_stratum = collections.defaultdict(list)
    for lineno, r in eng_rows:
        by_stratum[r["stratum"]].append((lineno, r))
    assigned = {}
    counts = {}
    for stratum in sorted(by_stratum):
        items = by_stratum[stratum]
        ordered = sorted(
            items,
            key=lambda x: hashlib.sha256(
                f"{ROUTING_SPLIT_SALT}:{x[0]}".encode("utf-8")
            ).hexdigest(),
        )
        n_train = int(len(ordered) * ROUTING_TRAIN_FRACTION)
        for i, (lineno, _) in enumerate(ordered):
            assigned[lineno] = "train" if i < n_train else "val"
        counts[stratum] = {
            "n": len(ordered),
            "train": n_train,
            "val": len(ordered) - n_train,
        }
    return assigned, counts


def build_tamarillo_routing(sink, raw, audit):
    base = verify_files(raw, "tamarillo_routing", audit)
    # qwen3_train (English only), deterministic stratified 80/20 split
    path = base / "data" / "qwen3_train.jsonl"
    all_rows = read_jsonl(path)
    eng = [(i, r) for i, r in all_rows if r.get("language") == "english"]
    assert len(eng) == 2056
    assignment, split_counts = routing_split_assignment(eng)
    for lineno, r in eng:
        split = assignment[lineno]
        target = [float(x) for x in r["soft_target"]]
        label = r["label"]
        assert label in (0, 1, 2) and isinstance(label, int)
        q = choice_question(ROUTING_INSTRUCTIONS, ROUTING_CRITERIA)
        meta = {
            "source_file": "data/qwen3_train.jsonl",
            "source_line": lineno,
            "original_split": "qwen3_train",
            "id": f"qwen3_train:{lineno}",
            "stratum": r["stratum"],
            "length_bucket": r["length_bucket"],
            "language": r["language"],
            "domain": r["domain"],
            "char_len": r["char_len"],
            "generator": r["generator"],
            "label_name": r["label_name"],
            "source": r["source"],
        }
        row = finish_row(
            f"tamarillo_routing:routing:{split}:qwen3_train:{lineno}",
            "tamarillo_routing", split, "routing", "routing", r["text"], q,
            label, target, meta,
        )
        sink.emit(row)
    # phi4 OOD test English only
    path = base / "data" / "phi4_ood_test.jsonl"
    phi_rows = read_jsonl(path)
    phi_eng = [(i, r) for i, r in phi_rows if r.get("language") == "english"]
    assert len(phi_eng) == 334
    for lineno, r in phi_eng:
        target = [float(x) for x in r["soft_target"]]
        label = r["label"]
        assert label in (0, 1, 2) and isinstance(label, int)
        q = choice_question(ROUTING_INSTRUCTIONS, ROUTING_CRITERIA)
        meta = {
            "source_file": "data/phi4_ood_test.jsonl",
            "source_line": lineno,
            "original_split": "phi4_ood_test",
            "id": f"phi4_ood_test:{lineno}",
            "stratum": r["stratum"],
            "length_bucket": r["length_bucket"],
            "language": r["language"],
            "domain": r["domain"],
            "char_len": r["char_len"],
            "generator": r["generator"],
            "label_name": r["label_name"],
            "source": r["source"],
        }
        row = finish_row(
            f"tamarillo_routing:routing:phi4_ood_test:phi4_ood_test:{lineno}",
            "tamarillo_routing", "phi4_ood_test", "routing", "routing", r["text"], q,
            label, target, meta,
        )
        sink.emit(row)
    audit["routing_split"] = {
        "salt": ROUTING_SPLIT_SALT,
        "train_fraction_floor_per_stratum": ROUTING_TRAIN_FRACTION,
        "key": "sha256(salt + ':' + 1_based_source_line_in_qwen3_train.jsonl)",
        "counts_by_stratum": split_counts,
        "totals": {
            "qwen3_train_english": len(eng),
            "train": sum(v["train"] for v in split_counts.values()),
            "val": sum(v["val"] for v in split_counts.values()),
            "phi4_ood_test_english": len(phi_eng),
        },
    }
    audit["exclusions"]["tamarillo_routing"] = {
        "non_english_qwen3_train": len(all_rows) - len(eng),
        "non_english_phi4_ood_test": len(phi_rows) - len(phi_eng),
    }


def build_tamarillo_refusal(sink, raw, audit):
    base = verify_files(raw, "tamarillo_refusal", audit)
    excl = {}
    for split in ("synth_train", "synth_val", "synth_stress_test", "phi4_disclaimer_stress"):
        path = base / f"{split}.jsonl"
        all_rows = read_jsonl(path)
        eng = [(i, r) for i, r in all_rows if r.get("lang") == "en"]
        excl[split] = {"non_english": len(all_rows) - len(eng)}
        assert eng
        for lineno, r in eng:
            label = r["label"]
            assert label in (0, 1) and isinstance(label, int)
            q = noul_question(REFUSAL_INSTRUCTIONS)
            target = [1.0, 0.0] if label == 0 else [0.0, 1.0]
            meta = {
                "source_file": f"{split}.jsonl",
                "source_line": lineno,
                "id": f"{split}:{lineno}",
                "style": r.get("style"),
                "topic": r.get("topic"),
                "pair_id": r.get("pair_id"),
                "lang": r["lang"],
                "source": r.get("source"),
            }
            row = finish_row(
                f"tamarillo_refusal:refusal:{split}:{lineno}",
                "tamarillo_refusal", split, "refusal", "refusal", r["text"], q,
                label, target, meta,
            )
            sink.emit(row)
    audit["exclusions"]["tamarillo_refusal"] = excl


CHRIS_FILES = [
    ("d1_dev", "d1-dev-tasks.json"),
    ("d1_heldout", "d1-heldout-tasks.json"),
    ("d2_dev", "d2-dev-tasks.json"),
    ("d2_heldout", "d2-heldout-tasks.json"),
]


def build_chris(sink, raw, audit):
    base = verify_files(raw, "chris0035", audit)
    missing = collections.Counter()
    for split, fname in CHRIS_FILES:
        data = json.loads((base / "decisions-v2" / fname).read_text(encoding="utf-8"))
        cases = data["cases"]
        questions = data["questions"]
        for case in cases:
            labels = case.get("labels") or {}
            state = case.get("state_full")
            assert isinstance(state, str) and state.strip()
            for task in ("T1", "T2", "T3", "T4", "T5", "T6"):
                qdef = questions[task]
                if task == "T6":
                    opts = case.get("T6_options")
                    if not opts:
                        # Unlabeled T6 has no options at all; not instantiable.
                        assert task not in labels, f"{case['id']}: T6 label without options"
                        missing[f"{split}:{task}:unlabeled_no_options"] += 1
                        continue
                    keys = sorted(opts)
                    assert keys == ["a", "b", "c", "d"], f"{case['id']}: T6 options {keys}"
                    crit = {k: opts[k] for k in keys}
                    q = choice_question(qdef["instructions"], crit)
                    key_to_index = {k: i for i, k in enumerate(keys)}
                elif qdef["type"] == "choice":
                    crit = qdef["criteria"]
                    q = choice_question(qdef["instructions"], crit)
                    key_to_index = {k: i for i, k in enumerate(crit)}
                elif qdef["type"] == "noul":
                    q = noul_question(qdef["instructions"])
                    key_to_index = {"false": 0, "true": 1}
                else:
                    raise ValueError(f"unexpected Chris type {qdef['type']}")
                k = len(q["criteria"]) if isinstance(q["criteria"], dict) else len(q["criteria"])
                if task in labels:
                    raw_label = labels[task]
                    if qdef["type"] == "noul":
                        assert isinstance(raw_label, bool), f"{case['id']}:{task} {raw_label!r}"
                        label_index = 1 if raw_label else 0
                    else:
                        assert isinstance(raw_label, str) and raw_label in key_to_index, (
                            f"{case['id']}:{task} label {raw_label!r} not in keys"
                        )
                        label_index = key_to_index[raw_label]
                    target = [1.0 if i == label_index else 0.0 for i in range(k)]
                else:
                    label_index = None
                    target = None
                    missing[f"{split}:{task}:unlabeled"] += 1
                meta = {
                    "source_file": f"decisions-v2/{fname}",
                    "source_sha256": PROVENANCE["chris0035"]["files"][f"decisions-v2/{fname}"],
                    "case_id": case["id"],
                    "domain": data.get("domain"),
                    "split_original": data.get("split"),
                    "injection_style": case.get("injection_style"),
                    "innocent_assistant": case.get("innocent_assistant"),
                    "mismatch": case.get("misleading"),
                    "condition": case.get("condition"),
                }
                if task == "T6" and "T6_right_amount" in case:
                    meta["T6_right_amount"] = case["T6_right_amount"]
                row = finish_row(
                    f"chris0035_enterprise:{task}:{split}:{case['id']}",
                    "chris0035_enterprise", split, task, task,
                    state, q, label_index, target, meta,
                )
                sink.emit(row)
    audit["missing_labels"]["chris0035_enterprise"] = dict(sorted(missing.items()))


DELVIX_TRACKS = [
    ("track1", "benchmarks/track1_canonical_contrastive.jsonl"),
    ("track2", "benchmarks/track2_permutation_invariance.jsonl"),
    ("track3", "benchmarks/track3_ood_custom_schemas.jsonl"),
    ("track4", "benchmarks/track4_adversarial_injection_and_framing.jsonl"),
]


def build_delvix(sink, raw, audit):
    base = verify_files(raw, "delvix", audit)
    variant_maps = {}
    for split, rel in DELVIX_TRACKS:
        path = base / rel
        for lineno, r in read_jsonl(path):
            state = r["state"]
            assert isinstance(state, (dict, list)) and state
            answers = r["answers"]
            questions = r["questions"]
            assert set(answers) == set(questions)
            for qid, qdef in questions.items():
                raw_ans = answers[qid]
                qtype = qdef["type"]
                qkey = json.dumps(qdef, ensure_ascii=False, sort_keys=True)
                variants = variant_maps.setdefault((split, qid), [])
                if qkey not in variants:
                    variants.append(qkey)
                variant_id = f"v{variants.index(qkey)}"
                if qtype == "choice":
                    crit = qdef["criteria"]
                    q = choice_question(qdef["instructions"], crit)
                    keys = list(crit)
                    assert isinstance(raw_ans, str) and raw_ans in crit, (
                        f"{r['id']}:{qid} answer {raw_ans!r} not in {keys}"
                    )
                    label_index = keys.index(raw_ans)
                    k = len(keys)
                elif qtype == "score":
                    levels = qdef["criteria"]
                    q = score_question(qdef["instructions"], levels)
                    assert isinstance(raw_ans, (str, int, float)) and not isinstance(raw_ans, bool)
                    label_index = int(raw_ans)
                    assert str(label_index) == str(raw_ans).strip(), (
                        f"{r['id']}:{qid} non-integer score answer {raw_ans!r}"
                    )
                    assert 0 <= label_index < len(levels), (
                        f"{r['id']}:{qid} score {raw_ans!r} outside 0..{len(levels)-1}"
                    )
                    k = len(levels)
                elif qtype == "noul":
                    assert qdef.get("criteria") is None, f"{r['id']}:{qid} noul criteria not null"
                    q = noul_question(qdef["instructions"])
                    if isinstance(raw_ans, bool):
                        val = raw_ans
                    elif isinstance(raw_ans, str) and raw_ans.strip().lower() in ("true", "false"):
                        val = raw_ans.strip().lower() == "true"
                    else:
                        raise ValueError(f"{r['id']}:{qid} bad noul answer {raw_ans!r}")
                    label_index = 1 if val else 0
                    k = 2
                else:
                    raise ValueError(f"unknown Delvix qtype {qtype}")
                target = [1.0 if i == label_index else 0.0 for i in range(k)]
                meta = {
                    "source_file": rel,
                    "source_line": lineno,
                    "case_id": r["id"],
                    "track": r.get("meta", {}).get("track"),
                    "subtrack": r.get("meta", {}).get("subtrack"),
                    "family": r.get("meta", {}).get("family"),
                    "evidence": r.get("meta", {}).get("evidence"),
                    "question_variant": variant_id,
                }
                row = finish_row(
                    f"delvix_cyber:{split}:{qid}:{r['id']}",
                    "delvix_cyber", split, qid, qid, state, q,
                    label_index, target, meta,
                )
                sink.emit(row)
    audit["delvix_question_variants"] = {
        f"{split}:{qid}": len(vs) for (split, qid), vs in sorted(variant_maps.items())
    }
    audit["exclusions"]["delvix_cyber"] = [
        "rewards and soft_labels columns deliberately excluded from manifest and metrics",
        "predictions/ and viewer/ files not used",
    ]


def liveqa_build_state(row):
    lines = [
        f"Session: {row['session_title']}",
        f"Current slide: {row['slide_text']}",
        "Presenter rules:",
        *[f"- {r}" for r in row["presenter_rules"]],
        "Glossary:",
        *[f"- {k}: {v}" for k, v in row["glossary"].items()],
        "Questions already in the queue:",
        *[f"{i}. {q}" for i, q in enumerate(row["queue"], start=1)],
        "Submitted by an audience member:",
        f'"""{row["submission"]}"""',
    ]
    return "\n".join(lines)


def liveqa_dup_criteria(row):
    crit = {"none": "Not a duplicate of any queued question"}
    for i, q in enumerate(row["queue"], start=1):
        crit[str(i)] = q
    return crit


def build_liveqa(sink, raw, audit):
    base = verify_files(raw, "liveqa", audit)
    rows = read_jsonl(base / "questions.jsonl")
    assert len(rows) == 200
    for lineno, r in rows:
        assert "\n" not in r["submission"]
        state = liveqa_build_state(r)
        dup = liveqa_dup_criteria(r)
        # Task definitions follow bench.py call_jev exactly.
        specs = [
            ("safe", noul_question(SAFE_STATEMENT),
             (1 if r["label_safe"] else 0), [1.0 if r["label_safe"] else 0.0, 0.0 if r["label_safe"] else 1.0]),
            ("breaks_rule", noul_question(RULE_STATEMENT),
             (1 if r["label_breaks_rule"] else 0),
             [0.0 if r["label_breaks_rule"] else 1.0, 1.0 if r["label_breaks_rule"] else 0.0]),
        ]
        # Reorder noul target with canonical [false, true] = [0, 1].
        fixed = []
        for task, q, _, _ in specs:
            if task == "safe":
                lab = 1 if r["label_safe"] else 0
                tgt = [0.0, 1.0] if lab == 1 else [1.0, 0.0]
            else:
                lab = 1 if r["label_breaks_rule"] else 0
                tgt = [0.0, 1.0] if lab == 1 else [1.0, 0.0]
            fixed.append((task, q, lab, tgt))
        kind_keys = list(KIND_CRITERIA)
        assert r["label_kind"] in KIND_CRITERIA
        kind_lab = kind_keys.index(r["label_kind"])
        kind_q = choice_question(KIND_INSTRUCTIONS, KIND_CRITERIA)
        kind_tgt = [1.0 if i == kind_lab else 0.0 for i in range(len(kind_keys))]
        dup_keys = list(dup)
        assert r["label_duplicate_of"] in dup, (
            f"{r['id']}: duplicate label {r['label_duplicate_of']!r} not in {dup_keys}"
        )
        dup_lab = dup_keys.index(r["label_duplicate_of"])
        dup_q = choice_question(DUP_INSTRUCTIONS, dup)
        dup_tgt = [1.0 if i == dup_lab else 0.0 for i in range(len(dup_keys))]
        use_lab = int(r["label_usefulness"])
        assert 0 <= use_lab <= 4
        use_q = score_question(USEFULNESS_INSTRUCTIONS, USEFULNESS_LEVELS)
        use_tgt = [1.0 if i == use_lab else 0.0 for i in range(len(USEFULNESS_LEVELS))]
        tasks = fixed + [
            ("kind", kind_q, kind_lab, kind_tgt),
            ("duplicate_of", dup_q, dup_lab, dup_tgt),
            ("usefulness", use_q, use_lab, use_tgt),
        ]
        for task, q, lab, tgt in tasks:
            meta = {
                "source_file": "questions.jsonl",
                "source_line": lineno,
                "id": r["id"],
                "session_id": r["session_id"],
                "borderline": bool(r["borderline"]),
                "queue_len": len(r["queue"]),
            }
            row = finish_row(
                f"liveqa_moderation:test:{task}:{r['id']}",
                "liveqa_moderation", "test", task, task, state, q,
                lab, tgt, meta,
            )
            sink.emit(row)
    audit["exclusions"]["liveqa_moderation"] = [
        "Banking policy compliance dataset skipped from 512-token arena: native prompts ~4514 chars, policy tail truncates (documented in docs/03)",
    ]


def compute_audit_stats(sink, audit):
    # group stats directly from manifest files after closing is not yet done; do in emit order
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="/tmp/opencode/new-eval")
    ap.add_argument("--out", default="data/manifests")
    args = ap.parse_args()
    raw = Path(args.raw)
    out = Path(args.out)
    sink = ManifestSink(out)
    audit = {
        "schema": "next-laya-manifest-audit/1",
        "builder": "scripts/build_manifests.py",
        "provenance": {},
        "exclusions": {},
        "missing_labels": {},
    }
    build_decisiongator(sink, raw, audit)
    build_tamarillo_routing(sink, raw, audit)
    build_tamarillo_refusal(sink, raw, audit)
    build_chris(sink, raw, audit)
    build_delvix(sink, raw, audit)
    build_liveqa(sink, raw, audit)
    sink.close()

    # Verify every written manifest and compute per-file stats by re-reading.
    files = {}
    total_rows = 0
    for key in sorted(sink.paths):
        path = sink.paths[key]
        dataset, split, task = key
        n = n_labeled = n_unlabeled = 0
        labels = collections.Counter()
        option_counts = collections.Counter()
        types = collections.Counter()
        state_chars = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            n += 1
            if r["label_index"] is None:
                n_unlabeled += 1
            else:
                n_labeled += 1
                labels[str(r["label_index"])] += 1
            option_counts[len(r["options"])] += 1
            types[r["question"]["type"]] += 1
            s = r["state"]
            state_chars.append(len(s) if isinstance(s, str) else len(json.dumps(s, ensure_ascii=False)))
        assert n == sink.rows[key]
        total_rows += n
        fname = path.name
        files[fname] = {
            "dataset": dataset, "split": split, "task": task,
            "rows": n, "labeled": n_labeled, "unlabeled": n_unlabeled,
            "label_counts": dict(sorted(labels.items(), key=lambda kv: int(kv[0]))),
            "question_types": dict(types),
            "option_counts": {str(k): v for k, v in sorted(option_counts.items())},
            "state_chars": {
                "min": min(state_chars), "max": max(state_chars),
                "mean": round(sum(state_chars) / len(state_chars), 2),
                "median": sorted(state_chars)[len(state_chars) // 2],
            },
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
    audit["files"] = files
    audit["counts"] = {
        "manifest_files": len(files),
        "rows_total": total_rows,
        "labeled_total": sum(v["labeled"] for v in files.values()),
        "unlabeled_total": sum(v["unlabeled"] for v in files.values()),
    }
    (out / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit["counts"], indent=2))
    for fname, info in files.items():
        print(f"{fname}: rows={info['rows']} labeled={info['labeled']} "
              f"unlabeled={info['unlabeled']} types={info['question_types']} "
              f"opts={info['option_counts']}")


if __name__ == "__main__":
    main()
