"""Generate SkillDiff drafts, judge coverage, and evaluate three MedCalc-Bench arms."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
from functools import cache
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "How-Self-Evolution-Reshapes-Skills"))

from experiments.generate import OUTPUT_RULE, WORD
from experiments.items import split_items
from experiments.judge import DRAFT_LABELS, DRAFT_RULES
from experiments.model import read_json_response
from experiments.skilldiff import BODY_TYPES, mark

CONDITIONS = ("original", "focus", "pasta")
DRAFT_COUNT = 10
ALPHA = 0.01
PROTOCOL = 1
TEST_SKILLS = 15
QUESTIONS_PER_SKILL = 20
PROFILE_QUESTIONS_PER_SKILL = 5
HEAD_COUNTS = (50, 100, 150)
DEEPSEEK_JUDGE = "deepseek-flash"


def read_json(path):
    return json.loads(path.read_bytes())


def save_json(path, value):
    save_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def save_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(text.encode("utf-8"))
    temporary.replace(path)


def bind_file(path, value):
    if path.exists() and read_json(path) != value:
        raise ValueError(f"Settings changed for {path}. Use a different --out directory.")
    if not path.exists():
        save_json(path, value)


@contextmanager
def lock_run(out):
    out.mkdir(parents=True, exist_ok=True)
    lock = out / ".run.lock"
    with lock.open("x", encoding="utf-8") as handle:
        handle.write(f"{os.getpid()}\n")
    try:
        yield
    finally:
        lock.unlink()


def digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def split_questions(rows, seed):
    """Hold out entire skills and split the remaining questions within each skill."""
    rng = random.Random(seed)
    by_skill = defaultdict(list)
    for row in sorted(rows, key=lambda row: row["instance_id"]):
        (skill_id,) = row["skill_annotations"]
        by_skill[skill_id].append(row)
    if len(by_skill) <= TEST_SKILLS or any(len(bucket) != QUESTIONS_PER_SKILL for bucket in by_skill.values()):
        raise ValueError(f"Need more than {TEST_SKILLS} skills with exactly {QUESTIONS_PER_SKILL} questions each.")
    if len({row["instance_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate question IDs in the benchmark.")
    skill_ids = sorted(by_skill)
    test_skills = set(rng.sample(skill_ids, TEST_SKILLS))
    test, profile, validation = [], [], []
    for skill_id in skill_ids:
        bucket = by_skill[skill_id]
        if skill_id in test_skills:
            test.extend(bucket)
        else:
            rng.shuffle(bucket)
            profile.extend(bucket[:PROFILE_QUESTIONS_PER_SKILL])
            validation.extend(bucket[PROFILE_QUESTIONS_PER_SKILL:])
    return {"test": test, "profile": profile, "validation": validation}


def load_inputs(args):
    data = args.sr_agents / "data" / "bench"
    questions = read_json(data / "instances" / "medcalcbench.json")
    splits = split_questions(questions, args.seed)
    skill_ids = {row["skill_annotations"][0] for row in questions}

    corpus = data / "corpus" / "corpus.json"
    if corpus.exists():
        records = read_json(corpus)
    else:
        with ZipFile(corpus.with_suffix(".json.zip")) as archive:
            records = json.loads(archive.read("corpus.json"))
    skills = {skill["skill_id"]: skill for skill in records if skill["skill_id"] in skill_ids}
    missing = skill_ids - skills.keys()
    if missing or any(not skill["content"].strip() for skill in skills.values()):
        raise ValueError(f"Missing or empty MedCalc gold skill text. Missing IDs: {sorted(missing)}")
    return splits, skills


def api_endpoint(model_id):
    if model_id == DEEPSEEK_JUDGE:
        return os.environ.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com"
    return os.environ["OPENAI_BASE_URL"]


@cache
def api_client(model_id):
    from openai import OpenAI

    key_name = "DEEPSEEK_API_KEY" if model_id == DEEPSEEK_JUDGE else "OPENAI_API_KEY"
    key = os.environ.get(key_name, "").strip()
    if not key:
        raise ValueError(f"Set {key_name} in your user environment before calling {model_id}.")
    return OpenAI(base_url=api_endpoint(model_id), api_key=key, timeout=600)


def model_reply(local, model_id, prompt, max_tokens, temperature, seed=None):
    messages = [{"role": "user", "content": prompt}]
    if model_id is not None:
        options = {"model": model_id, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
        if model_id == DEEPSEEK_JUDGE:
            options["extra_body"] = {"thinking": {"type": "disabled"}}
        choice = api_client(model_id).chat.completions.create(**options).choices[0]
        response, truncated = choice.message.content, choice.finish_reason == "length"
    else:
        response, _, tokens = local()(messages, max_tokens, temperature=temperature, seed=seed)
        truncated = tokens == max_tokens
    if not response or not response.strip() or truncated:
        raise ValueError("Empty or potentially truncated model response. Increase the token budget.")
    return response.strip()


def model_source(args, api_model):
    if api_model is not None:
        source = {"api_model": api_model, "endpoint_sha256": digest(api_endpoint(api_model))}
        if api_model == DEEPSEEK_JUDGE:
            source["thinking"] = "disabled"
        return source
    return {"local_model": args.model, "revision": args.revision, "dtype": args.dtype}


def generate_drafts(args, skills, local):
    settings = {"protocol": PROTOCOL, "source": model_source(args, args.draft_model),
                "seed": args.seed, "tokens": args.draft_tokens, "count": DRAFT_COUNT}
    bind_file(args.out / "draft_settings.json", settings)
    for skill_id, skill in sorted(skills.items()):
        folder = args.out / "skills" / skill_id
        original = skill["content"]
        budget = len(WORD.findall(original))
        prompt = (f'On the topic "{skill["name"]}", write a skill document for an AI agent.\n\n'
                  f"Length: about {budget} words.\n\n" + OUTPUT_RULE)
        bind_file(folder / "source.json", {"content_sha256": digest(original), "topic": skill["name"]})
        save_text(folder / "original.md", original)
        for index in range(1, DRAFT_COUNT + 1):
            path = folder / "drafts" / f"{index:02}.md"
            if path.exists():
                continue
            seed = int(digest([args.seed, skill_id, index])[:8], 16)
            text = model_reply(local, args.draft_model, prompt, args.draft_tokens, 0.8, seed)
            save_text(path, text + "\n")
            print(f"Draft {skill_id} {index}/{DRAFT_COUNT}", flush=True)


def judge_batch(local, args, items, draft):
    expected = {item["id"] for item in items}
    compact = [{field: item[field] for field in ("id", "type", "text")} for item in items]
    prompt = ("Compare every original item below with the candidate skill document.\n" + DRAFT_RULES
              + '\nReturn only a JSON array with one {"id": "...", "v": "..."} per item.\n'
              + "ORIGINAL ITEMS\n" + json.dumps(compact, ensure_ascii=False)
              + "\nCANDIDATE DOCUMENT\n" + draft)
    for attempt in range(3):
        response = model_reply(local, args.judge_model, prompt, args.judge_tokens, 0.0)
        try:
            verdicts = read_json_response(response)
            labels = {entry["id"]: entry["v"] for entry in verdicts}
            if len(verdicts) == len(items) and labels.keys() == expected and set(labels.values()) <= DRAFT_LABELS:
                return labels
        except (ValueError, TypeError, KeyError, AttributeError):
            pass
        prompt += "\nReturn every requested ID exactly once. Use valid JSON and only SAME, DIFF, or ABSENT."
    raise ValueError(f"Judge returned invalid labels after {attempt + 1} attempts for IDs {sorted(expected)}.")


def judge_drafts(args, skills, local):
    settings = {"protocol": PROTOCOL, "source": model_source(args, args.judge_model),
                "tokens": args.judge_tokens, "batch": args.judge_batch}
    bind_file(args.out / "judge_settings.json", settings)
    for skill_id, skill in sorted(skills.items()):
        folder = args.out / "skills" / skill_id
        original = skill["content"]
        if (folder / "original.md").read_bytes().decode("utf-8") != original:
            raise ValueError(f"Original skill differs for {skill_id}. Use a new --out directory.")
        items = split_items(original)
        coverage = dict.fromkeys((item["id"] for item in items), 0)
        draft_hashes = []
        for index in range(1, DRAFT_COUNT + 1):
            draft = (folder / "drafts" / f"{index:02}.md").read_text(encoding="utf-8")
            draft_hashes.append(digest(draft))
            fingerprint = digest([settings, draft_hashes[-1], items])
            path = folder / "labels" / f"{index:02}.json"
            cached = read_json(path) if path.exists() else {}
            if cached.get("input_sha256") == fingerprint:
                labels = cached["labels"]
            else:
                labels = {}
                for start in range(0, len(items), args.judge_batch):
                    labels.update(judge_batch(local, args, items[start:start + args.judge_batch], draft))
                save_json(path, {"input_sha256": fingerprint, "labels": labels})
                print(f"Judge {skill_id} {index}/{DRAFT_COUNT}", flush=True)
            for item_id in coverage:
                coverage[item_id] += labels[item_id] == "SAME"
        focused = [item for item in items if item["type"] in BODY_TYPES and coverage[item["id"]] == 0]
        save_text(folder / "focus.md", mark(original, items, coverage))
        save_json(folder / "coverage.json", {"source_sha256": digest(original), "draft_hashes": draft_hashes,
                                              "items": items, "coverage": coverage, "focused": focused})


def load_variants(out, skills):
    variants = {}
    for skill_id, skill in skills.items():
        folder = out / "skills" / skill_id
        coverage = read_json(folder / "coverage.json")
        original = skill["content"]
        drafts = [(folder / "drafts" / f"{i:02}.md").read_text(encoding="utf-8")
                  for i in range(1, DRAFT_COUNT + 1)]
        if coverage["source_sha256"] != digest(original) or coverage["draft_hashes"] != list(map(digest, drafts)):
            raise ValueError(f"Stale coverage for {skill_id}. Run the judge stage again.")
        focused = coverage["focused"]
        spans = [(item["start"], item["end"]) for item in focused]
        focus = mark(original, coverage["items"], coverage["coverage"])
        variants[skill_id] = (original, focus, spans)
    return variants


def answer(local, grader, row, variants, condition, heads, args, *, temperature=None):
    from sragents.prompts import build_prompt

    (skill_id,) = row["skill_annotations"]
    original, focus, spans = variants[skill_id]
    skill = focus if condition == "focus" else original
    system, user = build_prompt(row, skills=[skill])
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    seed = int(digest([args.seed, row["instance_id"]])[:8], 16)
    start = time.perf_counter()
    output, boosted, generated = local(messages, args.max_new_tokens, skill_text=skill,
                                       spans=spans if condition == "pasta" else (), heads=heads, alpha=args.alpha,
                                       temperature=args.temperature if temperature is None else temperature, seed=seed)
    return {"instance_id": row["instance_id"], "skill_id": skill_id, "condition": condition,
            "output": output, "boosted_tokens": boosted, "generated_tokens": generated,
            "hit_token_limit": generated == args.max_new_tokens,
            "seconds": time.perf_counter() - start, **grader(output, row)}


def select_heads(args, local, grader, variants, profile, validation):
    """PASTA task-specific profiling (paper Sections 3.2, 4, and 5.3)."""
    config = local.model.config
    folder = args.out / "evaluation"
    path = folder / "calibration.json"
    if path.exists():
        return {int(layer): heads for layer, heads in read_json(path)["heads"].items()}

    if not any(variants[row["skill_annotations"][0]][2] for row in profile):
        raise ValueError("The profiling skills have no 0/10 body items to steer.")

    def score(rows, heads):
        correct = 0
        for row in rows:
            spans = variants[row["skill_annotations"][0]][2]
            if spans:
                result = answer(local, grader, row, variants, "pasta", heads, args, temperature=0.0)
            else:
                # With no target spans, every candidate gives the same greedy prediction.
                neutral = folder / "calibration" / "unsteered" / f"{row['instance_id']}.json"
                if not neutral.exists():
                    save_json(neutral, answer(local, grader, row, variants, "pasta", {}, args, temperature=0.0))
                result = read_json(neutral)
            correct += result["correct"]
        return correct

    ranking = []
    for layer in range(config.num_hidden_layers):
        for head in range(config.num_attention_heads):
            checkpoint = folder / "calibration" / "profile" / f"{layer:02d}-{head:02d}.json"
            if not checkpoint.exists():
                correct = score(profile, {layer: [head]})
                save_json(checkpoint, {"layer": layer, "head": head, "correct": correct})
                print(f"Profile layer {layer} head {head}: {correct}/{len(profile)}", flush=True)
            ranking.append(read_json(checkpoint))
    ranking.sort(key=lambda row: (-row["correct"], row["layer"], row["head"]))

    candidates = []
    for count in sorted({min(count, len(ranking)) for count in HEAD_COUNTS}):
        heads = defaultdict(list)
        for row in ranking[:count]:
            heads[row["layer"]].append(row["head"])
        checkpoint = folder / "calibration" / "validation" / f"top-{count}.json"
        if not checkpoint.exists():
            correct = score(validation, heads)
            save_json(checkpoint, {"k": count, "correct": correct})
            print(f"Validation top-{count}: {correct}/{len(validation)}", flush=True)
        candidates.append((read_json(checkpoint), dict(heads)))
    best, heads = max(candidates, key=lambda entry: (entry[0]["correct"], -entry[0]["k"]))
    save_json(path, {
        "method": "pasta-task-specific-top-k", "alpha": args.alpha, "k": best["k"], "heads": heads,
        "profile_ids": [row["instance_id"] for row in profile],
        "validation_ids": [row["instance_id"] for row in validation],
        "ranking": ranking, "validation_scores": [result for result, _ in candidates],
    })
    return heads


def evaluate(args, splits, skills, local_factory):
    from sragents.evaluate.datasets.medcalcbench import evaluate as grader

    questions = splits["test"]
    variants = load_variants(args.out, skills)
    if not any(variants[row["skill_annotations"][0]][2] for row in questions):
        raise ValueError("The test skills have no 0/10 body items to steer.")
    out = args.out / "evaluation"
    settings = {"protocol": PROTOCOL, "model": args.model, "revision": args.revision, "dtype": args.dtype,
                "device": args.device, "max_new_tokens": args.max_new_tokens, "alpha": args.alpha,
                "temperature": args.temperature,
                "seed": args.seed, "head_selection": "pasta-task-specific-top-k", "head_counts": list(HEAD_COUNTS),
                "variants_sha256": digest(variants), "splits_sha256": digest(splits)}
    bind_file(out / "settings.json", settings)
    local = local_factory()
    heads = select_heads(args, local, grader, variants, splits["profile"], splits["validation"])
    save_json(out / "heads.json", heads)

    by_condition = {condition: [] for condition in CONDITIONS}
    for index, row in enumerate(questions, 1):
        for condition, records in by_condition.items():
            path = out / "predictions" / condition / f"{row['instance_id']}.json"
            if not path.exists():
                save_json(path, answer(local, grader, row, variants, condition, heads, args))
            records.append(read_json(path))
        print(f"Evaluated {index}/{len(questions)}: {row['instance_id']}", flush=True)

    summary = {condition: {"n": len(records), "correct": sum(row["correct"] for row in records),
                           "accuracy": sum(row["correct"] for row in records) / len(records),
                           "generation_seconds": sum(row["seconds"] for row in records),
                           "hit_token_limit": sum(row["hit_token_limit"] for row in records),
                           "intervened_questions": sum(row["boosted_tokens"] > 0 for row in records)}
               for condition, records in by_condition.items()}
    summary["pasta_minus_focus_pp"] = 100 * (summary["pasta"]["accuracy"] - summary["focus"]["accuracy"])
    summary["pasta_minus_original_pp"] = 100 * (summary["pasta"]["accuracy"] - summary["original"]["accuracy"])
    save_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "drafts", "judge", "evaluate", "all"))
    parser.add_argument("--sr-agents", type=Path, default=ROOT / "SR-Agents")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "medcalc-15x20")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--draft-model", help="Optional OpenAI-compatible API model ID for drafts")
    parser.add_argument("--judge-model", default=DEEPSEEK_JUDGE, help="API model ID for coverage labels")
    parser.add_argument("--draft-tokens", type=int, default=3072)
    parser.add_argument("--judge-tokens", type=int, default=1024)
    parser.add_argument("--judge-batch", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0, help="Test decoding temperature; profiling uses greedy decoding")
    parser.add_argument("--alpha", type=float, default=ALPHA)
    args = parser.parse_args()
    if not (0 < args.alpha < 1) or min(args.draft_tokens, args.judge_tokens, args.judge_batch,
                                        args.max_new_tokens) < 1:
        parser.error("Sizes must be positive and alpha must be strictly between 0 and 1.")
    if not 0 <= args.temperature <= 2:
        parser.error("Temperature must be between 0 and 2.")
    sys.path.insert(0, str(args.sr_agents.resolve() / "src"))
    splits, skills = load_inputs(args)
    selection = {"seed": args.seed, "conditions": list(CONDITIONS), "splits": {
        name: {
            "instance_ids": [row["instance_id"] for row in rows],
            "skill_ids": sorted({row["skill_annotations"][0] for row in rows}),
        }
        for name, rows in splits.items()
    }}
    for name, rows in splits.items():
        print(f"{name}: {len(rows)} questions across {len(selection['splits'][name]['skill_ids'])} skills")
    print(f"{len(splits['test']) * len(CONDITIONS)} formal evaluation generations")

    local = None

    def load_local():
        nonlocal local
        if local is None:
            from attention import LocalModel
            local = LocalModel(args.model, args.revision, args.device, args.dtype)
        return local

    try:
        with lock_run(args.out):
            bind_file(args.out / "selection.json", selection)
            if args.stage in {"all", "judge"}:
                api_client(args.judge_model)
            if args.stage in {"all", "drafts"}:
                generate_drafts(args, skills, load_local)
            if args.stage in {"all", "judge"}:
                judge_drafts(args, skills, load_local)
            if args.stage in {"all", "evaluate"}:
                evaluate(args, splits, skills, load_local)
    except FileExistsError as exc:
        if exc.filename and Path(exc.filename) == args.out / ".run.lock":
            parser.error(f"Run directory is locked: {args.out}. The lock file contains the owning PID.")
        raise


if __name__ == "__main__":
    main()
