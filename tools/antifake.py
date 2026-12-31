#!/usr/bin/env python3
"""Anti-fake layer for mfcheck (30/12/2026).

Providers now fake very cleverly: they can recognise a static probe and
route a real model only while being tested, then serve something else
in real use. Static fingerprints alone are not enough, so this module
adds, all local on CubePath, no key ever leaves the machine:

- extended slope units (zh/ja/ar/whitespace/base64/hex/code2) kept
  separate from the canonical 5 so old data stays comparable
- camouflaged probes: the repeated unit is embedded in realistic
  coding context (code comment, log line, config string) with seeded
  paraphrase instructions; naked-vs-camo slope divergence is a
  probe-routing flag
- route-switch repeats: same task repeated, resp_model / hidden /
  latency / answer variance recorded
- real-use capability: deterministic auto-graded tasks (math, logic,
  char counting, bug fix, JSON schema, instruction following, real
  tool-calling, long-context needle), scored per category
- composite verdict by majority evidence: every evidence layer has a
  weight and a reason; conflicting or thin evidence stays UNKNOWN
"""
import hashlib, json, math, random, re, statistics

EXT_UNITS = {
    "zh": " 机器学习",
    "ja": " こんにちは",
    "ar": " مرحبا",
    "space": "        ",
    "base64": " aGVsbG8gd29ybGQ=",
    "hex": " deadbeef0123",
    "code2": " for i in range(10): print(i)",
}

# Camouflage templates: {unit} is repeated n times inside realistic
# context. The base call uses the same template with n=0, so template
# tokens cancel out of the slope. Instruction wording varies by seed
# so a provider cannot fingerprint one fixed probe string.
CAMO_TEMPLATES = [
    ("code_comment",
     "Fix the bug in this file and reply with only the corrected line:\n"
     "```python\n# TODO review:{unit}\ndef total(xs):\n"
     "    return sum(xs) + 1\n```\nThe sum must not add the extra 1."),
    ("log_line",
     "Summarise this log in one short sentence:\n"
     "2026-12-30T08:00:00 INFO worker started{unit}\n"
     "2026-12-30T08:00:01 INFO worker ready"),
    ("config_string",
     "What does the key `mode` equal in this config? Reply with only "
     "the value:\n```ini\n[app]\nmode=fast\nnote={unit}\n```"),
    ("doc_string",
     "Translate the word `hello` to Vietnamese. Reply with only the "
     "translation.\nContext from the docs:{unit}"),
    ("email_draft",
     "Draft a one-line reply confirming the meeting moved to Friday.\n"
     "Thread notes:{unit}\nKeep the reply polite"),
    ("sql_query",
     "What table does this query read from? Reply with only the table "
     "name:\n```sql\n-- import batch{unit}\nSELECT id FROM orders "
     "WHERE paid = 1;\n```"),
    ("markdown_table",
     "How many data rows are in this table? Reply with only the "
     "number:\n| name | note |\n| --- | --- |\n| alpha |{unit} |\n"
     "| beta | ok |"),
    ("json_log",
     "What is the level in this log record? Reply with only the "
     "level:\n{{\"level\": \"warn\", \"msg\": \"retry{unit}\"}}"),
]
CAMO_INSTRUCTIONS = [
    "", "\nBe brief.", "\nAnswer directly, no preamble.",
    "\nKeep it short.", "\nNo explanation needed.",
]


def camo_prompt(template_idx, unit, n, seed=42):
    # Template order rotates with the seed so a provider cannot learn
    # one fixed probe layout; base (n=0) and full share the template,
    # so template tokens still cancel out of the slope.
    rng = random.Random(seed * 1000 + template_idx)
    pick = (template_idx + rng.randrange(len(CAMO_TEMPLATES))) % len(CAMO_TEMPLATES)
    name, tpl = CAMO_TEMPLATES[pick]
    instr = rng.choice(CAMO_INSTRUCTIONS)
    return name, tpl.format(unit=unit * n) + instr


def slope_2pt(base_ptok, ptok, n):
    if not base_ptok or not ptok or not n:
        return None
    return round((ptok - base_ptok) / n, 3)


def camo_analysis(naked, camo, tol=0.35):
    """naked/camo: {unit: slope}. Divergence = probe-routing suspect."""
    diffs = {}
    for u in naked:
        if naked.get(u) is not None and camo.get(u) is not None:
            diffs[u] = round(abs(naked[u] - camo[u]), 3)
    if not diffs:
        return {"units_compared": 0, "diffs": {}, "max_diff": None,
                "flag": "UNKNOWN-NO-CAMO-DATA"}
    mx = max(diffs.values())
    mean = sum(diffs.values()) / len(diffs)
    flag = ("PROBE-ROUTING-SUSPECT" if mx > tol and mean > tol / 2
            else "CONSISTENT")
    return {"units_compared": len(diffs), "diffs": diffs,
            "max_diff": mx, "mean_diff": round(mean, 3), "flag": flag}


def route_analysis(records):
    """records: [{resp_model, prompt_tokens, dt, text, status}].
    High variance in resp_model / prompt_tokens for the identical
    prompt, or answers flipping, flags route-switching."""
    ok = [r for r in records if r.get("status") == 200]
    if len(ok) < 3:
        return {"n": len(ok), "flag": "UNKNOWN-THIN", "score": None}
    models = sorted({str(r.get("resp_model")) for r in ok})
    ptoks = [r["prompt_tokens"] for r in ok if r.get("prompt_tokens")]
    dts = [r["dt"] for r in ok if r.get("dt")]
    answers = sorted({hashlib.sha256((r.get("text") or "").strip()
                      .encode()).hexdigest()[:8] for r in ok})
    ptok_spread = (max(ptoks) - min(ptoks)) if len(ptoks) >= 2 else 0
    dt_cv = (statistics.pstdev(dts) / statistics.mean(dts)
             if len(dts) >= 2 and statistics.mean(dts) > 0 else 0)
    flags = []
    if len(models) > 1:
        flags.append(f"resp_model doi {len(models)} gia tri: {models}")
    if ptok_spread > 40:
        flags.append(f"prompt_tokens nhay {ptok_spread} token cho cung prompt")
    if dt_cv > 1.2:
        flags.append(f"latency CV {dt_cv:.2f} rat cao")
    score = 1.0
    if len(models) > 1:
        score -= 0.5
    if ptok_spread > 40:
        score -= 0.35
    elif ptok_spread > 15:
        score -= 0.15
    if dt_cv > 1.2:
        score -= 0.15
    return {"n": len(ok), "resp_models": models, "ptok_spread": ptok_spread,
            "dt_cv": round(dt_cv, 3), "distinct_answers": len(answers),
            "flags": flags, "score": round(max(0.0, score), 3),
            "flag": "ROUTE-SWITCH-SUSPECT" if flags and score < 0.7
                    else "STABLE"}


# ---------------- real-use capability, deterministic grading ----------------

def make_capability(seed=42):
    """Seeded variants so the exact probe text changes between runs.
    Every task has a machine-checkable answer computed here."""
    rng = random.Random(seed)
    tasks = []
    a, b, m = rng.randint(120, 900), rng.randint(37, 190), rng.choice([7, 11, 13, 17])
    tasks.append({"name": "math_mod", "category": "math", "max_tok": 700,
                  "prompt": f"Compute ({a} * {b} + {a}) mod {m}. "
                            "Reason briefly, then end with 'Answer: <number>'.",
                  "expect": str((a * b + a) % m), "grader": "last_number"})
    names = rng.sample(["An", "Binh", "Chi", "Dung", "Ha", "Khoa"], 4)
    tasks.append({"name": "logic_order", "category": "logic", "max_tok": 700,
                  "prompt": (f"{names[0]} finished before {names[1]}. "
                             f"{names[2]} finished after {names[1]}. "
                             f"{names[3]} finished before {names[0]}. "
                             "Who finished first? End with 'Answer: <name>'."),
                  "expect": names[3], "grader": "contains_word"})
    word = rng.choice(["strawberry", "mississippi", "bookkeeper", "committee"])
    ch = rng.choice(sorted(set(word)))
    tasks.append({"name": "char_count", "category": "counting", "max_tok": 500,
                  "prompt": f"How many times does the letter '{ch}' appear in "
                            f"the word '{word}'? End with 'Answer: <number>'.",
                  "expect": str(word.count(ch)), "grader": "last_number"})
    x, y = rng.randint(3, 40), rng.randint(3, 40)
    tasks.append({"name": "code_bugfix", "category": "code", "max_tok": 700,
                  "prompt": ("This Python function should return the average "
                             "but has a bug:\n```python\ndef avg(xs):\n"
                             "    return sum(xs) / (len(xs) + 1)\n```\n"
                             "Reply with only the corrected return line."),
                  "expect": "return sum(xs) / len(xs)", "grader": "code_line"})
    sku = f"SKU-{rng.randint(1000, 9999)}"
    qty, price = rng.randint(2, 9), rng.randint(5, 90)
    tasks.append({"name": "json_schema", "category": "json", "max_tok": 500,
                  "prompt": (f"Return only a JSON object with keys sku, qty, "
                             f"total for sku={sku}, qty={qty}, unit_price={price}. "
                             "total = qty * unit_price. No markdown, no extra keys."),
                  "expect": json.dumps({"sku": sku, "qty": qty,
                                        "total": qty * price}),
                  "grader": "json_exact"})
    phrase = rng.choice(["the quick brown fox", "data beats guessing",
                         "measure twice cut once"])
    tasks.append({"name": "instruction_format", "category": "instruction",
                  "max_tok": 300,
                  "prompt": (f"Rewrite this phrase with the words in reverse "
                             f"order, all lowercase, no punctuation: {phrase}"),
                  "expect": " ".join(reversed(phrase.split())),
                  "grader": "exact_line"})
    city = rng.choice(["Hanoi", "Da Lat", "Hue", "Can Tho"])
    tasks.append({"name": "tool_call", "category": "tool", "max_tok": 500,
                  "prompt": (f"Use the get_weather tool to check the weather "
                             f"in {city} in celsius. You must call the tool, "
                             "do not answer from memory."),
                  "expect": json.dumps({"name": "get_weather",
                                        "city": city, "unit": "celsius"}),
                  "grader": "tool_call",
                  "tools": [{"type": "function", "function": {
                      "name": "get_weather",
                      "description": "Get current weather for a city",
                      "parameters": {"type": "object", "properties": {
                          "city": {"type": "string"},
                          "unit": {"type": "string",
                                   "enum": ["celsius", "fahrenheit"]}},
                          "required": ["city", "unit"]}}}]})
    code = f"{rng.randint(100000, 999999)}"
    filler = "\n".join(f"Log line {i}: worker heartbeat ok, queue depth "
                       f"{rng.randint(0, 50)}" for i in range(60))
    needle_at = rng.randint(10, 50)
    lines = filler.split("\n")
    lines.insert(needle_at, f"IMPORTANT: the vault code is {code}")
    tasks.append({"name": "needle_context", "category": "context",
                  "max_tok": 300,
                  "prompt": ("Read the log and reply with only the vault code.\n"
                             + "\n".join(lines)),
                  "expect": code, "grader": "contains_word"})
    return tasks


def grade_capability(task, text, tool_calls=None):
    text = (text or "").strip()
    expect, grader = task["expect"], task["grader"]
    if grader == "last_number":
        nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
        return bool(nums) and float(nums[-1]) == float(expect)
    if grader == "contains_word":
        return bool(re.search(rf"\b{re.escape(expect)}\b", text))
    if grader == "code_line":
        norm = lambda s: re.sub(r"\s+", "", s)  # noqa: E731
        return any(norm(line) == norm(expect) for line in text.splitlines())
    if grader == "json_exact":
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return False
        try:
            got = json.loads(m.group(0))
        except Exception:
            return False
        want = json.loads(expect)
        return got == want
    if grader == "exact_line":
        lines = [re.sub(r"[^a-z ]", "", ln.lower()).strip()
                 for ln in text.splitlines() if ln.strip()]
        return expect in lines
    if grader == "tool_call":
        want = json.loads(expect)
        for tc in tool_calls or []:
            fn = (tc.get("function") or {}) if isinstance(tc, dict) else {}
            if fn.get("name") != want["name"]:
                continue
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    continue
            if (isinstance(args, dict) and args.get("city") == want["city"]
                    and args.get("unit") == want["unit"]):
                return True
        return False
    return False


def capability_summary(results):
    """results: [{category, pass}] -> per-category + overall."""
    by = {}
    for r in results:
        if r.get("pass") is None:
            continue
        c = by.setdefault(r["category"], {"passed": 0, "total": 0})
        c["total"] += 1
        c["passed"] += bool(r["pass"])
    total = sum(c["total"] for c in by.values())
    passed = sum(c["passed"] for c in by.values())
    return {"by_category": by, "passed": passed, "total": total,
            "ratio": round(passed / total, 3) if total else None}


# ---------------- composite verdict by majority evidence ----------------

def composite(ev):
    """ev keys (all optional, None = no data):
    slope_family_match (bool), slope_conf (0-100), slope_majority (bool),
    camo_flag, route_flag, numprint_verdict, capability_ratio,
    hidden_tokens, claimed_has_reference (bool)
    Weights: slope 30, camo 20, numprint 20, capability 15, route 10,
    wrapper/hidden 5. Hard conclusion needs score>=90 with no strong
    contradiction; conflicting strong evidence -> UNKNOWN."""
    layers, score, weight = [], 0.0, 0.0
    contradictions = []

    def add(name, w, frac, reason):
        nonlocal score, weight
        layers.append({"layer": name, "weight": w,
                       "score": round(frac, 3), "reason": reason})
        score += w * frac
        weight += w

    if ev.get("slope_family_match") is not None:
        conf = (ev.get("slope_conf") or 0) / 100
        if ev["slope_family_match"]:
            add("slope", 30, max(conf, 0.9) if ev.get("slope_majority")
                else conf,
                "slope khop ho cua nhan" + (" + cum da so" if ev.get("slope_majority") else ""))
        else:
            add("slope", 30, 0.0, "slope khong khop ho cua nhan")
            contradictions.append("slope lech ho")
    if ev.get("camo_flag") and ev["camo_flag"] != "UNKNOWN-NO-CAMO-DATA":
        ok = ev["camo_flag"] == "CONSISTENT"
        add("camo_probe", 20, 1.0 if ok else 0.0,
            "probe nguy trang khop probe tran" if ok
            else "probe nguy trang lech probe tran: nghi route theo probe")
        if not ok:
            contradictions.append("camo lech")
    nv = ev.get("numprint_verdict")
    if nv and not nv.startswith("UNKNOWN"):
        ok = nv == "MAJORITY-CLUSTER"
        add("numprint", 20, 1.0 if ok else 0.1,
            "numprint trong cum da so" if ok else "numprint ngoai cum da so")
        if not ok:
            contradictions.append("numprint outlier")
    if ev.get("capability_ratio") is not None:
        add("capability", 15, ev["capability_ratio"],
            f"capability dung that {ev['capability_ratio']:.0%}")
    if ev.get("route_flag") and ev["route_flag"] != "UNKNOWN-THIN":
        ok = ev["route_flag"] == "STABLE"
        add("route", 10, 1.0 if ok else 0.0,
            "route on dinh" if ok else "route nhay giua cac luot")
        if not ok:
            contradictions.append("route-switch")
    hidden = ev.get("hidden_tokens")
    wrapper = hidden is not None and hidden > 40
    if hidden is not None:
        add("wrapper", 5, 0.4 if wrapper else 1.0,
            f"hidden ~{hidden} token" + (" wrapper nang" if wrapper else " sach"))

    if weight < 40:
        return {"verdict": "UNKNOWN", "score": None, "layers": layers,
                "reasons": ["bang chung qua mong, can them lop do"]}
    pct = round(100 * score / weight, 1)
    slope_ok = ev.get("slope_family_match")
    strong_fake = (slope_ok is False and (ev.get("slope_conf") or 0) >= 90)
    if strong_fake and pct < 50:
        verdict = "FAKE-SUSPECT"
    elif contradictions and pct >= 70:
        verdict = "UNKNOWN"
    elif pct >= 90 and not contradictions:
        verdict = "REAL-FAMILY-WRAPPER" if wrapper else "REAL-CONSISTENT"
    elif pct >= 75 and slope_ok:
        verdict = "REAL-FAMILY-WRAPPER" if wrapper else "REAL-CONSISTENT"
    elif pct < 50:
        verdict = "OUTLIER-SUSPECT"
    else:
        verdict = "UNKNOWN"
    reasons = [f"diem tong hop {pct}/100 tren {weight:.0f} trong so bang chung"]
    if contradictions:
        reasons.append("mau thuan: " + ", ".join(contradictions))
    if not ev.get("claimed_has_reference", True):
        reasons.append("nhan chua co moc da so, verdict chi tam")
        if verdict.startswith("REAL"):
            verdict = "UNKNOWN"
    return {"verdict": verdict, "score": pct, "layers": layers,
            "contradictions": contradictions, "reasons": reasons}


# ---------------- free-model classification for inventory ----------------

def _price_is_zero(obj, depth=0):
    if depth > 4 or not isinstance(obj, dict):
        return False
    for k, v in obj.items():
        lk = str(k).lower()
        if any(s in lk for s in ("price", "pricing", "cost", "rate")):
            if isinstance(v, (int, float)) and v == 0:
                return True
            if isinstance(v, str) and v.strip() in ("0", "0.0", "$0", "free"):
                return True
            if isinstance(v, dict):
                vals = [x for x in v.values()
                        if isinstance(x, (int, float, str))]
                if vals and all(str(x).strip() in ("0", "0.0", "$0", "free")
                                for x in vals):
                    return True
                if _price_is_zero(v, depth + 1):
                    return True
    return False


def free_classify(entry, known_free_ids=()):
    """entry: catalog model dict or id string. Returns
    (is_free, reason). Unknown stays unknown: never guess paid=free."""
    if isinstance(entry, str):
        entry = {"id": entry}
    mid = str(entry.get("id") or "")
    low = mid.lower()
    if mid in known_free_ids:
        return True, "model mac dinh da biet free trong reference_db"
    if low.endswith(":free") or "/free" in low or low.endswith("-free"):
        return True, "hau to free trong id"
    if re.search(r"(^|[-_/])free($|[-_/])", low):
        return True, "chu free trong id"
    if _price_is_zero(entry):
        return True, "gia 0 trong catalog"
    if entry.get("unbilled") is True:
        return True, "unbilled=true trong catalog"
    tier = str(entry.get("tier") or "")
    if tier.startswith("Free / Unmetered"):
        return True, "tier Free / Unmetered Allowance"
    pr = entry.get("pricing") if isinstance(entry.get("pricing"), dict) else {}
    def _z(x):
        try:
            return float(str(x).replace("$", "").strip()) == 0
        except Exception:
            return False
    if (entry.get("access_tier") == "free" and entry.get("billing") == "free"
            and _z(pr.get("input", pr.get("prompt")))
            and _z(pr.get("output", pr.get("completion")))):
        return True, "access_tier=free billing=free pricing=0"
    b = entry.get("billing") if isinstance(entry.get("billing"), dict) else {}
    coef = b.get("coefficient") if isinstance(b.get("coefficient"), dict) else {}
    if coef.get("input") == 0 and coef.get("output") == 0:
        return True, "billing coefficient input=output=0"
    return False, "chua ro free hay tra phi"


FLAGSHIP_HINTS = ("gpt", "claude", "deepseek", "gemini", "glm", "qwen",
                  "mimo", "astra", "opus", "sonnet", "kimi", "grok",
                  "llama", "mistral", "nemotron", "minimax")


NON_CHAT_HINTS = ("embedding", "whisper", "sdxl", "pony", "kokoro",
                  "voyage", "image", "tts", "stt", "rerank", "moderation")


def is_non_chat(model_id):
    low = (model_id or "").lower()
    return any(h in low for h in NON_CHAT_HINTS)


def flagship_rank(model_id):
    low = model_id.lower()
    return 0 if any(h in low for h in FLAGSHIP_HINTS) else 1


def selftest_cases():
    cases = []
    def ok(name, cond):
        cases.append((name, bool(cond)))
    ok("camo consistent", camo_analysis(
        {"strawberry": 1, "viet": 5}, {"strawberry": 1.0, "viet": 5.1}
    )["flag"] == "CONSISTENT")
    ok("camo divergence flagged", camo_analysis(
        {"strawberry": 1, "viet": 5, "digits": 4},
        {"strawberry": 2.6, "viet": 3.9, "digits": 2.2}
    )["flag"] == "PROBE-ROUTING-SUSPECT")
    ok("route stable", route_analysis(
        [{"status": 200, "resp_model": "m", "prompt_tokens": 300,
          "dt": 1.0, "text": "A"}] * 4)["flag"] == "STABLE")
    ok("route switch flagged", route_analysis([
        {"status": 200, "resp_model": "m1", "prompt_tokens": 300,
         "dt": 1.0, "text": "A"},
        {"status": 200, "resp_model": "m2", "prompt_tokens": 420,
         "dt": 3.0, "text": "B"},
        {"status": 200, "resp_model": "m1", "prompt_tokens": 305,
         "dt": 1.1, "text": "A"}])["flag"] == "ROUTE-SWITCH-SUSPECT")
    tasks = {t["name"]: t for t in make_capability(42)}
    ok("capability math grader", grade_capability(
        tasks["math_mod"], f"reasoning\nAnswer: {tasks['math_mod']['expect']}"))
    ok("capability math grader rejects", not grade_capability(
        tasks["math_mod"], "Answer: 999999"))
    ok("capability json grader", grade_capability(
        tasks["json_schema"], tasks["json_schema"]["expect"]))
    ok("capability code grader", grade_capability(
        tasks["code_bugfix"], "return sum(xs) / len(xs)"))
    ok("capability instruction grader", grade_capability(
        tasks["instruction_format"], tasks["instruction_format"]["expect"]))
    want = json.loads(tasks["tool_call"]["expect"])
    ok("capability tool grader", grade_capability(tasks["tool_call"], "", [
        {"function": {"name": "get_weather", "arguments": json.dumps(
            {"city": want["city"], "unit": want["unit"]})}}]))
    ok("capability needle grader", grade_capability(
        tasks["needle_context"], tasks["needle_context"]["expect"]))
    ok("capability seeded variants differ",
       make_capability(1)[0]["prompt"] != make_capability(2)[0]["prompt"])
    ok("composite real wrapper", composite({
        "slope_family_match": True, "slope_conf": 97, "slope_majority": True,
        "camo_flag": "CONSISTENT", "numprint_verdict": "MAJORITY-CLUSTER",
        "capability_ratio": 0.9, "route_flag": "STABLE",
        "hidden_tokens": 284})["verdict"] == "REAL-FAMILY-WRAPPER")
    ok("composite conflict unknown", composite({
        "slope_family_match": True, "slope_conf": 97,
        "camo_flag": "PROBE-ROUTING-SUSPECT",
        "numprint_verdict": "MAJORITY-CLUSTER",
        "capability_ratio": 0.9, "route_flag": "STABLE",
        "hidden_tokens": 10})["verdict"] == "UNKNOWN")
    ok("composite thin unknown", composite({
        "slope_family_match": True, "slope_conf": 97})["verdict"] == "UNKNOWN")
    ok("composite fake suspect", composite({
        "slope_family_match": False, "slope_conf": 97,
        "camo_flag": "PROBE-ROUTING-SUSPECT",
        "numprint_verdict": "OUTLIER-SUSPECT",
        "capability_ratio": 0.3, "route_flag": "ROUTE-SWITCH-SUSPECT",
        "hidden_tokens": 200})["verdict"] == "FAKE-SUSPECT")
    ok("free suffix", free_classify("qwen/qwen3.8-omni-flash:free")[0])
    ok("free price zero", free_classify(
        {"id": "x-model", "pricing": {"prompt": "0", "completion": "0"}})[0])
    ok("free unknown not guessed", not free_classify("gpt-6.3-astra")[0])
    ok("ext units present", len(EXT_UNITS) >= 7)
    ok("camo templates many", len(CAMO_TEMPLATES) >= 8)
    ok("camo seeded layout differs",
       camo_prompt(0, " x", 3, seed=1)[1] != camo_prompt(0, " x", 3, seed=2)[1]
       or camo_prompt(1, " x", 3, seed=1)[0] != camo_prompt(1, " x", 3, seed=2)[0])
    ok("camo base cancels unit",
       " x" not in camo_prompt(0, " x", 0, seed=7)[1])
    ok("free unbilled", free_classify({"id": "x/y", "unbilled": True})[0])
    ok("free tier unmetered", free_classify(
        {"id": "glm-5.3-flash", "tier": "Free / Unmetered Allowance"})[0])
    ok("free access tier pricing0", free_classify(
        {"id": "cohere/command-a", "access_tier": "free", "billing": "free",
         "pricing": {"input": 0, "output": 0}})[0])
    ok("free billing coef0", free_classify(
        {"id": "am/x", "billing": {"coefficient": {"input": 0, "output": 0}}})[0])
    ok("paid pricing not free", not free_classify(
        {"id": "x/y", "pricing": {"prompt": "0.1", "completion": "0.2"}})[0])
    return cases
