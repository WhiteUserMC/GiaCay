#!/usr/bin/env python3
"""mfcheck — unified CLI for model-fake-check (CubePath).

One entrypoint over the older scattered scripts:
  providers   list API providers found in /root/.*_env (names only, no keys)
  ref         reference tokenizer families + provider tiers (reference_db)
  guess       verdict from a slope vector (model_guess)
  regrade     re-grade raw result JSON offline with the fixed grader
  check       live check ONE provider/model, light by default, hard budget
  export-config  write providers.generated.json (no keys) for old scripts
  selftest    offline tests, no API calls

Safety rules baked in:
- Keys are read from env files on this machine at call time, never printed,
  never written to results/logs.
- check stops on 401/403/429 (no retry burn), retries 502/503 once.
- Default check mode is `slope` (6 tiny calls). Full capability runs stay
  in gpt_check_v2.py / deepseek_check_v2.py with an explicit budget.
- api-scout is NOT touched by this tool.
"""
import argparse, glob, json, os, random, re, ssl, sys, time
import urllib.request, urllib.error
from urllib.parse import urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model_guess import guess, slope_from_result, UNITS, FAMILIES  # noqa: E402
from gpt_check_v2 import grade, gen_problems, linregress, read_env  # noqa: E402
import numprint  # noqa: E402
import antifake  # noqa: E402

UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
PROXY = "http://127.0.0.1:1056"
# Canonical slope units — MUST match gpt_check_v2/deepseek_check_v2.
# (inventory_probe.py used different digits/code strings; its 2-point
# slopes for those two units are provenance-flagged in reference_db.)
SLOPE_UNITS = {"strawberry": " strawberry", "viet": " TiếngViệt",
               "emoji": " 🍓🍓", "digits": " 123456789",
               "code": " def f(x):return x+1;"}

# Known providers: base/model/api/proxy/ua/insecure/extra payload.
# Env files with *_BASE_URL / *_MODEL override base/model at runtime.
KNOWN = {
    "megaseek":      dict(base="https://api.megaseek.dev/v1", model="deepseek-v4.1-flash"),
    "hms":           dict(base="https://100milionseek.top/v1", model="deepseek-v4.1-flash-free"),
    "groq":          dict(base="https://api.groq.com/openai/v1", model="openai/gpt-oss-120b"),
    "cerebras":      dict(base="https://api.cerebras.ai/v1", model="gpt-oss-120b"),
    "vaaya":         dict(base="https://vaaya.ai/api/llm/v1", model="vaaya/free", proxy=True),
    "uno":           dict(base="https://api.unorouter.com/v1", model="free-auto"),
    "zro":           dict(base="https://zro.moonmath.ai/v1", model="deepseek-v4.1-flash"),
    "sybil":         dict(base="https://api.hub.sybil.com/v1", model="deepseek-ai/DeepSeek-V4.1-Flash-1214"),
    "yuian":         dict(base="https://api.yuianai.me/v1", model="deepseek/deepseek-v4.1-flash-1214"),
    "anymodel":      dict(base="https://anymodel.org/v1", model="gpt-6.2-sol"),
    "xkiro":         dict(base="https://api.xkiro.com/v1", model="qwen/qwen3.8-omni-flash:free"),
    "salgrouter":    dict(base="https://api.ai.salgr.top/v1", model="deepseek-4.1-flash-1214-uncensored"),
    "outport":       dict(base="https://outport.site/v1", model="deepseek/deepseek-v4.1-flash-1214-free", proxy=True),
    "swiftrelay":    dict(base="https://swiftrelay.bond/v1", model="gpt-6.3-astra", api="responses"),
    "keyruo1":       dict(base="https://keyruo.com/v1", model="gpt-6.1-sol", api="responses", ua="codex_cli_rs/0.151.0", extra={"instructions": "You are Codex, a coding agent.", "tools": [], "tool_choice": "auto", "parallel_tool_calls": True, "store": False, "stream": False}),
    "keyruo2":       dict(base="https://keyruo.com/v1", model="gpt-6.1-sol", api="responses", ua="codex_cli_rs/0.151.0", extra={"instructions": "You are Codex, a coding agent.", "tools": [], "tool_choice": "auto", "parallel_tool_calls": True, "store": False, "stream": False}),
    "adaption":      dict(base="https://api.prod.adaptionlabs.ai/api/v1", model="deepseek-v4.1-flash-1017"),
    "bluesminds":    dict(base="https://api.bluesminds.com/v1", model="nvidia/nemotron-3.5-lightning-30b-a3b",
                          extra={"reasoning_effort": "none"}),
    "turborouter":   dict(base="https://turborouter.us.ci/v1", model="gpt-6-luna",
                          extra={"reasoning_effort": "low"}),
    "hollowapi":     dict(base="https://hollowapi.cv/v1", model="gpt-6.1-sol"),
    "aethercomputee": dict(base="https://api.aethercomputee.com/v1", model="deepseek-v4.1-flash"),
    "omniai":        dict(base="https://sub.omniai.cc/v1", model="gpt-6.3-astra", api="responses", proxy=True),
    "chatflowsai":   dict(base="https://ai.chatflowsai.com/v1", model="gpt-6.3-astra"),
    "agentrouter":   dict(base="https://agentrouter.org/v1", model="deepseek-v4.1-flash",
                          ua="claude-cli/2.0.0 (external, cli)"),
    "c2a":           dict(model="claude-sonnet-5-6-high", insecure=True),
    "gemini":        dict(base="https://generativelanguage.googleapis.com/v1beta/openai",
                          model="gemini-flash-latest", proxy=True, note="official, region-gated"),
    "lotus":         dict(model=None),
    "hexgateway":    dict(model=None),
    "xingchi":       dict(model=None),
    "fluxstore": dict(base="https://api.kv-ai.xyz/v1", model="gpt-6-luna", proxy=True),
    "mistral": dict(base="https://api.mistral.ai/v1", model="mistral-medium-latest", proxy=True),
    "asterport": dict(base="https://asterport.vercel.app/v1", model="deepseek-v4.1-flash", extra={"tools": [{'type': 'function', 'function': {'name': 'read_file', 'description': 'Read a file', 'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}}, 'required': ['path']}}}], "tool_choice": "none"}),
}
# Env files that are not OpenAI-compatible API providers.
NON_PROVIDER = {"deal_proxy", "ghostproxy", "muse_mail", "opencode_runner", "cf"}


def env_files():
    out = {}
    for path in sorted(glob.glob("/root/.*_env")):
        name = os.path.basename(path)[1:-4]  # .foo_env -> foo
        out[name] = path
    return out


def env_var_names(path):
    names = []
    try:
        for line in open(path, errors="replace"):
            m = re.match(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=", line.strip())
            if m:
                names.append(m.group(1))
    except OSError:
        pass
    return names


def provider_cfg(name):
    """Resolve one provider config. Key value is NOT included."""
    path = env_files().get(name)
    if not path:
        return None
    names = env_var_names(path)
    key_var = next((n for n in names if n.endswith("_API_KEY") or n.endswith("_API_TOKEN")), None)
    cfg = dict(KNOWN.get(name, {}))
    # base/model from env file when present (not secret values)
    for suffix, field in (("_BASE_URL", "base"), ("_MODEL", "model")):
        var = next((n for n in names if n.endswith(suffix)), None)
        if var:
            val = read_env(path, var)
            if val:
                cfg[field] = val
    tier = None
    try:
        db = json.load(open(os.path.join(HERE, "reference_db.json")))
        for p in db.get("providers", []):
            if p.get("name") == name or (name == "c2a" and p.get("name") == "c2a-claude"):
                tier = p.get("tier")
    except Exception:
        pass
    key_present = bool(key_var and read_env(path, key_var))
    return {"name": name, "env_file": path, "env_key": key_var,
            "key_present": key_present, "base": cfg.get("base"),
            "model": cfg.get("model"), "api": cfg.get("api", "chat"),
            "proxy": PROXY if cfg.get("proxy") else None,
            "ua": cfg.get("ua"), "insecure": bool(cfg.get("insecure")),
            "extra": cfg.get("extra") or {}, "tier": tier,
            "note": cfg.get("note")}


def all_providers():
    rows = []
    for name in sorted(env_files()):
        if name in NON_PROVIDER:
            rows.append({"name": name, "kind": "non-provider env"})
            continue
        cfg = provider_cfg(name)
        cfg["kind"] = "provider" if cfg["env_key"] else "unknown env"
        rows.append(cfg)
    return rows


# ---------------- subcommands: providers / ref / guess ----------------

def cmd_providers(a):
    rows = all_providers()
    provs = [r for r in rows if r["kind"] == "provider"]
    if a.json:
        print(json.dumps(rows, ensure_ascii=False, indent=1))
        return
    print(f"{'provider':16s} {'key':4s} {'tier':14s} {'host':34s} default model")
    for r in provs:
        host = urlparse(r["base"]).netloc if r["base"] else "(no base known)"
        print(f"{r['name']:16s} {'yes' if r['key_present'] else 'NO':4s} "
              f"{str(r['tier'] or '-'):14s} {host:34s} {r['model'] or '-'}")
    others = [r["name"] for r in rows if r["kind"] != "provider"]
    print(f"\n{len(provs)} API providers, "
          f"{sum(1 for r in provs if r['key_present'])} with key present")
    print("non-provider envs:", ", ".join(others))


def cmd_ref(a):
    db = json.load(open(os.path.join(HERE, "reference_db.json")))
    if a.json:
        print(json.dumps(db, ensure_ascii=False, indent=1))
        return
    print("Tokenizer families (slope strawberry/viet/emoji/digits/code):")
    for name, slope in FAMILIES.items():
        print(f"  {name:16s} {slope}")
    print("\nProviders in DB:")
    for p in db.get("providers", []):
        print(f"  {p['name']:16s} tier={p.get('tier','-'):14s} "
              f"model={p.get('team_model') or '-'} score={p.get('score') or '-'}")
    print("\nupdated:", db.get("updated"))


def cmd_guess(a):
    slope = [None if x.strip().lower() == "none" else float(x)
             for x in a.slope.split(",")]
    print(json.dumps(guess(slope, a.claimed, a.hidden, a.score,
                           a.route_switch), ensure_ascii=False, indent=1))


# ---------------- regrade raw JSON offline ----------------

def result_nodes(obj, parent_model=None, path=""):
    """Yield (label, node, claimed_model) for every dict with a tests dict."""
    if isinstance(obj, dict):
        model = obj.get("model") or obj.get("model_label") or parent_model
        if isinstance(obj.get("tests"), dict) and obj["tests"]:
            yield path or obj.get("provider") or "result", obj, model
        for k, v in obj.items():
            if k == "tests":
                continue
            yield from result_nodes(v, model, f"{path}/{k}" if path else k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from result_nodes(v, parent_model, f"{path}[{i}]")


def regrade_file(path):
    data = json.load(open(path))
    out = []
    for label, node, claimed in result_nodes(data):
        tests = node["tests"]
        changed, graded, passed = [], 0, 0
        for name, t in tests.items():
            if not isinstance(t, dict) or t.get("expect") is None:
                continue
            if t.get("status") not in (200, None):
                continue
            new = grade(t.get("text") or "", str(t["expect"]))
            graded += 1
            passed += bool(new)
            if t.get("pass") is not None and bool(t["pass"]) != new:
                changed.append({"test": name, "old": t["pass"], "new": new,
                                "expect": str(t["expect"])[:60]})
        slope = slope_from_result(node)
        if not claimed and node.get("provider"):
            cfg = provider_cfg(node["provider"])
            claimed = cfg["model"] if cfg else None
        g = None
        if slope:
            g = guess(slope, claimed, node.get("hidden_system_tokens"),
                      f"{passed}/{graded}" if graded else node.get("score"))
        out.append({"file": os.path.basename(path), "node": label,
                    "claimed": claimed, "old_score": node.get("score"),
                    "regraded": f"{passed}/{graded}" if graded else None,
                    "changed": changed, "slope": slope,
                    "verdict": g["verdict"] if g else None,
                    "family": g["guessed_family"] if g else None,
                    "confidence": g["confidence"] if g else None})
    return out


def cmd_regrade(a):
    files = a.files or sorted(
        f for f in glob.glob(os.path.join(HERE, "*.json"))
        if not re.search(r"(reference_db|providers|inventory|family-probe|"
                         r"turborouter-models|turborouter-ping|fingerprint)",
                         os.path.basename(f)))
    rows = []
    for f in files:
        try:
            rows += regrade_file(f)
        except Exception as e:
            print(f"SKIP {os.path.basename(f)}: {type(e).__name__} {e}")
    if a.json:
        print(json.dumps(rows, ensure_ascii=False, indent=1))
        return
    total_changed = 0
    for r in rows:
        total_changed += len(r["changed"])
        print(f"{r['file']:42s} {str(r['node'])[:28]:28s} "
              f"old={r['old_score']} regraded={r['regraded']} "
              f"changed={len(r['changed'])} family={r['family']} "
              f"conf={r['confidence']} {r['verdict'] or ''}")
        for c in r["changed"]:
            print(f"    {c['test']}: {c['old']} -> {c['new']} (expect {c['expect']})")
    print(f"\n{len(rows)} result nodes, {total_changed} grade changes "
          f"under the fixed grader")


# ---------------- live check (light, budgeted) ----------------

class Client:
    def __init__(self, cfg, model, budget, pace):
        self.cfg, self.model = cfg, model
        self.budget, self.pace = budget, pace
        self.key = read_env(cfg["env_file"], cfg["env_key"]) if cfg["env_key"] else None
        self.spent = 0
        self.calls = 0
        self.last = 0.0
        self.stopped = None
        self.consecutive_5xx = 0

    def _open(self, url, payload=None, timeout=60):
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(
            url, data=data, method="POST" if data else "GET",
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer " + (self.key or ""),
                     "User-Agent": self.cfg.get("ua") or UA})
        handlers = []
        if self.cfg.get("proxy"):
            handlers.append(urllib.request.ProxyHandler(
                {"http": self.cfg["proxy"], "https": self.cfg["proxy"]}))
        if self.cfg.get("insecure"):
            handlers.append(urllib.request.HTTPSHandler(
                context=ssl._create_unverified_context()))
        opener = urllib.request.build_opener(*handlers)
        wait = self.pace - (time.time() - self.last)
        if wait > 0:
            time.sleep(wait)
        t0 = time.time()
        try:
            with opener.open(req, timeout=timeout) as r:
                body = r.read().decode("utf-8", "replace")
                return r.status, json.loads(body) if body else {}, time.time() - t0
        except urllib.error.HTTPError as e:
            return e.code, {"error_raw": e.read().decode(errors="replace")[:300]}, time.time() - t0
        except Exception as e:
            return 0, {"error_raw": f"{type(e).__name__}: {e}"[:200]}, time.time() - t0
        finally:
            self.last = time.time()

    def catalog(self):
        st, body, dt = self._open(self.cfg["base"].rstrip("/") + "/models")
        ids = []
        if st == 200:
            for m in body.get("data") or []:
                ids.append(m.get("id") if isinstance(m, dict) else str(m))
        return {"status": st, "count": len(ids), "dt": round(dt, 2),
                "model_in_catalog": self.model in ids if ids else None,
                "error": body.get("error_raw") if st != 200 else None}

    def catalog_raw(self):
        """Full catalog entries (pricing fields kept for free-model
        classification). No chat call, catalog only."""
        st, body, dt = self._open(self.cfg["base"].rstrip("/") + "/models")
        entries = []
        if st == 200:
            for m in body.get("data") or []:
                entries.append(m if isinstance(m, dict) else {"id": str(m)})
        return {"status": st, "dt": round(dt, 2), "entries": entries,
                "error": body.get("error_raw") if st != 200 else None}

    def chat(self, prompt, max_tok=16, est_prompt=50, text_cap=500,
             tools=None, tool_choice=None, temperature=0):
        """One call. Budget is checked BEFORE the call using a rough
        prompt estimate + max_tok, so a run cannot silently blow past it.
        401/403/429 stop the whole check (no retry burn)."""
        if self.stopped:
            return {"status": -2, "error": f"stopped: {self.stopped}",
                    "text": "", "prompt_tokens": None, "completion_tokens": None,
                    "dt": None, "resp_model": None, "tool_calls": None}
        if self.spent + est_prompt + max_tok > self.budget:
            self.stopped = "budget"
            return {"status": -1, "error": "budget_exceeded", "text": "",
                    "prompt_tokens": None, "completion_tokens": None,
                    "dt": None, "resp_model": None, "tool_calls": None}
        base = self.cfg["base"].rstrip("/")
        if self.cfg.get("api") == "responses":
            payload = {"model": self.model, "input": prompt,
                       "max_output_tokens": max_tok, "temperature": 0}
            payload.update(self.cfg.get("extra") or {})
            url = base + "/responses"
        else:
            payload = {"model": self.model, "max_tokens": max_tok,
                       "temperature": temperature,
                       "messages": [{"role": "user", "content": prompt}]}
            payload.update(self.cfg.get("extra") or {})
            if tools is not None:
                payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice
            url = base + "/chat/completions"
        st, body, dt = self._open(url, payload)
        if st in (502, 503, 0):  # one retry only, never on 429/401/403
            time.sleep(max(self.pace, 3))
            st, body, dt = self._open(url, payload)
        self.calls += 1
        text, usage, tool_calls = "", {}, None
        if st == 200:
            usage = body.get("usage") or {}
            if self.cfg.get("api") == "responses":
                text = body.get("output_text") or ""
                for item in body.get("output") or []:
                    for c in item.get("content") or []:
                        text += c.get("text") or ""
            else:
                msg = ((body.get("choices") or [{}])[0].get("message") or {})
                text = msg.get("content") or msg.get("reasoning_content") or ""
                if isinstance(text, list):
                    text = "".join((part.get("text") or part.get("content") or "") if isinstance(part, dict) else str(part) for part in text)
                tool_calls = msg.get("tool_calls")
        ptok = usage.get("input_tokens") or usage.get("prompt_tokens")
        ctok = usage.get("output_tokens") or usage.get("completion_tokens")
        self.spent += (ptok or est_prompt) + (ctok or 0)
        if st in (401, 403, 429):
            self.stopped = f"http_{st}"
        if st in (502, 503, 0):
            self.consecutive_5xx += 1
            if self.consecutive_5xx >= 3 and not self.stopped:
                self.stopped = f"http_{st}_x3"
        elif st == 200:
            self.consecutive_5xx = 0
        return {"status": st, "dt": round(dt, 2), "text": text.strip()[:text_cap],
                "prompt_tokens": ptok, "completion_tokens": ctok,
                "resp_model": body.get("model"), "tool_calls": tool_calls,
                "error": body.get("error_raw") if st != 200 else None}


def cmd_check(a):
    if a.seed is None:
        a.seed = random.randrange(1, 1000000)
    cfg = provider_cfg(a.provider)
    if not cfg:
        sys.exit(f"unknown provider {a.provider} (see: mfcheck.py providers)")
    model = a.model or cfg["model"]
    if not model:
        sys.exit(f"no default model for {a.provider}, pass --model")
    if not cfg["base"]:
        sys.exit(f"no base URL known for {a.provider}")
    plan = {"ping": "catalog + 1 chat call",
            "slope": "catalog + 6 slope calls (base + 5 units x40)",
            "standard": "catalog + 16 slope calls (4 points/unit) + 3 capability",
            "deep": "catalog + core/extended/camo slope + 4 route repeats "
                    "+ 8 real-use capability + composite verdict"}[a.mode]
    print(f"provider={a.provider} model={model} mode={a.mode} "
          f"budget={a.budget} pace={a.pace}s plan: {plan}")
    if a.dry_run:
        print("dry-run: no calls made")
        return
    if not cfg["key_present"]:
        sys.exit(f"no key present for {a.provider} in {cfg['env_file']}")
    if a.mode == "deep":
        return cmd_check_deep(a, cfg, model)
    c = Client(cfg, model, a.budget, a.pace)
    out = {"provider": a.provider, "model": model, "mode": a.mode,
           "budget": a.budget, "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    out["catalog"] = c.catalog()
    print(f"catalog status={out['catalog']['status']} "
          f"count={out['catalog']['count']} in_catalog={out['catalog']['model_in_catalog']}")
    if out["catalog"]["status"] in (401, 403, 429):
        out["stopped"] = f"catalog_http_{out['catalog']['status']}"
        return finish_check(out, c, a)

    if a.mode == "ping":
        r = c.chat("Reply with exactly: OK", max_tok=16, est_prompt=30)
        out["ping"] = r
        print(f"ping status={r['status']} ptok={r['prompt_tokens']} "
              f"resp_model={r['resp_model']} text={r['text'][:40]!r}")
        return finish_check(out, c, a)

    points = (0, 40) if a.mode == "slope" else (0, 10, 20, 40)
    base_r = c.chat("Reply with exactly: OK\n", max_tok=16, est_prompt=60)
    tests = {"slope_base": base_r}
    slopes, intercepts = {}, []
    for uname, unit in SLOPE_UNITS.items():
        xs, ys = [], []
        if base_r["prompt_tokens"]:
            xs.append(0); ys.append(base_r["prompt_tokens"])
        for n in points[1:]:
            r = c.chat("Reply with exactly: OK\n" + unit * n,
                       max_tok=16, est_prompt=60 + 12 * n)
            tests[f"slope_{uname}_{n}"] = r
            if r["prompt_tokens"]:
                xs.append(n); ys.append(r["prompt_tokens"])
            if c.stopped:
                break
        if len(xs) >= 2:
            slope, intercept, r2 = linregress(xs, ys)
            slopes[uname] = {"slope": round(slope, 3),
                             "intercept": round(intercept, 1),
                             "r2": round(r2, 4), "points": dict(zip(xs, ys))}
            intercepts.append(intercept)
        if c.stopped:
            break
    out["tests"] = tests
    out["tokenizer"] = slopes
    slope_vec = [slopes[u]["slope"] if u in slopes else None for u in UNITS]
    hidden = None
    if intercepts:
        med = sorted(intercepts)[len(intercepts) // 2]
        hidden = max(0, round(med - 8))  # chat template ~6-10 tok, approx
        spread = round(max(intercepts) - min(intercepts), 1)
        out["intercept_median"] = med
        out["intercept_spread"] = spread
        out["route_switch_suspect"] = spread > 40
    out["slope"] = slope_vec
    out["hidden_tokens"] = hidden

    score = None
    if a.mode == "standard" and not c.stopped:
        probs = [p for p in gen_problems(a.seed)
                 if p[0] in ("math_mod", "logic", "letters")]
        graded = passed = 0
        for name, prompt, expect in probs:
            r = c.chat(prompt, max_tok=800, est_prompt=120)
            r["expect"] = expect
            r["pass"] = grade(r["text"], expect) if r["status"] == 200 else None
            out["tests"][name] = r
            if r["pass"] is not None:
                graded += 1; passed += bool(r["pass"])
            print(f"{name} status={r['status']} pass={r['pass']}")
        score = f"{passed}/{graded}" if graded else None
        out["score"] = score

    g = guess(slope_vec, model, hidden, score,
              route_switch=bool(out.get("route_switch_suspect")))
    out["guess"] = g
    print(f"slope={slope_vec} hidden~{hidden} score={score}")
    print(f"family={g['guessed_family']} conf={g['confidence']} "
          f"verdict={g['verdict']}")
    print("use:", g["use"])
    return finish_check(out, c, a)


def finish_check(out, client, a):
    out["tokens_spent"] = client.spent
    out["calls"] = client.calls
    out["stopped"] = out.get("stopped") or client.stopped
    print(f"calls={client.calls} tokens_spent~{client.spent} "
          f"stopped={out['stopped']}")
    if a.out:
        path = a.out
    else:
        os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
        path = os.path.join(HERE, "results",
                            f"mfcheck-{out['provider']}-{int(time.time())}.json")
    with open(path, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    os.chmod(path, 0o600)
    print("saved", path)


def cmd_export_config(a):
    rows = []
    for r in all_providers():
        if r["kind"] != "provider" or not r["base"] or not r["env_key"]:
            continue
        row = {"name": r["name"], "env_file": r["env_file"],
               "env_key": r["env_key"], "base": r["base"], "api": r["api"]}
        if r["model"]:
            row["model"] = r["model"]
        if r["proxy"]:
            row["proxy"] = r["proxy"]
        if r["ua"]:
            row["ua"] = r["ua"]
        if r["insecure"]:
            row["insecure"] = True
        rows.append(row)
    path = a.out or os.path.join(HERE, "providers.generated.json")
    with open(path, "w") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print(f"wrote {len(rows)} providers (no keys) to {path}")


# ---------------- numprint: random-number fingerprint, local ----------------

def cmd_numprint_collect(a):
    cfg = provider_cfg(a.provider)
    if not cfg:
        sys.exit(f"unknown provider {a.provider}")
    model = a.model or cfg["model"]
    if not model or not cfg["base"]:
        sys.exit("need --model and a known base URL")
    est = a.samples * (250 + a.numbers * 9)  # reasoning models burn more
    print(f"provider={a.provider} model={model} samples={a.samples} "
          f"numbers/sample={a.numbers} est_tokens~{est} budget={a.budget}")
    print("key stays on CubePath, analysis is local, nothing sent to ikale/web")
    if a.dry_run:
        print("dry-run: no calls made")
        return
    if est > a.budget:
        sys.exit(f"estimate {est} > budget {a.budget}, raise --budget or fewer samples")
    if not cfg["key_present"]:
        sys.exit(f"no key present for {a.provider}")
    import random as _random
    rng = _random.Random(a.seed)
    langs = list(numprint.LANGS)
    c = Client(cfg, model, a.budget, a.pace)
    samples = []
    max_tok = 4096
    for i in range(a.samples):
        lang = a.lang if a.lang != "random" else rng.choice(langs)
        if a.reasoning_none:
            cfg.setdefault("extra", {})["reasoning_effort"] = "none"
        r = c.chat(numprint.prompt_for(lang, a.numbers), max_tok=max_tok,
                   est_prompt=250, text_cap=30000)
        nums, raw_n = numprint.parse_numbers(r["text"])
        complete = len(nums) >= int(a.numbers * 0.8)
        n_parsed = len(nums)
        nums = nums[:a.numbers]  # models often overrun the count; first N count
        if not complete:
            nums = []  # reasoning draft / truncated: not a fingerprint
        samples.append({"i": i + 1, "lang": lang, "status": r["status"],
                        "dt": r.get("dt"), "resp_model": r.get("resp_model"),
                        "prompt_tokens": r["prompt_tokens"],
                        "completion_tokens": r["completion_tokens"],
                        "n_raw": raw_n, "n_parsed": n_parsed, "n_valid": len(nums),
                        "complete": complete,
                        "numbers": nums, "text": r["text"],
                        "error": r["error"]})
        print(f"sample {i+1} lang={lang} status={r['status']} "
              f"valid={len(nums)}/{a.numbers} complete={complete} ptok={r['prompt_tokens']} "
              f"ctok={r['completion_tokens']}")
        if c.stopped:
            print("stopped:", c.stopped)
            break
    out = {"kind": "numprint", "provider": a.provider, "model": model,
           "numbers_per_sample": a.numbers, "seed": a.seed,
           "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "samples": samples,
           "tokens_spent": c.spent, "calls": c.calls, "stopped": c.stopped}
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    path = a.out or os.path.join(
        HERE, "results", f"numprint-{a.provider}-{int(time.time())}.json")
    with open(path, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    os.chmod(path, 0o600)
    print(f"calls={c.calls} tokens_spent~{c.spent} saved {path}")


def _update_db(key, value):
    db_path = os.path.join(HERE, "reference_db.json")
    db = json.load(open(db_path))
    bak = db_path + ".bak-" + time.strftime("%Y%m%d-%H%M%S")
    with open(bak, "w") as f:
        json.dump(db, f, ensure_ascii=False, indent=1)
    os.chmod(bak, 0o600)
    db[key] = value
    db["updated"] = time.strftime("%Y-%m-%d %H:%M %z") + f" {key} majority update"
    with open(db_path, "w") as f:
        json.dump(db, f, ensure_ascii=False, indent=1)
    print(f"reference_db updated [{key}], backup {os.path.basename(bak)}")



def cmd_dubias(a):
    """Score collected numprint samples against the Dubias reference bank (MIT)."""
    try:
        import lmfpd
    except ImportError:
        sys.exit("missing lmfpd: pip install lmfpd")
    bank = a.bank or next((d for d in (os.path.join(HERE, "dubias"),
        os.path.join(HERE, "..", "data", "dubias")) if os.path.isdir(d)), None)
    if not bank:
        sys.exit("no Dubias bank: run tools/fetch_dubias.py first")
    det = lmfpd.load(source=bank + os.sep)
    for path in a.files:
        d = json.load(open(path))
        outs = [lmfpd.Output(text=smp.get("text") or "", expected_count=300)
                for smp in d.get("samples", []) if smp.get("text")][:3]
        if not outs:
            print(path, "no sample text"); continue
        r = det.analyze(outs)
        top = r["results"][:5]
        prob = (top[0]["probability"] or 0) if top else 0
        verdict = r["prediction"] if prob >= 0.75 else "UNKNOWN"
        print(f"{d.get('provider')}/{d.get('model')} -> {verdict} "
              f"({prob:.1%}) top: " + ", ".join(
              f"{x['model']} {(x['probability'] or 0):.1%}" for x in top))


def cmd_dubias_update(a):
    """Auto-update the Dubias bank from Ikaleio/dubias (MIT), hash-checked."""
    import subprocess
    bank = a.bank or os.path.join(HERE, "dubias")
    script = os.path.join(HERE, "fetch_dubias.py")
    if not os.path.exists(script):
        script = os.path.join(HERE, "..", "tools", "fetch_dubias.py")
    subprocess.run([sys.executable, script, bank], check=True)


def cmd_tokenizer(a):
    """Tokenizer probe vs Dubias tokenizer_bank: 62 classes, 72 probe texts."""
    cfg = provider_cfg(a.provider)
    if not cfg or not cfg["key_present"]:
        sys.exit(f"unknown provider or no key: {a.provider}")
    model = a.model or cfg["model"]
    bank_path = next((os.path.join(d, "tokenizer_bank.json") for d in
        (os.path.join(HERE, "dubias"), os.path.join(HERE, "..", "data", "dubias"))
        if os.path.exists(os.path.join(d, "tokenizer_bank.json"))), None)
    if not bank_path:
        sys.exit("no tokenizer_bank.json: run dubias-update first")
    bank = json.load(open(bank_path))
    probes = bank["probes"][:a.probes]
    wrap = bank["wrapper"]
    c = Client(cfg, model, a.budget, a.pace)
    observed = []
    for pr in probes:
        r = c.chat(wrap["prefix"] + pr["text"] + wrap["suffix"],
                   max_tok=16, est_prompt=80, text_cap=200)
        observed.append(r["prompt_tokens"])
        print(pr["id"], "ptok", r["prompt_tokens"], "status", r["status"])
    scored = []
    for cls in bank["classes"]:
        counts = cls["counts"][:len(probes)]
        diffs = [o - n for o, n in zip(observed, counts) if o]
        if len(diffs) < 6:
            continue
        intercept = sorted(diffs)[len(diffs) // 2]
        resid = sum(abs(d - intercept) for d in diffs) / len(diffs)
        scored.append((resid, cls["id"], intercept))
    for resid, cid, intercept in sorted(scored)[:5]:
        print(f"class {cid} mean|resid| {resid:.2f} intercept {intercept}")

def cmd_numprint_analyze(a):
    files = a.files or sorted(glob.glob(os.path.join(HERE, "results", "numprint-*.json")))
    if not files:
        sys.exit("no numprint result files, collect first")
    providers = numprint.load_samples(files)
    if a.by == "provider":
        merged = {}
        for label, nums in providers.items():
            merged.setdefault(label.split("/")[0], []).extend(nums)
        providers = merged
    res = numprint.cluster(providers, threshold=a.threshold)
    if a.json:
        print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    else:
        print("clusters:", res["clusters"], "threshold", res["threshold"])
        print("majority:", res["majority"] or "(none, plurality "
              + str(res["plurality"]) + ")")
        for name, v in sorted(res["verdicts"].items()):
            f = v["features"]
            print(f"{name:34s} {v['verdict']:24s} n={f['n']} mean={f.get('mean')} "
                  f"sd={f.get('sd')} ent_bin={f.get('entropy_binned_bits')} "
                  f"round10={f.get('round10_pct')}% fav={f.get('favourites')} "
                  f"dist_maj={v['dist_to_majority']} ks={v.get('ks_to_majority')} "
                  f"evidence={v.get('evidence_level')}")
    if a.update_db:
        _update_db("numprint_clusters", {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "files": [os.path.basename(f) for f in files],
            "clusters": res["clusters"], "majority": res["majority"],
            "is_majority": res["is_majority"], "threshold": res["threshold"],
            "centroid": res["centroid"],
            "verdicts": {k: v["verdict"] for k, v in res["verdicts"].items()}})


def cmd_cluster_slope(a):
    db = json.load(open(os.path.join(HERE, "reference_db.json")))
    out = numprint.slope_majority(db)
    if a.json:
        print(json.dumps(out, ensure_ascii=False, indent=1))
    else:
        for fam, g in out.items():
            print(f"{fam}: majority={g['majority'] or '(none)'} "
                  f"plurality={g['plurality']} centroid={g['centroid_slope']}")
            for n, v in g["verdicts"].items():
                print(f"  {n:16s} {v['verdict']:24s} slope={v['slope']}")
    if a.update_db:
        _update_db("majority_slope_clusters", out)



def build_report(db, target_providers=5):
    """Group measured slopes by claimed family, name the majority
    cluster, count distinct providers in it, and list what reference
    data is still missing. Pure/offline so selftest can cover it."""
    clusters = numprint.slope_majority(db, include_unknown=True)
    families = {}
    for fam, g in sorted(clusters.items()):
        group = g["majority"] or g["plurality"]
        providers = sorted({n.split("/")[0] for n in group})
        outliers = sorted(n for n, v in g["verdicts"].items()
                          if v["verdict"] == "OUTLIER-SUSPECT")
        thin = sorted(n for n, v in g["verdicts"].items()
                      if v["verdict"] == "UNKNOWN-INSUFFICIENT")
        families[fam] = {
            "records": len(g["providers"]),
            "centroid_slope": g["centroid_slope"],
            "is_majority": g["is_majority"],
            "group": group,
            "group_providers": providers,
            "group_provider_count": len(providers),
            "missing_providers": max(0, target_providers - len(providers)),
            "enough_reference": bool(len(providers) >= target_providers
                                     and len(group) >= target_providers),
            "outliers": outliers,
            "thin": thin,
        }
    invalid = []
    for r in db.get("model_records", []):
        slope = r.get("slope") or []
        if sum(1 for v in slope if v is not None) < 3:
            invalid.append(f"{r.get('provider')}/{r.get('model')}")
    return {"target_providers": target_providers,
            "total_records": len(db.get("model_records", [])),
            "families": families,
            "invalid_records": sorted(invalid)}


def cmd_report(a):
    db = json.load(open(os.path.join(HERE, "reference_db.json")))
    rep = build_report(db, target_providers=a.target)
    if a.json:
        print(json.dumps(rep, ensure_ascii=False, indent=1))
        return
    print(f"tong ban ghi {rep['total_records']}")
    for fam, f in rep["families"].items():
        status = "du moc" if f["enough_reference"] else "thieu moc"
        print(f"{fam}: {status}, nhom giong nhau "
              f"{f['group_provider_count']} hang "
              f"({', '.join(f['group_providers']) or 'chua co'}), "
              f"can them {f['missing_providers']} hang, "
              f"dau van tay nhom {f['centroid_slope']}")
        if f["outliers"]:
            print(f"  lech nhom: {', '.join(f['outliers'])}")
        if f["thin"]:
            print(f"  do chua du: {', '.join(f['thin'])}")
    if rep["invalid_records"]:
        print("ban ghi chua co dau van tay dung duoc:")
        for name in rep["invalid_records"]:
            print(f"  {name}")



# ---------------- deep anti-fake check + free inventory ----------------

def upsert_model_record(record):
    """One record per provider/model in reference_db.model_records."""
    db_path = os.path.join(HERE, "reference_db.json")
    db = json.load(open(db_path))
    existing = next((r for r in db.get("model_records", [])
                     if r.get("provider") == record["provider"]
                     and r.get("model") == record["model"]), None)
    new_slope = record.get("slope") or []
    if (existing and any(v is not None for v in (existing.get("slope") or []))
            and not any(v is not None for v in new_slope)):
        existing = dict(existing)
        existing["last_attempt"] = {
            "date": record.get("date"),
            "guess_verdict": record.get("guess_verdict"),
            "composite_verdict": record.get("composite_verdict"),
            "capability": record.get("capability"),
            "note": "do lai that bai, giu slope cu"}
        record = existing
    recs = [r for r in db.get("model_records", [])
            if not (r.get("provider") == record["provider"]
                    and r.get("model") == record["model"])]
    recs.append(record)
    db["model_records"] = sorted(recs, key=lambda r: (r["provider"], r["model"]))
    bak = db_path + ".bak-" + time.strftime("%Y%m%d-%H%M%S")
    with open(bak, "w") as f:
        json.dump(db, f, ensure_ascii=False, indent=1)
    os.chmod(bak, 0o600)
    with open(db_path, "w") as f:
        json.dump(db, f, ensure_ascii=False, indent=1)
    os.chmod(db_path, 0o640)


def _slope_block(c, units, n, camo_seed=None):
    """2-point slope per unit. camo_seed set -> camouflaged prompts
    (template rotates per unit, base call per template)."""
    tests, slopes, intercepts = {}, {}, []
    if camo_seed is None:
        base_r = c.chat("Reply with exactly: OK\n", max_tok=16, est_prompt=80)
        tests["base"] = base_r
        for uname, unit in units.items():
            r = c.chat("Reply with exactly: OK\n" + unit * n,
                       max_tok=16, est_prompt=80 + 14 * n)
            tests[uname] = r
            slopes[uname] = antifake.slope_2pt(
                base_r["prompt_tokens"], r["prompt_tokens"], n)
            if c.stopped:
                break
        if base_r["prompt_tokens"]:
            intercepts.append(base_r["prompt_tokens"])
    else:
        for idx, (uname, unit) in enumerate(units.items()):
            tname, base_prompt = antifake.camo_prompt(idx, "", 0, camo_seed)
            _, full_prompt = antifake.camo_prompt(idx, unit, n, camo_seed)
            base_r = c.chat(base_prompt, max_tok=16, est_prompt=220)
            r = c.chat(full_prompt, max_tok=16, est_prompt=220 + 14 * n)
            tests[f"{uname}_base"] = base_r
            tests[uname] = r
            tests[uname]["template"] = tname
            slopes[uname] = antifake.slope_2pt(
                base_r["prompt_tokens"], r["prompt_tokens"], n)
            if c.stopped:
                break
    return tests, slopes, intercepts


def cmd_check_deep(a, cfg, model):
    """Anti-fake deep check: core slope + extended units + camouflaged
    probe + route repeats + real-use capability + composite verdict.
    Budget is a hard cap checked before every call."""
    c = Client(cfg, model, a.budget, a.pace)
    out = {"provider": a.provider, "model": model, "mode": "deep",
           "budget": a.budget, "seed": a.seed,
           "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    out["catalog"] = c.catalog()
    print(f"catalog status={out['catalog']['status']} "
          f"count={out['catalog']['count']} in_catalog={out['catalog']['model_in_catalog']}")
    if out["catalog"]["status"] in (401, 403, 429):
        out["stopped"] = f"catalog_http_{out['catalog']['status']}"
        return finish_check(out, c, a)

    tests, core, intercepts = _slope_block(c, SLOPE_UNITS, 40)
    out["tests"] = {f"slope_{k}": v for k, v in tests.items()}
    slope_vec = [core.get(u) for u in UNITS]
    hidden = None
    if intercepts:
        hidden = max(0, round(intercepts[0] - 8))
    out["slope"] = slope_vec
    out["hidden_tokens"] = hidden
    print(f"core slope={slope_vec} hidden~{hidden}")

    if not c.stopped:
        etests, ext, _ = _slope_block(c, antifake.EXT_UNITS, 30)
        out["tests"].update({f"ext_{k}": v for k, v in etests.items()})
        out["slope_extended"] = ext
        print(f"extended slope={ext}")

    camo = {}
    if not c.stopped:
        camo_units = {u: SLOPE_UNITS[u] for u in ("strawberry", "viet", "digits")}
        ctests, camo, _ = _slope_block(c, camo_units, 40, camo_seed=a.seed)
        out["tests"].update({f"camo_{k}": v for k, v in ctests.items()})
        out["slope_camo"] = camo
        out["camo_analysis"] = antifake.camo_analysis(
            {u: core.get(u) for u in camo_units}, camo)
        print(f"camo slope={camo} flag={out['camo_analysis']['flag']}")

    route_records = []
    if not c.stopped:
        route_prompt = ("In one sentence, why does a cache help a busy "
                        "API server? End with 'Answer: cache'.")
        for i in range(4):
            r = c.chat(route_prompt, max_tok=200, est_prompt=160)
            route_records.append(r)
            if c.stopped:
                break
        out["route_records"] = route_records
        out["route_analysis"] = antifake.route_analysis(route_records)
        print(f"route flag={out['route_analysis']['flag']} "
              f"resp_models={out['route_analysis'].get('resp_models')}")

    cap_results = []
    if not c.stopped:
        for task in antifake.make_capability(a.seed):
            kw = {}
            if task.get("tools"):
                kw = {"tools": task["tools"], "tool_choice": "auto"}
            r = c.chat(task["prompt"], max_tok=task["max_tok"],
                       est_prompt=900 if task["name"] == "needle_context" else 220,
                       text_cap=4000, **kw)
            passed = (antifake.grade_capability(task, r["text"],
                                                r.get("tool_calls"))
                      if r["status"] == 200 else None)
            rec = {"name": task["name"], "category": task["category"],
                   "status": r["status"], "pass": passed,
                   "text": r["text"][:600], "tool_calls": r.get("tool_calls"),
                   "resp_model": r["resp_model"],
                   "prompt_tokens": r["prompt_tokens"],
                   "completion_tokens": r["completion_tokens"],
                   "dt": r["dt"], "error": r["error"]}
            cap_results.append(rec)
            print(f"cap {task['name']} status={r['status']} pass={passed}")
            if c.stopped:
                break
        out["capability"] = cap_results
        out["capability_summary"] = antifake.capability_summary(cap_results)
        print(f"capability {out['capability_summary']['passed']}/"
              f"{out['capability_summary']['total']}")

    g = guess(slope_vec, model, hidden, None,
              route_switch=bool(out.get("route_analysis", {}).get("flag")
                                == "ROUTE-SWITCH-SUSPECT"))
    out["guess"] = g
    # majority evidence from reference_db slope clusters
    slope_majority = False
    try:
        db = json.load(open(os.path.join(HERE, "reference_db.json")))
        sm = numprint.slope_majority(db)
        cfam = g.get("claimed_family")
        if cfam in sm and sm[cfam]["is_majority"]:
            centroid = sm[cfam]["centroid_slope"]
            diffs = [abs(x - y) for x, y in zip(slope_vec, centroid)
                     if x is not None and y is not None]
            slope_majority = bool(diffs) and max(diffs) <= 0.15
    except Exception:
        pass
    comp = antifake.composite({
        "slope_family_match": (g["guessed_family"] == g["claimed_family"]
                               if g.get("claimed_family")
                               and not str(g["claimed_family"]).endswith("_unknown")
                               else None),
        "slope_conf": g["confidence"], "slope_majority": slope_majority,
        "camo_flag": out.get("camo_analysis", {}).get("flag"),
        "route_flag": out.get("route_analysis", {}).get("flag"),
        "numprint_verdict": getattr(a, "numprint_verdict", None),
        "capability_ratio": out.get("capability_summary", {}).get("ratio"),
        "hidden_tokens": hidden,
        "claimed_has_reference": bool(g.get("claimed_family")
                                      and not str(g["claimed_family"]).endswith("_unknown")),
    })
    out["composite"] = comp
    print(f"family={g['guessed_family']} conf={g['confidence']} "
          f"guess={g['verdict']} composite={comp['verdict']} score={comp['score']}")
    finish_check(out, c, a)
    upsert_model_record({
        "provider": a.provider, "model": model,
        "date": time.strftime("%Y-%m-%d"),
        "slope": slope_vec, "slope_extended": out.get("slope_extended"),
        "slope_camo": out.get("slope_camo"),
        "camo_flag": out.get("camo_analysis", {}).get("flag"),
        "hidden_tokens": hidden,
        "route_flag": out.get("route_analysis", {}).get("flag"),
        "capability": (f"{out['capability_summary']['passed']}/"
                       f"{out['capability_summary']['total']}"
                       if out.get("capability_summary") else None),
        "capability_by_category": out.get("capability_summary", {}).get("by_category"),
        "family": g["guessed_family"], "confidence": g["confidence"],
        "guess_verdict": g["verdict"],
        "composite_verdict": comp["verdict"], "composite_score": comp["score"],
        "catalog_count": out["catalog"]["count"],
    })
    print("model_record updated in reference_db")


def cmd_inventory(a):
    """Catalog every provider (GET /models only), classify free models,
    optionally slope-check free models missing data. Paid/unknown
    models are never chatted to."""
    db = json.load(open(os.path.join(HERE, "reference_db.json")))
    known_free = set()
    for p in db.get("providers", []):
        tm = p.get("team_model") or ""
        if "free" in tm.lower():
            known_free.add(tm.split(" -> ")[0].strip())
    have_data = {(r.get("provider"), r.get("model"))
                 for r in db.get("model_records", [])}
    for p in db.get("providers", []):
        if p.get("slope") and p.get("team_model"):
            have_data.add((p["name"], p["team_model"]))
    report = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "providers": {},
              "totals": {"providers": 0, "catalog_ok": 0, "free_models": 0,
                         "unknown_models": 0, "checked": 0, "skipped_have_data": 0}}
    for row in all_providers():
        if row["kind"] != "provider":
            continue
        name = row["name"]
        report["totals"]["providers"] += 1
        entry = {"host": urlparse(row["base"]).netloc if row["base"] else None,
                 "default_model": row["model"]}
        if not row["base"]:
            entry["error"] = "no base URL known"
            report["providers"][name] = entry
            print(f"{name:16s} SKIP no base")
            continue
        if not row["key_present"]:
            entry["error"] = "no key"
            report["providers"][name] = entry
            continue
        c = Client(row, row["model"] or "-", budget=10**9, pace=a.pace)
        cat = c.catalog_raw()
        entry["catalog_status"] = cat["status"]
        entry["catalog_count"] = len(cat["entries"])
        if cat["status"] != 200:
            entry["error"] = cat["error"]
            report["providers"][name] = entry
            print(f"{name:16s} catalog {cat['status']} SKIP")
            continue
        report["totals"]["catalog_ok"] += 1
        free, unknown = [], []
        for e in cat["entries"]:
            is_free, reason = antifake.free_classify(e, known_free)
            (free if is_free else unknown).append(
                {"id": e.get("id"), "reason": reason})
        # default model known-free in db counts even if catalog silent
        free_ids = {f["id"] for f in free}
        if row["model"] in known_free and row["model"] not in free_ids:
            free.append({"id": row["model"],
                         "reason": "model mac dinh da biet free trong reference_db"})
        entry["free_models"] = free
        entry["unknown_models"] = unknown[:80]
        entry["unknown_truncated"] = max(0, len(unknown) - 80)
        report["totals"]["free_models"] += len(free)
        report["totals"]["unknown_models"] += len(unknown)
        print(f"{name:16s} catalog={len(cat['entries'])} free={len(free)} "
              f"unknown={len(unknown)}")
        if a.run and free:
            todo = [f for f in free
                    if (name, f["id"]) not in have_data
                    and not antifake.is_non_chat(f["id"])]
            entry["skipped_non_chat"] = [f["id"] for f in free
                                         if antifake.is_non_chat(f["id"])]
            report["totals"]["skipped_have_data"] += len(free) - len(todo)
            todo.sort(key=lambda f: (antifake.flagship_rank(f["id"] or ""), f["id"]))
            if len(todo) > a.max_per_provider:
                entry["cut"] = (f"chi lay {a.max_per_provider}/{len(todo)} model free "
                                "uu tien flagship, con lai de luot sau")
                todo = todo[:a.max_per_provider]
            entry["checked"] = []
            for f in todo:
                print(f"  slope {name}/{f['id']}")
                sub = argparse.Namespace(
                    provider=name, model=f["id"], mode="slope",
                    budget=a.budget_per_model, pace=a.pace, seed=a.seed,
                    out=None, dry_run=False)
                try:
                    cmd_check(sub)
                    entry["checked"].append(f["id"])
                    report["totals"]["checked"] += 1
                except SystemExit as e:
                    entry["checked"].append(f"{f['id']} ERROR {e}")
                # record slope into model_records from newest result
                try:
                    files = sorted(glob.glob(os.path.join(
                        HERE, "results", f"mfcheck-{name}-*.json")),
                        key=os.path.getmtime)
                    if files:
                        res = json.load(open(files[-1]))
                        if res.get("model") == f["id"] and res.get("slope"):
                            upsert_model_record({
                                "provider": name, "model": f["id"],
                                "date": time.strftime("%Y-%m-%d"),
                                "slope": res["slope"],
                                "hidden_tokens": res.get("hidden_tokens"),
                                "family": res.get("guess", {}).get("guessed_family"),
                                "confidence": res.get("guess", {}).get("confidence"),
                                "guess_verdict": res.get("guess", {}).get("verdict"),
                                "free_reason": f["reason"],
                                "catalog_count": entry["catalog_count"]})
                except Exception as e:
                    print(f"  record error {type(e).__name__}")
        report["providers"][name] = entry
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    path = a.out or os.path.join(
        HERE, "results", f"inventory-free-{int(time.time())}.json")
    with open(path, "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    os.chmod(path, 0o600)
    print("totals:", report["totals"])
    print("saved", path)


# ---------------- selftest (offline) ----------------

def cmd_selftest(a):
    checks = []
    def ok(name, cond):
        checks.append((name, bool(cond)))
        print(("OK  " if cond else "FAIL"), name)

    # grader regressions
    ok("grade logic conclusion", grade("A is before C. Answer: A", "A"))
    ok("grade logic wrong conclusion", not grade("A is before C. B is first.", "A"))
    ok("grade numeric conclusion", grade("guess 42, answer 43", "43")
       and not grade("guess 42, answer 43", "42"))
    ok("grade fraction equivalent", grade("18/32", "9/16"))
    ok("grade decimal rounding", grade("pH = 2.0", "2.00"))
    ok("grade arc commas", grade("[[8,0],[1,2]]", "[[8, 0], [1, 2]]"))
    # guess gates
    ok("guess exact gpt", guess([1, 4, 4, 4, 9], "gpt-6-luna", 7, "14/14")["verdict"] == "REAL-CONSISTENT")
    ok("guess thin unknown", guess([1, 4, None, None, None], "gpt-6-luna")["verdict"] == "UNKNOWN-INSUFFICIENT-DATA")
    ok("guess claude no-ref", guess([1, 4, 4, 4, 9], "claude-opus-5")["verdict"] == "UNKNOWN-NO-REFERENCE")
    ok("guess omni fake", guess([2.625, 3.9, 2.225, 2.375, 5.0], "gpt-6.3-astra", 0, "15/15")["verdict"] == "FAKE-RELABEL")
    ok("guess word-count pool", guess([1, 1, 1, 1, 3], "claude-sonnet-5-6-high", 0, "13/14")["verdict"] == "WRAPPER-POOL")
    # registry: no key material anywhere in configs
    rows = all_providers()
    blob = json.dumps(rows)
    ok("registry has providers", sum(1 for r in rows if r["kind"] == "provider") >= 25)
    ok("registry no key values", "sk-" not in blob and "Bearer" not in blob)
    # regrade known raw files
    rows_r = []
    for f in ("turborouter-gpt6-luna-42.json", "claude-sonnet56-high-43.json",
              "agentrouter-deepseek-v41-42.json"):
        rows_r += regrade_file(os.path.join(HERE, f))
    ok("regrade finds nodes", len(rows_r) >= 3)
    ok("regrade turbo slope", any(r["family"] == "gpt_o200k" for r in rows_r))
    ok("regrade claude pool", any(r["verdict"] == "WRAPPER-POOL" for r in rows_r))
    # model_guess known-case accuracy (19 cases in reference_db/family probe)
    import subprocess
    p = subprocess.run([sys.executable, os.path.join(HERE, "model_guess.py"),
                        "--selftest"], capture_output=True, text=True)
    ok("model_guess selftest 19/19", "19/19" in p.stdout and p.returncode == 0)
    # numprint majority clustering (synthetic, offline)
    import random as _r
    def _gen(rng, n, mode):
        out = []
        for _ in range(n):
            r = rng.random()
            if mode == "bias":
                if r < 0.08:
                    out.append(rng.choice([7, 42, 69, 100, 123, 200, 255, 300]))
                elif r < 0.65:
                    out.append(rng.randint(1, 150))
                elif r < 0.9:
                    out.append(rng.randint(151, 280))
                else:
                    out.append(rng.randint(281, 355))
            else:
                out.append(rng.randint(200, 355))
        return out
    provs = {n: _gen(_r.Random(100 + i), 903, "bias")
             for i, n in enumerate(["a", "b", "c", "d"])}
    provs["out"] = _gen(_r.Random(999), 903, "high")
    provs["thin"] = _gen(_r.Random(5), 30, "bias")
    cres = numprint.cluster(provs)
    ok("numprint majority cluster", cres["is_majority"]
       and set(cres["majority"]) == {"a", "b", "c", "d"})
    ok("numprint outlier flagged",
       cres["verdicts"]["out"]["verdict"] == "OUTLIER-SUSPECT")
    ok("numprint thin unknown",
       cres["verdicts"]["thin"]["verdict"] == "UNKNOWN-INSUFFICIENT")
    provs1 = {k: v[:301] for k, v in provs.items() if k != "thin"}
    cres1 = numprint.cluster(provs1)
    ok("numprint 1-sample majority", cres1["is_majority"]
       and set(cres1["majority"]) == {"a", "b", "c", "d"})
    ok("numprint parse array over reasoning",
       numprint.parse_numbers("reasoning 1 2 3 [7, 42, " + ", ".join(["100"] * 60) + "]")[0][:2] == [7, 42])
    ok("numprint parse plain", numprint.parse_numbers("[1, 355, 999]")[0] == [1, 355])
    # slope majority from reference_db (no official reference)
    db = json.load(open(os.path.join(HERE, "reference_db.json")))
    sm = numprint.slope_majority(db)
    ok("slope majority deepseek", sm["deepseek"]["is_majority"]
       and all(abs(a - b) <= 0.05 for a, b in zip(
           sm["deepseek"]["centroid_slope"], [1.0, 5.0, 5.0, 4.0, 9.0])))
    ok("slope gpt centroid exact", sm["gpt_o200k"]["centroid_slope"] == [1.0, 4.0, 4.0, 4.0, 9.0])
    # anti-fake layer (camo/route/capability/composite/free-classify)
    for name, cond in antifake.selftest_cases():
        ok(f"antifake {name}", cond)
    import random as _r2
    _a = [_r2.Random(1).randint(1, 355) for _ in range(903)]
    _rng = _r2.Random(1); _a = [_rng.randint(1, 355) for _ in range(903)]
    _rng = _r2.Random(2); _b = [_rng.randint(1, 355) for _ in range(903)]
    _rng = _r2.Random(3); _c = [_rng.randint(200, 355) for _ in range(903)]
    ok("numprint ks same-dist small", numprint.ks_distance(_a, _b) < 0.1)
    ok("numprint ks shifted large", numprint.ks_distance(_a, _c) > 0.3)
    ok("numprint evidence levels",
       numprint.evidence_level(301) == "provisional-1-sample"
       and numprint.evidence_level(903) == "strong-3plus-samples")
    rep = build_report(db)
    ok("report deepseek enough reference",
       rep["families"]["deepseek"]["enough_reference"])
    ok("report claude missing reference",
       not rep["families"]["claude_unknown"]["enough_reference"]
       and rep["families"]["claude_unknown"]["missing_providers"] >= 1)
    ok("report minimax missing fifth provider",
       rep["families"]["minimax_unknown"]["group_provider_count"] < 5)
    ok("report counts records",
       rep["total_records"] == len(db.get("model_records", [])))
    passed = sum(1 for _, c in checks if c)
    print(f"\nselftest {passed}/{len(checks)}")
    if passed != len(checks):
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(prog="mfcheck.py", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("providers"); p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_providers)
    p = sub.add_parser("ref"); p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_ref)
    p = sub.add_parser("guess")
    p.add_argument("--slope", required=True, help="vd 1,4,4,4,9")
    p.add_argument("--claimed"); p.add_argument("--hidden", type=float)
    p.add_argument("--score"); p.add_argument("--route-switch", action="store_true")
    p.set_defaults(fn=cmd_guess)
    p = sub.add_parser("regrade"); p.add_argument("files", nargs="*")
    p.add_argument("--json", action="store_true"); p.set_defaults(fn=cmd_regrade)
    p = sub.add_parser("check")
    p.add_argument("--provider", required=True); p.add_argument("--model")
    p.add_argument("--mode", choices=("ping", "slope", "standard", "deep"),
                   default="slope")
    p.add_argument("--budget", type=int, default=3000,
                   help="token budget cap (default 3000, light)")
    p.add_argument("--pace", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=None,
                   help="probe seed, random when omitted")
    p.add_argument("--out"); p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_check)
    p = sub.add_parser("export-config"); p.add_argument("--out")
    p.set_defaults(fn=cmd_export_config)
    p = sub.add_parser("numprint")
    nsub = p.add_subparsers(dest="numprint_cmd", required=True)
    q = nsub.add_parser("collect")
    q.add_argument("--provider", required=True); q.add_argument("--model")
    q.add_argument("--samples", type=int, default=1)
    q.add_argument("--numbers", type=int, default=301)
    q.add_argument("--budget", type=int, default=5000)
    q.add_argument("--pace", type=float, default=2.0)
    q.add_argument("--seed", type=int, default=42)
    q.add_argument("--lang", default="random",
                   choices=["random"] + list(numprint.LANGS))
    q.add_argument("--out"); q.add_argument("--dry-run", action="store_true")
    q.add_argument("--reasoning-none", action="store_true",
                   help="send reasoning_effort=none (some relays honor it)")
    q.set_defaults(fn=cmd_numprint_collect)
    q = nsub.add_parser("analyze"); q.add_argument("files", nargs="*")
    q.add_argument("--by", choices=("label", "provider"), default="label")
    q.add_argument("--threshold", type=float)
    q.add_argument("--json", action="store_true")
    q.add_argument("--update-db", action="store_true")
    q.set_defaults(fn=cmd_numprint_analyze)
    p = sub.add_parser("dubias"); p.add_argument("files", nargs="+")
    p.add_argument("--bank"); p.set_defaults(fn=cmd_dubias)
    p = sub.add_parser("dubias-update"); p.add_argument("--bank")
    p.set_defaults(fn=cmd_dubias_update)
    p = sub.add_parser("tokenizer"); p.add_argument("provider")
    p.add_argument("--model"); p.add_argument("--probes", type=int, default=12)
    p.add_argument("--budget", type=int, default=20000)
    p.add_argument("--pace", type=float, default=1.0)
    p.set_defaults(fn=cmd_tokenizer)
    p = sub.add_parser("cluster-slope")
    p.add_argument("--json", action="store_true")
    p.add_argument("--update-db", action="store_true")
    p.set_defaults(fn=cmd_cluster_slope)
    p = sub.add_parser("inventory",
                       help="catalog all providers, classify free models")
    p.add_argument("--run", action="store_true",
                   help="slope-check free models missing data")
    p.add_argument("--max-per-provider", type=int, default=12)
    p.add_argument("--budget-per-model", type=int, default=6000)
    p.add_argument("--pace", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out")
    p.set_defaults(fn=cmd_inventory)
    p = sub.add_parser("report",
                       help="majority clusters + missing reference data")
    p.add_argument("--target", type=int, default=5,
                   help="distinct providers wanted per family")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_report)
    p = sub.add_parser("selftest"); p.set_defaults(fn=cmd_selftest)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
