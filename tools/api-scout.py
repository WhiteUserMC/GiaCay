#!/usr/bin/env python3
import json, os, ssl, sys, threading, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor

OUT_DIR = "/root/api-scout"
OUT = os.path.join(OUT_DIR, "leads.jsonl")
LOCK = os.path.join(OUT_DIR, "lock")
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36"

PROVIDERS = [
    ("megaseek", "/root/.megaseek_env", "MEGASEEK_API_KEY", "https://api.megaseek.dev/v1", "deepseek-v4.1-flash"),
    ("hms", "/root/.hms_env", "HMS_API_KEY", "https://100milionseek.top/v1", "deepseek-v4.1-flash-free"),
    ("groq", "/root/.groq_env", "GROQ_API_KEY", "https://api.groq.com/openai/v1", "openai/gpt-oss-120b"),
    ("cerebras", "/root/.cerebras_env", "CEREBRAS_API_KEY", "https://api.cerebras.ai/v1", "gpt-oss-120b"),
    ("vaaya", "/root/.vaaya_env", "VAAYA_API_KEY", "https://vaaya.ai/api/llm/v1", "vaaya/free"),
    ("uno", "/root/.uno_env", "UNO_API_KEY", "https://api.unorouter.com/v1", "free-auto"),
    ("zro", "/root/.zro_env", "ZRO_API_KEY", "https://zro.moonmath.ai/v1", "deepseek-v4.1-flash"),
    ("sybil", "/root/.sybil_env", "SYBIL_API_KEY", "https://api.hub.sybil.com/v1", "deepseek-ai/DeepSeek-V4.1-Flash-1214"),
    ("yuian", "/root/.yuian_env", "YUIAN_API_KEY", "https://api.yuianai.me/v1", "deepseek/deepseek-v4.1-flash-1214"),
    # ("hollowapi", "/root/.hollowapi_env", "HOLLOWAPI_API_KEY", "https://hollowapi.cv/v1", "gpt-6.1-sol"),
    ("anymodel", "/root/.anymodel_env", "ANYMODEL_API_KEY", "https://anymodel.org/v1", "gpt-6.2-sol"),
# 2026-12-29 gan lai sau claim sang: glm-5.3-flash 502 ca direct/proxy, deepseek-v4.1-flash direct 200
# REMOVED 2026-12-29 health-check 12:06 VN: aethercomputee 429 daily_limit_exceeded 100052/100000 tokens, reset midnight IST ~01:30 VN; env giu nguyen, bo # de gan lai sau reset/claim
    ("aethercomputee", "/root/.aethercomputee_env", "AETHERCOMPUTEE_API_KEY", "https://api.aethercomputee.com/v1", "deepseek-v4.1-flash"),
    ("xkiro", "/root/.xkiro_env", "XKIRO_API_KEY", "https://api.xkiro.com/v1", "qwen/qwen3.8-omni-flash:free"),
# 2026-12-29 gan lai qua proxy Tailscale Redmi; Ghost JP call ngan 200 nhung cat ket noi ~32s
# REMOVED 2026-12-29 health-check 17:06 VN: omniai 503 lien tuc tu last ok 09:27 UTC, test 1 call 503 Service temporarily unavailable (upstream Astra sap, khong phai khoa/balance); env giu nguyen, bo # de gan lai khi Astra song
#    ("omniai", "/root/.omniai_env", "OMNIAI_API_KEY", "https://sub.omniai.cc/v1", "gpt-6.3-astra"),
# REMOVED 2026-12-29 health-check: chatflowsai 401 lien tuc 179/3h 0 ok; env giu nguyen, bo # de gan lai
#    ("chatflowsai", "/root/.chatflowsai_env", "CHATFLOWSAI_API_KEY", "https://ai.chatflowsai.com/v1", "gpt-6.3-astra"),
# REMOVED 2026-12-29 health-check: hexgateway 403 lien tuc, het slot IP; env giu nguyen, bo # de gan lai
#    ("hexgateway", "/root/.hexgateway_env", "HEXGATEWAY_API_KEY", "https://gateway.hexide.fun/v1", "gpt-6.2-sol"),
    ("outport", "/root/.outport_env", "OUTPORT_API_KEY", "https://outport.site/v1", "deepseek/deepseek-v4.1-flash-1214-free"),
# RE-ADDED 2026-12-29 18:37 VN: swiftrelay test lai 200 OK (4.7s), omniai van 503
    ("swiftrelay", "/root/.swiftrelay_env", "SWIFTRELAY_API_KEY", "https://swiftrelay.bond/v1", "gpt-6.3-astra"),
    ("adaption", "/root/.adaption_env", "ADAPTION_API_KEY", "https://api.prod.adaptionlabs.ai/api/v1", "deepseek-v4.1-flash-1017"),
# 2026-12-29: BluesMinds key test CubePath models 200 (28 model, frontier/deepseek/glm/kimi upstream 410/429), nemotron-3.5-lightning chat 200; rate limit 8 req/min -> slow120 mac dinh
("bluesminds", "/root/.bluesminds_env", "BLUESMINDS_API_KEY", "https://api.bluesminds.com/v1", "nvidia/nemotron-3.5-lightning-30b-a3b"),
# 2026-12-29: TurboRouter Discord gate da qua, catalog 49 model; balance $0 nen paid model 403, free-service song: gpt-6-luna (o200k slope 1/4/4/4/9 exact, hidden ~7, 8/8) + deepseek-v4.1-flash-1214 (slope 1/5/5/4/8, intercept 10); gpt-6.3/6.2-astra + gpt-6.2-sol het daily free budget, gpt-6-astra/6.1-sol upstream fail. Gan Luna chung ho GPT-6, 2 phut/lan, reasoning low (none lam upstream fail)
    ("turborouter", "/root/.turborouter_env", "TURBOROUTER_API_KEY", "https://turborouter.us.ci/v1", "gpt-6-luna"),
    ("vyce", "/root/.vyce_env", "VYCE_API_KEY", "https://vyceai.com/v1", "gpt-6-luna"),
    ("srimpzgpt", "/root/.srimpzgpt_env", "SRIMPZGPT_API_KEY", "https://ai.srimpz.com/v1", "gpt-6.1-sol"),
    ("keyruo", "/root/.keyruo2_env", "KEYRUO2_API_KEY", "https://keyruo.com/v1", "gpt-6.1-sol"),
    ("asterport", "/root/.asterport_env", "ASTERPORT_API_KEY", "https://asterport.vercel.app/v1", "deepseek-v4.1-flash"),
    ("inferdex", "/root/.inferdex_env", "INFERDEX_API_KEY", "https://inferdex.dev/v1", "inferdex/deepseek-v4.1-flash-1214-flex:free"),
    ("videotron", "/root/.videotron_env", "VIDEOTRON_API_KEY", "https://videotron.dev/api/public/v1", "mimo-v2.6-flash"),
    # 2026-12-31 gan het API song (test catalog+ping CubePath, fail retest qua proxy 1056)
    ("evilrouter-astra", "/root/.evilrouter_env", "EVILROUTER_API_KEY", "https://evilrouter.net/v1", "gpt-6.3-astra"),
    ("evilrouter-sonnet", "/root/.evilrouter_env", "EVILROUTER_API_KEY", "https://evilrouter.net/v1", "claude-sonnet-5-6"),
    ("evilrouter-opus", "/root/.evilrouter_env", "EVILROUTER_API_KEY", "https://evilrouter.net/v1", "claude-opus-5-6"),
    ("marsai", "/root/.marsai_env", "MARSAI_API_KEY", "https://marsai.click/v1", "marsai/auto-free"),
    ("aethernodes", "/root/.aethernodes_env", "AETHERNODES_API_KEY", "https://ai.aethernodes.store/v1", "free"),
    ("agentrouter", "/root/.agentrouter_env", "AGENTROUTER_API_KEY", "https://agentrouter.org/v1", "deepseek-v4.1-flash"),
    ("c2a", "/root/.c2a_env", "C2A_API_KEY", "https://104.234.102.91/c2a/v1", "claude-sonnet-5-6-high"),
    ("eazydata", "/root/.eazydata_env", "EAZYDATA_API_KEY", "https://eazydata.org/v1", "deepseek-3.2"),
    ("freemodel", "/root/.freemodel_env", "FREEMODEL_API_KEY", "https://freemodel.in/v1", "deepseek-v4.1-flash-1017"),
    ("fujcloud7", "/root/.fujcloud7_env", "FUJCLOUD7_API_KEY", "https://ai.fujcloud.com/v1", "deepseek-v4-pro"),
    ("gemini", "/root/.gemini_env", "GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/openai", "models/gemini-2.5-flash"),
    ("hexgateway", "/root/.hexgateway_env", "HEXGATEWAY_API_KEY", "https://gateway.hexide.fun/v1", "gpt-6.2-sol"),
    ("hollowapi", "/root/.hollowapi_env", "HOLLOWAPI_API_KEY", "https://hollowapi.cv/v1", "gpt-6.1-sol"),
    ("keyruo1", "/root/.keyruo1_env", "KEYRUO1_API_KEY", "https://keyruo.com/v1", "gpt-6.3-astra"),
    ("lmspeed", "/root/.lmspeed_env", "LMSPEED_API_KEY", "https://s2api.top/v1", "gpt-6-luna"),
    ("omniai", "/root/.omniai_env", "OMNIAI_API_KEY", "https://sub.omniai.cc/v1", "gpt-6.3-astra"),
    ("pixrouter", "/root/.pixrouter_env", "PIXROUTER_API_KEY", "https://pixrouter.com/v1", "openrouter/free"),
    ("selora", "/root/.selora_env", "SELORA_API_KEY", "https://api.selora.lol/v1", "deepseek-v4-pro"),
    ("slexer", "/root/.slexer_env", "SLEXER_API_KEY", "https://slexer.in/v1", "deepseek-v4.1-flash-1214-uncensored:free"),
    ("tokenfuture", "/root/.tokenfuture_env", "TOKENFUTURE_API_KEY", "https://tokenfuture.si/v1", "gpt-6-luna"),
    ("unoclaude", "/root/.unoclaude_env", "UNOCLAUDE_API_KEY", "https://api.unorouter.com/v1", "free-auto"),
    ("nous", "/root/.nous_env", "NOUS_API_KEY", "https://nousai.site/api/v1", "z-ai/glm-5.3-1m"),
    ("aerolink", "/root/.aerolink_env", "AEROLINK_API_KEY", "https://capi.aerolink.lat/v1", "claude-sonnet-5"),
]
# quota weight: GPT quy bao it hon DeepSeek, chay 1/4 slot; aether/xkiro 1/2 slot
WEIGHT = {"omniai": 4, "chatflowsai": 4, "hollowapi": 2, "anymodel": 2, "aethercomputee": 2, "xkiro": 2, "hexgateway": 2}
RESPONSES = {"omniai", "chatflowsai", "keyruo1"}
MESSAGES = {"aerolink"}
INSECURE = {"c2a"}
STREAM = {"keyruo", "keyruo1"}
UA_OVERRIDE = {"agentrouter": "claude-cli/2.0.0 (external, cli)", "keyruo1": "codex_cli_rs/0.151.0"}
# 2026-12-29: relay/quota nho/de khoa acc thi 2 phut/lan, hang quota to/official/paid giu 1 phut/lan
FAST_60 = {"megaseek", "hms", "groq", "cerebras", "sybil", "yuian", "aethercomputee", "salgrouter", "outport", "adaption"}
INTERVAL = {name: (60 if name in FAST_60 else 120) for name, *_ in PROVIDERS}
# 2026-12-29: provider loi region/IP di qua proxy Tailscale exit node Redmi Note 9 Pro
# (deal-scout-proxy privoxy 127.0.0.1:1056 -> tailscaled socks5 172.30.0.1:1057). Chi goi API, khong dang ky/claim/login.
PROXY = {"nous": "http://127.0.0.1:1056", "omniai": "http://127.0.0.1:1056", "vaaya": "http://127.0.0.1:1056", "outport": "http://127.0.0.1:1056", "gemini": "http://127.0.0.1:1056"}

THEMES = [
    "regional VPS providers (Southeast Asia, India, Indonesia, Brazil, Turkey, Poland, Romania, Middle East, Africa, Latin America) with a free trial or signup credit, root SSH or KVM preferred",
    "cloud providers with signup credits or a free trial for individuals, lesser known or newly launched, root VM or Kubernetes preferred",
    "AI API / LLM providers with free credits or a large usable free tier for individuals, lesser known or newly launched",
    "domain registrars with a free or very cheap first year domain, renewal price public",
    "web hosting / app hosting providers with a free trial or signup credit, lesser known or regional",
    "GPU cloud / sandbox compute providers with free credits or a free trial for individuals",
    "database, storage, or backend cloud providers with signup credits or a generous free tier",
    "VPS or cloud providers in Europe or North America with a free trial, money-back trial, or signup credit, lesser known brands",
]

def read_env(path, key):
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line.startswith("export "):
                    line = line[7:]
                if line.startswith(key + "="):
                    return line[len(key) + 1:].strip().strip('"').strip("'")
    except OSError:
        return None
    return None

def call(provider, theme):
    name, env_path, env_key, base, model = provider
    key = read_env(env_path, env_key)
    if not key:
        return {"provider": name, "ok": False, "error": "no key"}
    prompt = (
        "List at most 5 lesser-known providers in this category: " + theme + ". "
        "Only providers an individual in Vietnam could plausibly sign up for themselves. "
        "Exclude: Google, AWS, Azure, Oracle, DigitalOcean, Vultr, Hetzner, Linode, Kamatera, OpenAI, Anthropic. "
        "No giveaways, no game or survey earn apps, no invite-only or waitlist services. "
        "Reply with one line per provider, exactly: ProviderName | official-domain | one short reason it might have a free offer. "
        "Do not state amounts, prices or trial lengths. If unsure a provider exists, leave it out."
    )
    if name in MESSAGES:
        payload = {"model": model, "max_tokens": 2500, "messages": [{"role": "user", "content": prompt}]}
    elif name in RESPONSES:
        payload = {"model": model, "input": prompt, "max_output_tokens": 2500}
        if name == "keyruo1":
            payload.update({"instructions": "You are Codex, a coding agent.", "tools": [], "tool_choice": "auto", "parallel_tool_calls": True, "store": False})
        if name in STREAM:
            payload["stream"] = True
    else:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 2500,
            "temperature": 0.2,
        }
    if name in ("megaseek", "hms", "sybil", "zro", "yuian", "outport", "salgrouter", "adaption", "aethercomputee", "bluesminds"):
        payload["reasoning_effort"] = "none"
    if name == "salgrouter":
        payload["max_tokens"] = 1000
    if name == "asterport":
        payload["tools"] = [{"type":"function","function":{"name":"read_file","description":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}]
        payload["tool_choice"] = "none"
    if name == "keyruo":
        payload["stream"] = True
    if name in ("groq", "cerebras", "turborouter"):
        payload["reasoning_effort"] = "low"
    body = json.dumps(payload).encode()
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key, "User-Agent": UA_OVERRIDE.get(name, UA)}
    if name in MESSAGES:
        headers["x-api-key"] = key
        headers["anthropic-version"] = "2023-06-01"
    req = urllib.request.Request(
        base + ("/messages" if name in MESSAGES else "/responses" if name in RESPONSES else "/chat/completions"), data=body,
        headers=headers,
    )
    try:
        handlers = []
        if name in PROXY:
            handlers.append(urllib.request.ProxyHandler({"http": PROXY[name], "https": PROXY[name]}))
        if name in INSECURE:
            handlers.append(urllib.request.HTTPSHandler(context=ssl._create_unverified_context()))
        opener = urllib.request.build_opener(*handlers)
        with opener.open(req, timeout=240 if name == "yuian" else 120) as r:
            raw = r.read().decode()
        if name in STREAM:
            text = ""
            data = {}
            for line in raw.splitlines():
                if not line.startswith("data:"):
                    continue
                try:
                    ev = json.loads(line[5:].strip())
                except Exception:
                    continue
                if ev.get("type") == "response.output_text.delta":
                    text += ev.get("delta") or ""
                elif ev.get("type") == "response.completed":
                    data = ev.get("response") or {}
            if not text:
                for item in data.get("output") or []:
                    for c in item.get("content") or []:
                        text += c.get("text") or ""
            usage = data.get("usage") or {}
            return {"provider": name, "ok": bool(text.strip()), "text": text.strip(),
                    "tokens": usage.get("total_tokens"),
                    **({} if text.strip() else {"error": "empty response"})}
        if name == "keyruo":
            text = ""
            for line in raw.splitlines():
                if line.startswith("data:") and "[DONE]" not in line:
                    try:
                        ev = json.loads(line[5:].strip())
                        text += (ev.get("choices") or [{}])[0].get("delta", {}).get("content") or ""
                    except Exception:
                        pass
            return {"provider": name, "ok": bool(text.strip()), "text": text.strip(), "tokens": None, **({} if text.strip() else {"error": "empty response"})}
        data = json.loads(raw)
        if name in MESSAGES:
            text = "".join(c.get("text") or "" for c in data.get("content") or [] if isinstance(c, dict))
            usage = data.get("usage") or {}
            total = (usage.get("input_tokens") or 0) + (usage.get("output_tokens") or 0) or None
            return {"provider": name, "ok": bool(text.strip()), "text": text.strip(), "tokens": total,
                    **({} if text.strip() else {"error": "empty response"})}
        if name in RESPONSES:
            text = data.get("output_text") or ""
            if not text:
                for item in data.get("output") or []:
                    for c in item.get("content") or []:
                        text += c.get("text") or ""
        else:
            msg = data["choices"][0]["message"]
            text = msg.get("content") or msg.get("reasoning_content") or ""
        usage = data.get("usage") or {}
        return {"provider": name, "ok": bool(text.strip()), "text": text.strip(),
                "tokens": usage.get("total_tokens"),
                **({} if text.strip() else {"error": "empty response"})}
    except Exception as e:
        return {"provider": name, "ok": False, "error": type(e).__name__ + ": " + str(e)[:160]}

SALG_SEM = threading.Semaphore(4)
WRITE_LOCK = threading.Lock()

def emit(theme, r):
    ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    with WRITE_LOCK:
        with open(OUT, "a") as f:
            f.write(json.dumps({"ts": ts, "theme": theme, **r}, ensure_ascii=False) + "\n")
        if r["ok"]:
            lines = [l for l in r["text"].splitlines() if "|" in l]
            print(r["provider"], "ok", len(lines), "leads tokens=", r.get("tokens"), flush=True)
            for l in lines:
                print(" ", l.strip(), flush=True)
        else:
            print(r["provider"], "FAIL", r.get("error"), flush=True)

def daemon():
    os.makedirs(OUT_DIR, exist_ok=True)
    def fallback(provider, theme):
        return  # salgrouter reserved for discord bot, not tut hunting
    def worker(provider):
        idx = PROVIDERS.index(provider)
        n = 0
        direct_until = 0
        while True:
            start = time.time()
            theme = THEMES[(idx + n) % len(THEMES)]
            n += 1
            try:
                if provider[0] != "salgrouter" and time.time() < direct_until:
                    fallback(provider, theme)
                else:
                    r = call(provider, theme)
                    emit(theme, r)
                    if not r["ok"]:
                        err = r.get("error") or ""
                        if "429" in err:
                            direct_until = time.time() + 300
                        elif "403" in err:
                            direct_until = time.time() + 900
                        if provider[0] != "salgrouter":
                            fallback(provider, theme)
            except Exception as e:
                print(provider[0], "WORKER-ERROR", type(e).__name__, str(e)[:160], flush=True)
            elapsed = time.time() - start
            time.sleep(max(0, INTERVAL.get(provider[0], 120) - elapsed))
    threads = [threading.Thread(target=worker, args=(p,), daemon=True, name=p[0]) for p in PROVIDERS]
    for t in threads:
        t.start()
    print("daemon started providers=", len(PROVIDERS), "fast60=", sorted(n for n,i in INTERVAL.items() if i==60), "slow120=", sorted(n for n,i in INTERVAL.items() if i==120), flush=True)
    for t in threads:
        t.join()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    try:
        fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
    except FileExistsError:
        if time.time() - os.path.getmtime(LOCK) < 600:
            print("locked, skip")
            return
        os.utime(LOCK)
    try:
        slot = int(time.time()) // 900
        active = [p for p in PROVIDERS if slot % WEIGHT.get(p[0], 1) == 0]
        jobs = [(p, THEMES[(slot + i) % len(THEMES)]) for i, p in enumerate(active)]
        with ThreadPoolExecutor(max_workers=len(PROVIDERS)) as ex:
            results = list(ex.map(lambda j: call(j[0], j[1]), jobs))
        salg = next((p for p in PROVIDERS if p[0] == "salgrouter"), None)
        if salg:
            fb = [(p, theme) for (p, theme), r in zip(jobs, results) if not r["ok"] and p[0] != "salgrouter"]
            if fb:
                with ThreadPoolExecutor(max_workers=min(len(fb), 4)) as ex:
                    fb_results = list(ex.map(lambda j: call(salg, j[1]), fb))
                for (p, theme), r in zip(fb, fb_results):
                    r = dict(r)
                    r["provider"] = p[0] + "->salgrouter-fallback"
                    jobs.append((p, theme))
                    results.append(r)
        ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        with open(OUT, "a") as f:
            for (p, theme), r in zip(jobs, results):
                f.write(json.dumps({"ts": ts, "theme": theme, **r}, ensure_ascii=False) + "\n")
        for r in results:
            if r["ok"]:
                lines = [l for l in r["text"].splitlines() if "|" in l]
                print(r["provider"], "ok", len(lines), "leads tokens=", r.get("tokens"))
                for l in lines:
                    print(" ", l.strip())
            else:
                print(r["provider"], "FAIL", r["error"])
    finally:
        try:
            os.remove(LOCK)
        except OSError:
            pass

if __name__ == "__main__":
    if "--daemon" in sys.argv:
        daemon()
    else:
        main()
