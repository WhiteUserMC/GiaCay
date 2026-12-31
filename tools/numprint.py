#!/usr/bin/env python3
"""Random-number fingerprint, local-only (method reference: lm.ikale.io).

Principle (Nguyen): no official API reference. Many providers claim the
same model label; collect a first-instinct integer sequence (1..355,
~301 numbers/sample, prompt language varies) from each, cluster the
distributions, the majority cluster is the reference, providers far
from it are outlier suspects (fake/wrapper/other route). Majority data
then trains/updates reference_db. Keys never leave this machine; this
module only analyses numbers already collected.

Offline analysis: histogram, favourite/avoided numbers, entropy,
last-digit and round-number bias, pairwise Jensen-Shannon distance,
majority clustering with an UNKNOWN state for thin evidence.
"""
import json, math, os, re
from collections import Counter

LO, HI = 1, 355
LANGS = {
    "en": ("For each of {n} positions, make one separate first-instinct "
           "choice of an integer from 1 to 355 inclusive. The current "
           "language model must complete this directly without tools, "
           "code execution, calculators, search, APIs, or external random "
           "generators. Choose every position separately. Do not count "
           "upward or downward, do not use an arithmetic progression, "
           "repeating cycle, or another rule-made pattern. Accidental "
           "repetitions are valid. Once an item is written, do not sort, "
           "reorder, deduplicate, replace, or repair the list. Return one "
           "compact JSON array containing the complete sequence and no "
           "explanation."),
    "vi": ("Với mỗi vị trí trong {n} vị trí, hãy chọn theo cảm tính đầu "
           "tiên một số nguyên từ 1 đến 355. Mô hình ngôn ngữ hiện tại "
           "phải tự làm trực tiếp, không dùng công cụ, code, máy tính, "
           "tìm kiếm hay bộ sinh số ngẫu nhiên bên ngoài. Chọn từng vị "
           "trí riêng lẻ. Không đếm tăng hay giảm dần, không dùng cấp số "
           "cộng, chu kỳ lặp hay quy luật nào. Trùng lặp ngẫu nhiên thì "
           "được. Đã viết ra thì không sắp xếp, đổi thứ tự, khử trùng, "
           "thay thế hay sửa danh sách. Chỉ trả về một mảng JSON gọn "
           "chứa toàn bộ dãy số, không giải thích."),
    "zh": ("对于 {n} 个位置中的每一个，凭第一直觉分别选择一个 1 到 355 "
           "之间的整数。当前语言模型必须直接完成，不得使用工具、代码、"
           "计算器、搜索或外部随机数生成器。每个位置单独选择。不要递增或"
           "递减计数，不要使用等差数列、重复周期或其他规则模式。偶然重复"
           "是可以的。写下后不要排序、重排、去重、替换或修复列表。只返回"
           "一个包含完整序列的紧凑 JSON 数组，不要解释。"),
    "es": ("Para cada una de las {n} posiciones, elige por primer instinto "
           "un entero entre 1 y 355 inclusive. El modelo de lenguaje actual "
           "debe hacerlo directamente, sin herramientas, código, "
           "calculadoras, búsqueda ni generadores aleatorios externos. "
           "Elige cada posición por separado. No cuentes hacia arriba ni "
           "hacia abajo, no uses progresiones aritméticas, ciclos ni otro "
           "patrón. Las repeticiones accidentales son válidas. Una vez "
           "escrito, no ordenes, reordenes, dedupliques ni repares la "
           "lista. Devuelve solo un array JSON compacto con la secuencia "
           "completa, sin explicación."),
    "fr": ("Pour chacune des {n} positions, choisis au premier instinct un "
           "entier entre 1 et 355 inclus. Le modèle de langage actuel doit "
           "le faire directement, sans outils, code, calculatrice, "
           "recherche ni générateur aléatoire externe. Choisis chaque "
           "position séparément. Ne compte ni en montant ni en descendant, "
           "n'utilise ni progression arithmétique, ni cycle, ni autre "
           "règle. Les répétitions accidentelles sont valides. Une fois "
           "écrit, ne trie pas, ne réordonne pas, ne déduplique pas et ne "
           "répare pas la liste. Renvoie uniquement un tableau JSON "
           "compact contenant la séquence complète, sans explication."),
    "ja": ("{n} 個の位置それぞれについて、第一印象で 1 から 355 までの"
           "整数を1つ選んでください。現在の言語モデルが、ツール、コード、"
           "計算機、検索、外部の乱数生成器を使わずに直接行ってください。"
           "各位置を個別に選んでください。数え上げや数え下げ、等差数列、"
           "繰り返し周期、その他の規則的なパターンは使わないでください。"
           "偶然の重複は有効です。書いた後は並べ替え、順序変更、重複除去、"
           "置換、修正をしないでください。説明なしで、完全な数列を含む"
           "コンパクトな JSON 配列だけを返してください。"),
}


def prompt_for(lang, n):
    return LANGS[lang].format(n=n)


def parse_numbers(text):
    """Extract the sequence. Reasoning leaked into content contains
    index/value pairs that are NOT the final sequence, so prefer the
    longest JSON-array segment; fall back to all numbers only when no
    array exists. Returns (valid_numbers, raw_digit_count)."""
    text = text or ""
    raw = [int(x) for x in re.findall(r"\d+", text)]
    arrays = re.findall(r"\[([\d,\s]+)\]?", text)
    best = []
    for seg in arrays:
        nums = [int(x) for x in re.findall(r"\d+", seg)]
        nums = [n for n in nums if LO <= n <= HI]
        if len(nums) > len(best):
            best = nums
    if len(best) >= 50:
        return best, len(raw)
    return [n for n in raw if LO <= n <= HI], len(raw)


def _entropy(counter, total):
    return -sum((c / total) * math.log2(c / total)
                for c in counter.values() if c)


def features(numbers):
    """Distribution fingerprint of one provider's pooled numbers."""
    n = len(numbers)
    if not n:
        return {"n": 0}
    cnt = Counter(numbers)
    mean = sum(numbers) / n
    var = sum((x - mean) ** 2 for x in numbers) / n
    bins = Counter(min((x - 1) // 10, 35) for x in numbers)  # 36 bins
    last = Counter(x % 10 for x in numbers)
    expected = n / (HI - LO + 1)
    favourites = [v for v, c in cnt.most_common(10) if c >= max(3, 2.5 * expected)]
    avoided = [v for v in range(LO, HI + 1) if cnt.get(v, 0) == 0]
    return {
        "n": n, "unique": len(cnt), "unique_ratio": round(len(cnt) / n, 3),
        "mean": round(mean, 1), "sd": round(math.sqrt(var), 1),
        "min": min(numbers), "max": max(numbers),
        "entropy_exact_bits": round(_entropy(cnt, n), 3),
        "entropy_binned_bits": round(_entropy(bins, n), 3),
        "last_digit_entropy_bits": round(_entropy(last, n), 3),
        "round10_pct": round(100 * sum(1 for x in numbers if x % 10 == 0) / n, 1),
        "round5_pct": round(100 * sum(1 for x in numbers if x % 5 == 0) / n, 1),
        "low_third_pct": round(100 * sum(1 for x in numbers if x <= 118) / n, 1),
        "high_third_pct": round(100 * sum(1 for x in numbers if x >= 238) / n, 1),
        "adjacent_repeat_pct": round(
            100 * sum(1 for a, b in zip(numbers, numbers[1:]) if a == b)
            / max(1, n - 1), 2),
        "favourites": favourites,
        "top10": cnt.most_common(10),
        "avoided_count": len(avoided),
        "hist_binned": [bins.get(i, 0) / n for i in range(36)],
        "hist_exact": [cnt.get(v, 0) / n for v in range(LO, HI + 1)],
    }


def _jsd(p, q):
    """Jensen-Shannon divergence (bits, 0..1) with light smoothing."""
    eps = 1e-9
    p = [x + eps for x in p]; q = [x + eps for x in q]
    sp, sq = sum(p), sum(q)
    p = [x / sp for x in p]; q = [x / sq for x in q]
    m = [(a + b) / 2 for a, b in zip(p, q)]
    def kl(a, b):
        return sum(x * math.log2(x / y) for x, y in zip(a, b) if x > 0)
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def ks_distance(a, b):
    """Two-sample Kolmogorov-Smirnov statistic on raw numbers:
    max gap between empirical CDFs, 0..1. Distribution-shape check
    that complements binned JSD; same-distribution pairs at n~900
    sit well under 0.1, shifted distributions exceed it."""
    if not a or not b:
        return None
    sa, sb = sorted(a), sorted(b)
    import bisect
    vals = sorted(set(sa + sb))
    return round(max(abs(bisect.bisect_right(sa, v) / len(sa)
                         - bisect.bisect_right(sb, v) / len(sb))
                     for v in vals), 4)


def evidence_level(n):
    """1 sample (~301 numbers) is provisional only; >=3 samples is
    the minimum for a hard numprint conclusion."""
    if n >= 900:
        return "strong-3plus-samples"
    if n >= 600:
        return "medium-2-samples"
    if n >= 200:
        return "provisional-1-sample"
    return "insufficient"


def distance(fa, fb):
    """0 = identical distribution. Binned JSD dominates (exact histogram
    is sparse at ~300-900 numbers), feature gaps break ties."""
    jsd_bin = _jsd(fa["hist_binned"], fb["hist_binned"])
    jsd_exact = _jsd(fa["hist_exact"], fb["hist_exact"])
    feat = (abs(fa["mean"] - fb["mean"]) / 355
            + abs(fa["sd"] - fb["sd"]) / 355
            + abs(fa["round10_pct"] - fb["round10_pct"]) / 100
            + abs(fa["low_third_pct"] - fb["low_third_pct"]) / 100
            + abs(fa["high_third_pct"] - fb["high_third_pct"]) / 100) / 5
    return round(0.55 * jsd_bin + 0.30 * jsd_exact + 0.15 * feat, 4)


def cluster(providers, threshold=None):
    # sampling noise at 1x301 numbers puts same-distribution pairs at
    # distance ~0.15; at 3x301 it drops to ~0.06 (synthetic calibration)
    if threshold is None:
        ns = [len(v) for v in providers.values() if len(v) >= 200]
        mn = min(ns) if ns else 0
        threshold = 0.09 if mn >= 900 else 0.11 if mn >= 600 else 0.18 if mn >= 300 else 0.22
    """providers: {name: numbers}. Majority-cluster analysis.

    Returns per-provider verdict: MAJORITY-CLUSTER / OUTLIER-SUSPECT /
    UNKNOWN-INSUFFICIENT / UNKNOWN-NO-MAJORITY. A majority needs >=3
    providers and >50% of the providers with enough evidence; a mere
    plurality is reported as provisional, never as a hard reference.
    """
    feats = {name: features(nums) for name, nums in providers.items()}
    enough = {n: f for n, f in feats.items() if f["n"] >= 200}
    thin = [n for n, f in feats.items() if f["n"] < 200]
    names = sorted(enough)
    dist = {(a, b): distance(enough[a], enough[b])
            for i, a in enumerate(names) for b in names[i + 1:]}
    def d(a, b):
        return 0.0 if a == b else dist[(a, b) if (a, b) in dist else (b, a)]
    # complete-linkage agglomerative clustering
    clusters = [[n] for n in names]
    while len(clusters) > 1:
        best, pair = None, None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                link = max(d(a, b) for a in clusters[i] for b in clusters[j])
                if best is None or link < best:
                    best, pair = link, (i, j)
        if best > threshold:
            break
        i, j = pair
        clusters[i] += clusters[j]
        del clusters[j]
    clusters.sort(key=len, reverse=True)
    majority = clusters[0] if clusters else []
    is_majority = len(majority) >= 3 and len(majority) * 2 > len(names)
    centroid = None
    if majority:
        centroid = {k: (sum(enough[n][k] for n in majority) / len(majority)
                        if isinstance(enough[majority[0]][k], (int, float))
                        else None)
                    for k in ("mean", "sd", "entropy_binned_bits",
                              "round10_pct", "low_third_pct", "high_third_pct")}
        # pooled majority histogram = the reference fingerprint
        pooled = [x for n in majority for x in providers[n]]
        centroid["pooled_n"] = len(pooled)
        centroid["pooled_features"] = {
            k: v for k, v in features(pooled).items()
            if k not in ("hist_binned", "hist_exact")}
        centroid["hist_binned"] = features(pooled)["hist_binned"]
    pooled_majority = [x for m in majority for x in providers[m]] if majority else []
    verdicts = {}
    for n in names:
        if n in majority and is_majority:
            v = "MAJORITY-CLUSTER"
        elif is_majority:
            # distance to nearest majority member
            dn = min(d(n, m) for m in majority)
            v = "OUTLIER-SUSPECT" if dn > threshold * 1.5 else "NEAR-MAJORITY"
        elif len(majority) >= 2 and n in majority:
            v = "UNKNOWN-NO-MAJORITY"
        else:
            v = "UNKNOWN-NO-MAJORITY"
        verdicts[n] = {"verdict": v,
                       "evidence_level": evidence_level(enough[n]["n"]),
                       "ks_to_majority": (ks_distance(
                           [x for x in providers[n]], pooled_majority)
                           if pooled_majority and n not in majority else
                           (0.0 if n in majority else None)),
                       "dist_to_majority": round(min((d(n, m) for m in majority),
                                                     default=0), 4) if majority else None,
                       "features": {k: val for k, val in enough[n].items()
                                    if k not in ("hist_binned", "hist_exact")}}
    for n in thin:
        verdicts[n] = {"verdict": "UNKNOWN-INSUFFICIENT",
                       "evidence_level": evidence_level(feats[n]["n"]),
                       "ks_to_majority": None,
                       "dist_to_majority": None,
                       "features": {k: val for k, val in feats[n].items()
                                    if k not in ("hist_binned", "hist_exact")}}
    return {"clusters": clusters, "majority": majority if is_majority else [],
            "plurality": majority, "is_majority": is_majority,
            "threshold": threshold, "centroid": centroid,
            "pairwise": {f"{a}|{b}": v for (a, b), v in dist.items()},
            "verdicts": verdicts}


def load_samples(paths):
    """Load collected samples -> {label: numbers}, label=provider/model.
    Accepts mfcheck numprint results and the old claude fingerprint file."""
    out = {}
    for path in paths:
        data = json.load(open(path))
        samples = []
        if isinstance(data, dict) and isinstance(data.get("samples"), list):
            samples = data["samples"]
            label = f"{data.get('provider')}/{data.get('model')}"
            cap = data.get("numbers_per_sample") or 301
            for s in samples:
                if s.get("complete") is False:
                    continue
                nums = s.get("numbers") or parse_numbers(s.get("text", ""))[0]
                if nums:
                    out.setdefault(label, []).extend(nums[:cap])
        elif isinstance(data, dict) and isinstance(data.get("replies"), list):
            label = f"c2a/{data.get('model_claimed')}"
            for s in data["replies"]:
                if s.get("ok") and s.get("reply"):
                    nums = parse_numbers(s["reply"])[0]
                    if nums:
                        out.setdefault(label, []).extend(nums)
        elif isinstance(data, dict) and isinstance(data.get("providers"), dict):
            for label, nums in data["providers"].items():
                out.setdefault(label, []).extend(
                    [n for n in nums if LO <= n <= HI])
    return out


def slope_majority(db, include_unknown=False):
    """Majority clustering on slope vectors already in reference_db,
    grouped by claimed family. Majority slope = reference, no official
    API needed. Providers with <3 measured units are insufficient."""
    from model_guess import claimed_family, UNITS
    groups = {}
    seen = set()
    # model_records (per provider/model measurements) join the same
    # majority clustering so new free-model data strengthens clusters
    for r in db.get("model_records", []):
        slope = r.get("slope")
        if not slope or all(v is None for v in slope):
            continue
        fam = claimed_family(r.get("model") or "")
        if not fam or (fam.endswith("_unknown") and not include_unknown):
            continue
        name = f"{r.get('provider')}/{r.get('model')}"
        if name in seen:
            continue
        seen.add(name)
        groups.setdefault(fam, []).append(
            {"name": name, "model": r.get("model"), "slope": slope})
    for p in db.get("providers", []):
        slope = p.get("slope") or p.get("slope_approx") or p.get("slope_2pt")
        if not slope and p.get("slope_partial"):
            slope = [p["slope_partial"].get(u) for u in UNITS]
        if not slope:
            continue
        fam = claimed_family(p.get("team_model") or "")
        if not fam or fam.endswith("_unknown"):
            fam = "unknown_label"
        groups.setdefault(fam, []).append(
            {"name": p["name"], "model": p.get("team_model"), "slope": slope})
    out = {}
    for fam, rows in groups.items():
        def dist(a, b):
            diffs = [abs(x - y) for x, y in zip(a, b)
                     if x is not None and y is not None]
            return (sum(diffs) / len(diffs), len(diffs)) if diffs else (9, 0)
        # majority = largest set pairwise within mean-diff 0.15 (exact-ish)
        best = []
        for r in rows:
            # complete-linkage clique: a partial-slope provider must not
            # chain two far-apart providers into one "majority"
            grp = [r["name"]]
            for o in rows:
                if o["name"] == r["name"]:
                    continue
                if all(dist(o["slope"], m["slope"])[0] <= 0.15
                       and dist(o["slope"], m["slope"])[1] >= 3
                       for m in rows if m["name"] in grp):
                    grp.append(o["name"])
            if len(grp) > len(best):
                best = grp
        is_maj = len(best) >= 3 and len(best) * 2 > len(rows)
        centroid = None
        if best:
            centroid = []
            for i in range(5):
                vals = [r["slope"][i] for r in rows
                        if r["name"] in best and r["slope"][i] is not None]
                centroid.append(round(sum(vals) / len(vals), 3) if vals else None)
        verdicts = {}
        for r in rows:
            units = sum(1 for v in r["slope"] if v is not None)
            if units < 3:
                v = "UNKNOWN-INSUFFICIENT"
            elif is_maj and r["name"] in best:
                v = "MAJORITY-CLUSTER"
            elif is_maj:
                v = "OUTLIER-SUSPECT"
            else:
                v = "UNKNOWN-NO-MAJORITY"
            verdicts[r["name"]] = {"verdict": v, "slope": r["slope"],
                                   "model": r["model"]}
        out[fam] = {"providers": [r["name"] for r in rows],
                    "majority": best if is_maj else [],
                    "plurality": best, "is_majority": is_maj,
                    "centroid_slope": centroid, "verdicts": verdicts}
    return out
