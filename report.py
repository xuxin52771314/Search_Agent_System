import json
from statistics import mean

from datasets_aa import SIZES
from key_guard import check_output


def write(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(check_output(json.dumps(obj, indent=2, ensure_ascii=False)))
    temp.replace(path)


def summary(root):
    manifest = json.loads((root / "manifest.json").read_text())
    result = {}
    prices = manifest["prices"]
    for name, config in manifest["providers"].items():
        rows = []
        scores = {}
        for suite, ids in manifest["tasks"].items():
            batch = []
            for item in ids:
                path = root / name / (item + ".json")
                if path.exists():
                    row = json.loads(path.read_text())
                    if "score" in row:
                        batch.append(row)
            if len(batch) == len(ids):
                scores[suite] = mean(r["score"] for r in batch) * 100
            rows.extend(batch)
        counts = [sum(e["tool"] == "web_search" for e in r["trace"]) for r in rows]
        calls = [e for r in rows for e in r["trace"] if e["tool"] == "web_search"]
        complete = len(rows) == sum(map(len, manifest["tasks"].values()))
        index = mean(scores.values()) if set(scores) == set(SIZES) else None
        metrics = result[name] = {
            "completed": len(rows),
            "scores": scores,
            "index": index,
        }
        if not complete:
            continue

        def avg(fn, rows=rows, scores=scores):
            return mean(mean(fn(r) for r in rows if r["suite"] == s) for s in scores)

        queries = avg(lambda r: sum(x["tool"] == "web_search" for x in r["trace"]))
        search_s = avg(
            lambda r: sum(x["seconds"] for x in r["trace"] if x["tool"] == "web_search")
        )
        inp = avg(lambda r: r["input_tokens"])
        cached = avg(lambda r: r["cached_estimate"])
        out = avg(lambda r: r["reasoning_tokens"] + r["answer_tokens"])
        model = None
        if all(prices[k] is not None for k in ("input", "cached", "output")):
            model = (
                (inp - cached) * prices["input"]
                + cached * prices["cached"]
                + out * prices["output"]
            ) / 1000
        fee = (config or {}).get("usd_per_1k")
        search = 0 if not any(counts) else queries * fee if fee is not None else None
        metrics.update(
            searches=queries,
            search_s=search_s,
            wall_s=avg(lambda r: r["seconds"]),
            estimated_s=search_s + out / prices["output_tps"]
            if prices["output_tps"]
            else None,
            query_s=mean(c["seconds"] for c in calls) if calls else None,
            input_tokens=inp,
            output_tokens=out,
            model_usd_1k=model,
            search_usd_1k=search,
            total_usd_1k=search + model if None not in (search, model) else None,
            no_submission=sum(not r["submitted"] for r in rows),
        )
    base = result.get("baseline", {}).get("index")
    lines = [
        "# Search Index · 公开代理评测",
        "",
        "模型 " + manifest["model"] + " · 每项 pass@1 · 非 AA 官方成绩",
        "",
        " | ".join(f"{k} × {len(v)}" for k, v in manifest["tasks"].items()),
        "",
        "|配置|完成题数|DeepSearchQA|BrowseComp|Omni|指数|提升|搜索/题|实测秒/题|估算秒/题|美元/千题|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in result.items():
        r["lift"] = r["index"] - base if None not in (base, r["index"]) else None
        nums = [r["scores"].get(k) for k in SIZES] + [
            r.get(k)
            for k in (
                "index",
                "lift",
                "searches",
                "wall_s",
                "estimated_s",
                "total_usd_1k",
            )
        ]
        lines.append(
            f"|{name}|{r['completed']}|"
            + "|".join("N/A" if v is None else f"{v:.2f}" for v in nums)
            + "|"
        )
    lines += ["", "缺题、未选题集或未设置计价参数的指标显示 N/A。实测耗时不含裁判。"]
    write(root / "summary.json", result)
    (root / "report.md").write_text(check_output("\n".join(lines) + "\n"))
    print("\n".join(lines))
    return result
