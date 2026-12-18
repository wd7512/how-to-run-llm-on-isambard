#!/usr/bin/env python3
"""Check that a served model works for coding agents over the OpenAI chat API (streaming, tools, usage, reasoning).

    python3 scripts/check_agent_api.py --model <served-name> [--base http://localhost:8000/v1] [--out agent_api.json]

Run by node_entry.sh in MODE=check on the head node, against localhost: no other machine is involved. Every check is
a plain HTTP request; nothing a model returns is executed. Each check records what it saw and gets one of three verdicts:
  pass  the API did what an agent needs (for example a streamed tool call that parses);
  fail  it did not (an HTTP error, unparseable tool arguments, missing usage);
  info  a model choice rather than an API property (how many tool calls it made in parallel), recorded only.
Exits 1 if any check fails. Standard library only.
"""
import argparse, json, sys, time, urllib.error, urllib.request

TOOLS = [{
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a text file from the workspace and return its contents.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "File path"}},
                       "required": ["path"]},
    },
}]
FILES = ["README.md", "setup.py", "src/app.py", "tests/test_app.py", "Makefile"]
FAKE_CONTENT = {name: "# %s\nline one\nline two\n" % name for name in FILES}  # what the "tool" returns


def post(base, body, stream, timeout=600):
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        return {"http_status": e.code, "error": e.read().decode(errors="replace")[:500]}
    if not stream:
        data = json.loads(resp.read().decode())
        return {"http_status": resp.status, "body": data, "total_s": round(time.time() - t0, 3)}
    out = {"http_status": resp.status, "content": "", "reasoning": "", "reasoning_fields": set(), "tool_calls": {},
           "finish_reason": None, "usage": None, "model": None, "first_chunk_s": None, "first_content_s": None, "chunks": 0}
    for raw in resp:
        line = raw.decode().strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        chunk = json.loads(payload)
        out["chunks"] += 1
        if out["first_chunk_s"] is None:
            out["first_chunk_s"] = round(time.time() - t0, 3)
        out["model"] = chunk.get("model", out["model"])
        if chunk.get("usage"):
            out["usage"] = chunk["usage"]
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            for field in ("reasoning", "reasoning_content"):
                if delta.get(field):
                    out["reasoning_fields"].add(field)
                    out["reasoning"] += delta[field]
            if delta.get("content"):
                if out["first_content_s"] is None:
                    out["first_content_s"] = round(time.time() - t0, 3)
                out["content"] += delta["content"]
            for tc in delta.get("tool_calls") or []:
                slot = out["tool_calls"].setdefault(tc.get("index", 0), {"id": None, "name": "", "arguments": ""})
                slot["id"] = tc.get("id") or slot["id"]
                fn = tc.get("function") or {}
                slot["name"] += fn.get("name") or ""
                slot["arguments"] += fn.get("arguments") or ""
                if out["first_content_s"] is None:
                    out["first_content_s"] = round(time.time() - t0, 3)
            if choice.get("finish_reason"):
                out["finish_reason"] = choice["finish_reason"]
    out["total_s"] = round(time.time() - t0, 3)
    out["reasoning_fields"] = sorted(out["reasoning_fields"])
    out["tool_calls"] = [out["tool_calls"][k] for k in sorted(out["tool_calls"])]
    return out


def parsed_calls(calls):
    good = []
    for c in calls:
        try:
            args = json.loads(c["arguments"])
        except ValueError:
            return None
        good.append({"id": c["id"], "name": c["name"], "args": args})
    return good


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base", default="http://localhost:8000/v1")
    ap.add_argument("--effort", default="high", help="reasoning_effort sent with every request")
    ap.add_argument("--max-completion-tokens", type=int, default=256000, help="as OpenCode sends")
    ap.add_argument("--out", default="agent_api.json")
    a = ap.parse_args()
    common = {"model": a.model, "reasoning_effort": a.effort, "max_completion_tokens": a.max_completion_tokens}
    stream = {"stream": True, "stream_options": {"include_usage": True}}
    checks = []

    def record(name, verdict, why, seen):
        checks.append({"check": name, "verdict": verdict, "why": why, "seen": seen})
        print("  %-5s %-26s %s" % (verdict.upper(), name, why))

    # 1. Plain reply, not streamed: usage and finish reason are present.
    r = post(a.base, dict(common, messages=[{"role": "user", "content": "Say hello in one sentence."}]), False)
    if r["http_status"] != 200:
        record("hello", "fail", "HTTP %s" % r["http_status"], r)
    else:
        msg, usage = r["body"]["choices"][0]["message"], r["body"].get("usage") or {}
        ok = bool(msg.get("content")) and r["body"]["choices"][0].get("finish_reason") == "stop" and usage.get("completion_tokens")
        record("hello", "pass" if ok else "fail", "finish=%s, %s completion tokens, reasoning in %s" % (
            r["body"]["choices"][0].get("finish_reason"), usage.get("completion_tokens"),
            [f for f in ("reasoning", "reasoning_content") if msg.get(f)]), {"model": r["body"].get("model"), "usage": usage})

    # 2. One streamed tool call that parses, with usage in the final chunk.
    ask_one = [{"role": "system", "content": "You are a coding agent. Use the tools to answer."},
               {"role": "user", "content": "What is on the first line of README.md? Read it with the read_file tool."}]
    r = post(a.base, dict(common, messages=ask_one, tools=TOOLS, **stream), True)
    calls = parsed_calls(r.get("tool_calls", [])) if r["http_status"] == 200 else None
    ok = r["http_status"] == 200 and calls and r["finish_reason"] == "tool_calls" and r["usage"] and all(c["id"] for c in calls)
    record("stream_tool_call", "pass" if ok else "fail", "HTTP %s, %s parsed call(s), finish=%s, usage=%s" % (
        r["http_status"], len(calls) if calls is not None else "unparseable", r.get("finish_reason"), bool(r.get("usage"))),
        {k: r.get(k) for k in ("tool_calls", "finish_reason", "usage", "reasoning_fields", "first_chunk_s", "first_content_s")})

    # 3. Return the tool result, with the earlier reasoning under each field name an agent may echo; the reply must stream.
    if ok:
        for field in ("reasoning", "reasoning_content"):
            history = ask_one + [
                {"role": "assistant", "content": r["content"] or None, field: r["reasoning"],
                 "tool_calls": [{"id": c["id"], "type": "function",
                                 "function": {"name": c["name"], "arguments": json.dumps(c["args"])}} for c in calls]},
            ] + [{"role": "tool", "tool_call_id": c["id"], "content": FAKE_CONTENT.get(c["args"].get("path"), "no such file")}
                 for c in calls]
            r2 = post(a.base, dict(common, messages=history, tools=TOOLS, **stream), True)
            ok2 = r2["http_status"] == 200 and r2.get("finish_reason") in ("stop", "tool_calls") and r2.get("usage")
            record("tool_result_" + field, "pass" if ok2 else "fail", "HTTP %s, finish=%s, prompt tokens %s" % (
                r2["http_status"], r2.get("finish_reason"), (r2.get("usage") or {}).get("prompt_tokens")),
                {k: r2.get(k) for k in ("finish_reason", "usage", "content", "error")})
    else:
        record("tool_result_continuation", "fail", "skipped: no parsed tool call in check 2", {})

    # 4. Parallel tool calls in one streamed reply: every call must parse with its own id; how many is the model's choice.
    ask_many = [{"role": "system", "content": "You are a coding agent. Call tools in parallel when calls are independent."},
                {"role": "user", "content": "Read these five files at once, in parallel, before answering: " + ", ".join(FILES)}]
    r = post(a.base, dict(common, messages=ask_many, tools=TOOLS, **stream), True)
    calls = parsed_calls(r.get("tool_calls", [])) if r["http_status"] == 200 else None
    ids = [c["id"] for c in calls] if calls else []
    ok = r["http_status"] == 200 and calls is not None and len(ids) == len(set(ids)) and all(ids)
    verdict = ("pass" if calls else "info") if ok else "fail"  # no call at all says nothing about the parser
    record("parallel_tool_calls", verdict, "HTTP %s, %s parsed call(s) in one reply, distinct ids=%s" % (
        r["http_status"], len(calls) if calls is not None else "unparseable", len(ids) == len(set(ids))),
        {"paths": [c["args"].get("path") for c in calls or []], "finish_reason": r.get("finish_reason")})
    record("parallel_call_count", "info", "the model made %d call(s) for %d files" % (len(calls or []), len(FILES)), {})

    # 5. Prefix caching: the same long prefix twice; the second request should report cached tokens.
    prefix = "Reference notes for the task follow.\n" + "".join("Note %d: the value of item %d is %d.\n" % (i, i, i * 7) for i in range(3000))
    seen = []
    for attempt in ("cold", "warm-1", "warm-2", "warm-3"):
        msgs = [{"role": "system", "content": prefix}, {"role": "user", "content": "Reply with the single word: ok"}]
        rr = post(a.base, dict(common, messages=msgs, **stream), True)
        u = rr.get("usage") or {}
        seen.append({"attempt": attempt, "http_status": rr["http_status"], "prompt_tokens": u.get("prompt_tokens"),
                     "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"), "first_chunk_s": rr.get("first_chunk_s")})
    # With data-parallel replicas each keeps its own cache, so a warm request can miss: three warm tries show how often.
    cached = [x["cached_tokens"] or 0 for x in seen[1:]]
    record("prefix_cache", "pass" if any(cached) else "info", "warm requests report %s cached of %s prompt tokens; first chunk cold %s s, warm %s s" % (
        cached, seen[1]["prompt_tokens"], seen[0]["first_chunk_s"], [x["first_chunk_s"] for x in seen[1:]]), seen)

    json.dump({"model": a.model, "base": a.base, "effort": a.effort, "max_completion_tokens": a.max_completion_tokens,
               "checks": checks}, open(a.out, "w"), indent=2)
    failed = [c["check"] for c in checks if c["verdict"] == "fail"]
    print("agent API check: %d fail (%s)" % (len(failed), ", ".join(failed) or "none"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
