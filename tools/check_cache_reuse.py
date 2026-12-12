#!/usr/bin/env python3
"""Check that a running llama-server reuses the model's own output on the next turn (prompt cache), so only new tokens are processed.

The model is hybrid (recurrent layers): the server can only reuse the cache up to the first token where the next prompt differs from what
is cached; on a mismatch inside the reply it rolls back to the checkpoint taken at the end of the previous prompt and processes the
whole reply again. So the re-rendered history must match the generated tokens exactly.

  python3 tools/check_cache_reuse.py [--port 8080]

Checks: (1) plain chat, (2) tool calls, (3) thinking mode: generated tokens vs the chat template's re-rendering, token for token.
Each turn should report cache_n = previous prompt + reply (minus its last token, which is sampled but never decoded) and prompt_n = only
the new message. Sends a few short requests; on a server with -np 1 they replace the slot's cache (an idle slot is kept in --cache-ram).
"""
import argparse, json, sys, urllib.request

def post(port, path, body):
    r = urllib.request.Request(f"http://localhost:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))

def turns(port, msgs, follow, tools=None, n=3):
    ok = True; prev = None
    for turn in range(n):
        body = dict(messages=msgs, max_tokens=300, temperature=0.7)
        if tools: body["tools"] = tools
        d = post(port, "/v1/chat/completions", body); m = d["choices"][0]["message"]; t = d["timings"]
        reused = turn == 0 or t["cache_n"] >= prev
        ok &= reused
        print(f"  turn {turn}: cache_n={t['cache_n']} prompt_n={t['prompt_n']} predicted_n={t['predicted_n']} "
              f"finish={d['choices'][0]['finish_reason']}{'' if reused else '  <- previous reply NOT reused'}")
        prev = t["cache_n"] + t["prompt_n"] + t["predicted_n"] - 1
        a = {"role": "assistant", "content": m.get("content") or ""}
        if m.get("reasoning_content"): a["reasoning_content"] = m["reasoning_content"]
        if m.get("tool_calls"):
            a["tool_calls"] = m["tool_calls"]; msgs.append(a)
            msgs += [{"role": "tool", "tool_call_id": tc["id"], "content": "ratstation\n"} for tc in m["tool_calls"]]
        else:
            msgs += [a, {"role": "user", "content": follow[turn % len(follow)]}]
    return ok

def thinking(port):
    tok = lambda s: post(port, "/tokenize", {"content": s, "parse_special": True})["tokens"]
    det = lambda ts: post(port, "/detokenize", {"tokens": ts})["content"]
    end = tok("</think>")
    if len(end) != 1: print("  </think> is not a single token; skipped"); return True
    kw = {"enable_thinking": True, "reasoning_effort": "high"}; ok = True
    for q in ["Is 221 prime? Think step by step, then answer in one sentence.", "Write a python one-liner that reverses a string, explain briefly."]:
        msgs = [{"role": "user", "content": q}]
        p1 = post(port, "/apply-template", {"messages": msgs, "chat_template_kwargs": kw})["prompt"]
        tg = post(port, "/completion", {"prompt": p1, "n_predict": 1500, "temperature": 0.0, "cache_prompt": False, "return_tokens": True})["tokens"]
        if end[0] not in tg: print("  no </think> in the reply; skipped"); continue
        i = tg.index(end[0])
        msgs += [{"role": "assistant", "reasoning_content": det(tg[:i]).strip(), "content": det(tg[i + 1:]).strip()}, {"role": "user", "content": "Thanks."}]
        t2 = tok(post(port, "/apply-template", {"messages": msgs, "chat_template_kwargs": kw})["prompt"])
        gen = tok(p1) + tg
        n = next((k for k, (a, b) in enumerate(zip(gen, t2)) if a != b), min(len(gen), len(t2)))
        ok &= n == len(gen)
        print(f"  {len(tg)} generated tokens; re-rendered history matches {n} of {len(gen)}"
              + ("" if n == len(gen) else f"  <- diverges: {det(gen[n-3:n+5])!r} vs {det(t2[n-3:n+5])!r}"))
    return ok

def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0]); a.add_argument("--port", type=int, default=8080); o = a.parse_args()
    pad = "Be precise. " * 150
    print("plain chat:")
    r1 = turns(o.port, [{"role": "system", "content": "You are a helpful assistant. " + pad},
                        {"role": "user", "content": "Write a short python function that checks whether a number is prime, with a docstring."}],
               ["Now add type hints.", "Now add a test."])
    print("tool calls:")
    tools = [{"type": "function", "function": {"name": "read_file", "description": "Read a file from disk", "parameters": {"type": "object",
              "properties": {"path": {"type": "string"}, "max_lines": {"type": "integer"}}, "required": ["path"]}}}]
    r2 = turns(o.port, [{"role": "system", "content": "You are a coding agent. Use tools. " + pad},
                        {"role": "user", "content": "Read /etc/hostname (at most 5 lines) and tell me the host name."}], ["Now read /etc/os-release."], tools)
    print("thinking (template round trip):")
    r3 = thinking(o.port)
    print("OK: the model's output is reused on the next turn" if r1 and r2 and r3 else "FAIL: see the marked lines")
    return 0 if r1 and r2 and r3 else 1

if __name__ == "__main__":
    sys.exit(main())
