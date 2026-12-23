"""Chat prompts from the GGUF's own Jinja template (rendered like transformers' apply_chat_template), and parsing of
the model's reply into reasoning, content and tool calls (Qwen: <think>...</think>, <tool_call><function=..>; Mistral: [THINK]...[/THINK],
[TOOL_CALLS]name[ARGS]{json})."""
import json, re, uuid
from collections import namedtuple
from datetime import datetime

import jinja2
from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment


class _Generation(Extension):
    """{% generation %}...{% endgeneration %} (transformers' assistant-mask marker): renders its body unchanged"""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.CallBlock(self.call_method("_render"), [], [], body).set_lineno(lineno)

    def _render(self, caller):
        return caller()


def _raise(msg):
    raise jinja2.exceptions.TemplateError(msg)


def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


class ChatTemplate:
    def __init__(self, template, bos="", eos=""):
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[_Generation, "jinja2.ext.loopcontrols"])
        env.filters["tojson"] = _tojson
        env.globals["raise_exception"] = _raise
        env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
        self.t = env.from_string(template)
        self.bos, self.eos = bos, eos

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        return self.t.render(messages=normalize_messages(messages), tools=tools or None, add_generation_prompt=add_generation_prompt,
                             bos_token=self.bos, eos_token=self.eos, **kwargs)


def _parse_args(a):
    """OpenAI clients send tool-call arguments as a JSON string; chat templates expect a dict (llama-server parses too)"""
    if not isinstance(a, str):
        return a
    if not a.strip():
        return {}
    try:
        v = json.loads(a)
    except ValueError:
        return {"arguments": a}   # not JSON: keep the text rather than failing the request
    return v if isinstance(v, dict) else {"arguments": v}


def normalize_messages(messages):
    out = []
    for m in messages or []:
        if isinstance(m, dict) and m.get("tool_calls"):
            m = dict(m); calls = []
            for tc in m["tool_calls"]:
                if isinstance(tc, dict):
                    tc = dict(tc)
                    if isinstance(tc.get("function"), dict):
                        f = dict(tc["function"]); f["arguments"] = _parse_args(f.get("arguments")); tc["function"] = f
                    elif "arguments" in tc:
                        tc["arguments"] = _parse_args(tc["arguments"])
                calls.append(tc)
            m["tool_calls"] = calls
        out.append(m)
    return out


# ------------------------------------------------------------------ loop guard

LOOP_WINDOW = 12   # exchanges looked at


def _exchanges(messages):
    """[(key, answered by tool messages)] per assistant message and everything sent back to it. Call ids are left out
    (new ones every turn), the results are part of the key: polling that returns something new is no loop."""
    out = []; cur = None
    for m in messages:
        if not isinstance(m, dict):
            continue
        if m.get("role") == "assistant":
            calls = [tc.get("function", tc) for tc in m.get("tool_calls") or [] if isinstance(tc, dict)]
            cur = [[m.get("content") or "", [[f.get("name"), _parse_args(f.get("arguments"))] for f in calls]], [], False]
            out.append(cur)
        elif cur is not None:
            cur[1].append([m.get("role"), m.get("content")]); cur[2] = cur[2] or m.get("role") == "tool"
    return [(json.dumps([a, b], sort_keys=True, default=str), tool) for a, b, tool in out if b]


def repeated_exchange(messages):
    """How often the latest exchange (reply + what came back) already happened, if the conversation is stuck, else 0.
    Stuck: twice in a row, or 3 times within LOOP_WINDOW (A B A B A); 3 in a row when a person or a text-only agent
    answers with user messages, because people do ask the same thing twice."""
    if not messages or not isinstance(messages[-1], dict) or messages[-1].get("role") not in ("tool", "user"):
        return 0
    ex = _exchanges(messages)[-LOOP_WINDOW:]
    if not ex:
        return 0
    last, tool = ex[-1]
    run = 0
    for k, _ in reversed(ex):
        if k != last:
            break
        run += 1
    total = sum(k == last for k, _ in ex)
    if tool:
        return total if run >= 2 or total >= 3 else 0
    return run if run >= 3 else 0


def break_loop(messages):
    """-> (messages, n). At temperature 0 a repeated exchange makes the same reply ever more likely, so an agent whose
    tool keeps failing the same way never gets out. If it is stuck (n > 0), a copy with a note on the last message."""
    n = repeated_exchange(messages)
    if not n:
        return messages, 0
    note = (f"\n\n[Note from the server: you have sent this same reply {n} times and got the same result each time. Do not send "
            "it again. Try a different approach, or tell the user what is blocking you.]")
    m = dict(messages[-1]); c = m.get("content")
    m["content"] = c + [{"type": "text", "text": note}] if isinstance(c, list) else (c or "") + note
    return list(messages[:-1]) + [m], n


# ------------------------------------------------------------------ reply parsing

THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
TC_OPEN, TC_CLOSE = "<tool_call>", "</tool_call>"
# opens: the model starts its reasoning itself (Qwen's prompt already ends in <think>)
Format = namedtuple("Format", "think_open think_close tool_open opens")
QWEN = Format(THINK_OPEN, THINK_CLOSE, TC_OPEN, False)
MISTRAL = Format("[THINK]", "[/THINK]", "[TOOL_CALLS]", True)


def reply_format(template):
    return MISTRAL if template and MISTRAL.tool_open in template and MISTRAL.think_open in template else QWEN


_FUNC = re.compile(r"<function=([^>\n]+)>\s*(.*?)\s*</function>", re.S)
_PARAM = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


def _param_value(v, schema_type=None):
    if schema_type == "string":
        return v
    try:
        return json.loads(v)
    except (ValueError, TypeError):
        return v


def parse_tool_calls(text, tools=None):
    """<tool_call><function=name><parameter=p>v</parameter></function></tool_call> (also a JSON body) -> OpenAI tool_calls"""
    types = {}
    for t in tools or []:
        f = t.get("function", t)
        props = (f.get("parameters") or {}).get("properties") or {}
        types[f.get("name")] = {k: (v or {}).get("type") for k, v in props.items()}
    calls = []

    def add(name, args):
        calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function", "function": {"name": name, "arguments": args}})
    if text.startswith(MISTRAL.tool_open):
        for blk in text.split(MISTRAL.tool_open)[1:]:
            name, sep, args = blk.partition("[ARGS]")
            try:
                if sep and name.strip():
                    add(name.strip(), json.dumps(json.JSONDecoder().raw_decode(args.strip())[0], ensure_ascii=False))
            except ValueError:   # cut off or not JSON: shown as text
                continue
        return calls
    for blk in re.findall(r"<tool_call>(.*?)(?:</tool_call>|$)", text, re.S):
        m = _FUNC.search(blk)
        if m:
            name = m.group(1).strip()
            args = {k.strip(): _param_value(v, types.get(name, {}).get(k.strip())) for k, v in _PARAM.findall(m.group(2))}
        else:
            try:
                j = json.loads(blk.strip())
                name, args = j.get("name"), j.get("arguments", {})
            except ValueError:
                continue
        add(name, json.dumps(args, ensure_ascii=False))
    return calls


def split_reply(text, thinking, fmt=QWEN):
    """-> (reasoning, content, tool_calls_text). thinking: the prompt ended inside an open <think> block."""
    reasoning = ""
    if thinking:
        i = text.find(fmt.think_close)
        if i < 0:
            return text.strip(), "", ""
        reasoning, text = text[:i], text[i + len(fmt.think_close):]
    elif text.lstrip().startswith(fmt.think_open):   # a model that opens its own block
        t = text.lstrip()[len(fmt.think_open):]
        i = t.find(fmt.think_close)
        if i >= 0:
            reasoning, text = t[:i], t[i + len(fmt.think_close):]
        elif fmt.opens:
            return t.strip(), "", ""
    j = text.find(fmt.tool_open)
    tc = ""
    if j >= 0:
        tc, text = text[j:], text[:j]
    return reasoning.strip(), text.strip(), tc


class StreamSplitter:
    """Streaming version of split_reply: routes text pieces to 'reasoning' or 'content', holds back tool calls."""
    def __init__(self, thinking, fmt=QWEN):
        self.fmt = fmt
        self.state = "reasoning" if thinking else "start" if fmt.opens else "content"   # start: the reasoning may still open
        self.hold = ""          # text that may be the start of a marker
        self.tool = ""          # everything from <tool_call> on
        self.lead = True        # strip leading whitespace of each part

    def _emit(self, kind, s, out):
        if self.lead:
            s = s.lstrip()
            if not s:
                return
            self.lead = False
        out.append((kind, s))

    def push(self, s):
        out = []
        if self.state == "tool":
            self.tool += s
            return out
        buf = self.hold + s; self.hold = ""
        if self.state == "start":
            t = buf.lstrip()
            if len(t) < len(self.fmt.think_open) and self.fmt.think_open.startswith(t):
                self.hold = buf
                return out
            if t.startswith(self.fmt.think_open):
                self.state, buf = "reasoning", t[len(self.fmt.think_open):]
            else:
                self.state = "content"
        while buf:
            marker = self.fmt.think_close if self.state == "reasoning" else self.fmt.tool_open
            i = buf.find(marker)
            if i >= 0:
                self._emit(self.state, buf[:i], out)
                buf = buf[i + len(marker):]
                if self.state == "reasoning":
                    self.state = "content"; self.lead = True
                else:
                    self.state = "tool"; self.tool = marker + buf
                    return out
                continue
            # keep a possible marker prefix at the end
            k = 0
            for n in range(min(len(marker) - 1, len(buf)), 0, -1):
                if marker.startswith(buf[-n:]):
                    k = n; break
            self._emit(self.state, buf[:len(buf) - k], out) if len(buf) > k else None
            self.hold = buf[len(buf) - k:]
            break
        return out

    def finish(self):
        out = []
        if self.hold and self.state != "tool":
            self._emit("content" if self.state == "start" else self.state, self.hold, out)
        self.hold = ""
        return out
