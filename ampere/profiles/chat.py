"""Per-request chat_template_kwargs for a profile's thinking controls (verified against llama-server + the Qwen4 template)."""
def chat_kwargs(profile, reasoning_effort=None, preserve_thinking=False):
    t = profile.get("thinking")
    if not t: return {}
    kw = {}
    if reasoning_effort is not None:
        allowed = t["reasoning_effort"]
        if reasoning_effort not in allowed: raise ValueError(f"reasoning_effort must be one of {allowed}")
        kw["reasoning_effort"] = reasoning_effort
        # the template raises if effort=off while the server default enable_thinking=true is applied
        kw["enable_thinking"] = reasoning_effort != "off"
    if preserve_thinking and t.get("preserve_thinking"): kw["preserve_thinking"] = True
    return kw
