#!/usr/bin/env python3
"""Self-generated chat calibration text for expert pruning (tools/expert_stats.cpp, tools/prune_experts.py).

Sends a fixed, varied prompt set to a running llama-server (OpenAI API), then renders each (prompt, reply, reasoning) through the
model's own chat template (/apply-template) so the calibration text has the exact token stream the model sees in chat use.

  python3 tools/gen_calib_chat.py --port 8080 --out calib_chat.txt [--max-tokens 768] [--parallel 8] [--reps 1]

Half the prompts run with thinking (reasoning_effort=low), half without. Output: conversations separated by blank lines.
"""
import argparse, json, random, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

PROMPTS = [
    # code
    "Write a Python function that merges overlapping intervals and explain its complexity.",
    "Implement an LRU cache in C++ with O(1) get and put. Include a short usage example.",
    "Explain the difference between Rust's Box, Rc and Arc with code examples.",
    "Write a bash script that finds the 10 largest files under a directory, excluding .git folders.",
    "Here is a bug: my JavaScript fetch in a loop returns results out of order. Show how to fix it with Promise.all.",
    "Write a SQL query that returns, for each customer, their three most recent orders. Tables: customers(id,name), orders(id,customer_id,created_at,total).",
    "Implement binary search in Go and write table-driven tests for it.",
    "Refactor this Python into idiomatic code:\n\nresult = []\nfor i in range(len(items)):\n    if items[i] != None:\n        if items[i] > 0:\n            result.append(items[i] * 2)\n",
    "Write a minimal HTTP server in Node.js without frameworks that serves JSON at /health.",
    "Explain what a race condition is and show one in C with pthreads, then fix it.",
    "Write a TypeScript type that makes all nested properties of an object optional (DeepPartial) and explain it.",
    "Write a CUDA kernel that adds two vectors and the host code to launch it.",
    "Give a Dockerfile for a Python FastAPI app with a multi-stage build and a non-root user.",
    "Explain git rebase vs merge, and when to use interactive rebase.",
    "Write a regex that validates IPv4 addresses and explain each part.",
    "Implement Dijkstra's algorithm in Java using a priority queue.",
    "What does this C code print and why?\n\nint a[3] = {1,2,3};\nint *p = a;\nprintf(\"%d %d\\n\", *p++, *++p);",
    "Write a Python asyncio program that downloads 20 URLs with at most 5 concurrent requests.",
    "Design a REST API for a todo app: endpoints, status codes and JSON shapes.",
    "Write a React component with a debounced search input that queries an API.",
    "Explain how a hash map handles collisions; implement open addressing in C.",
    "Write a Haskell function for the Fibonacci sequence using lazy lists, then explain laziness.",
    "Convert this loop to numpy vectorized code: for i in range(n): out[i] = a[i]*b[i] + c[i]**2",
    "Write unit tests with pytest for a function parse_duration('1h30m') -> 5400.",
    "How do I profile a slow Python program? Give concrete tools and commands.",
    # math / reasoning
    "Prove that the square root of 2 is irrational.",
    "A train leaves at 9:00 at 80 km/h, another at 10:00 from the same station at 120 km/h. When does the second catch up?",
    "Solve the integral of x * e^(2x) dx step by step.",
    "What is the probability of getting at least one six in four rolls of a fair die? Explain.",
    "Explain eigenvalues and eigenvectors intuitively, with a 2x2 example.",
    "If 3 painters paint 3 walls in 3 hours, how long do 9 painters need for 9 walls? Explain.",
    "Derive the formula for the sum of a geometric series.",
    "Explain Bayes' theorem with a medical test example where the disease prevalence is 1%.",
    "Find all real solutions of x^4 - 5x^2 + 4 = 0.",
    "Explain big-O notation and rank: n log n, n^2, 2^n, log n, n!.",
    "A logic puzzle: three boxes are labeled apples, oranges, mixed, all labels wrong. How many fruits must you draw to fix the labels?",
    "Compute the determinant of [[2,1,3],[0,4,1],[5,2,0]] and show the steps.",
    "Explain the Monty Hall problem and why switching wins.",
    # knowledge / explanation
    "Explain how vaccines train the immune system, for a high school student.",
    "Summarize the causes of the First World War in five bullet points.",
    "How does a transformer neural network work? Explain attention simply.",
    "What is the difference between weather and climate?",
    "Explain how TCP establishes a connection and handles packet loss.",
    "Why is the sky blue and sunsets red?",
    "Compare nuclear fission and fusion as energy sources.",
    "Explain inflation and how central banks try to control it.",
    "What happened during the French Revolution? Give a timeline of key events.",
    "Explain photosynthesis, including the light and dark reactions.",
    "How do black holes form, and what is the event horizon?",
    "Explain the CAP theorem with real database examples.",
    "What are the main differences between Buddhism and Hinduism?",
    "Describe how a bill becomes law in the United States.",
    "Explain how GPS determines your position.",
    "What is CRISPR and what are its ethical concerns?",
    "Explain mixture-of-experts language models and why they are efficient.",
    # writing / creative
    "Write a short story (300 words) about a lighthouse keeper who receives a letter from the future.",
    "Write a haiku sequence about autumn in a city.",
    "Draft a polite email to my landlord asking to fix a broken heater.",
    "Write a product description for a minimalist mechanical keyboard.",
    "Write a cover letter for a junior data analyst position.",
    "Write a limerick about a cat who learns to code.",
    "Write a persuasive paragraph arguing for four-day work weeks.",
    "Rewrite this sentence to be more concise: 'In light of the fact that we are currently experiencing delays, it is possible that the shipment may arrive later than originally anticipated.'",
    "Write dialogue between a detective and a suspect in a noir style.",
    "Create a weekly meal plan for a vegetarian on a budget.",
    "Write a speech for a best man at a wedding, warm and funny, 200 words.",
    "Give me ten creative names for a coffee shop with a space theme.",
    # multilingual
    "Erkläre mir bitte, wie eine Wärmepumpe funktioniert.",
    "Schreibe eine kurze Geschichte über einen Roboter, der Gärtner werden möchte.",
    "Explique-moi la différence entre le passé composé et l'imparfait avec des exemples.",
    "¿Cuáles son los beneficios de aprender un segundo idioma?",
    "请用简单的语言解释什么是区块链。",
    "日本の四季について短い文章を書いてください。",
    "Объясни, как работает квантовый компьютер, простыми словами.",
    "Spiega la ricetta tradizionale della carbonara.",
    "Translate into German, French and Spanish: 'The meeting has been moved to Thursday afternoon.'",
    "O que é inteligência artificial e como ela é usada no dia a dia?",
    "한국어로 자기소개 예시를 써 주세요.",
    "Wat zijn de voordelen van fietsen in de stad?",
    # agentic / structured
    "Return a JSON object describing three fictional employees with name, role, skills (array) and start_date.",
    "Convert this CSV to a markdown table:\nname,age,city\nAnna,31,Berlin\nLuis,27,Madrid\nMei,35,Taipei",
    "Plan a 3-day trip to Rome: day-by-day itinerary with times.",
    "I have a Linux server that is running out of disk space. Walk me through diagnosing it step by step.",
    "Extract all dates and amounts from: 'Invoice 4411 issued 2024-03-02 for $1,250.00, due 2024-04-01; late fee $35 after 2024-04-15.'",
    "Write a YAML GitHub Actions workflow that runs pytest on Python 3.11 and 3.12.",
    "Classify these reviews as positive, negative or neutral: 1) 'Great battery life.' 2) 'Broke after a week.' 3) 'It is a phone.'",
    "Act as a Linux terminal. I type: ls -la /etc | head -5. Reply with the plausible output only.",
    "Create a study plan to learn linear algebra in 6 weeks.",
    "Compare PostgreSQL and MongoDB for an e-commerce backend in a table.",
    "Give step-by-step instructions to set up SSH key authentication.",
    "Write a function-calling style plan: the user wants the weather in Paris and to book a table for two at 8pm.",
    # conversation / advice
    "I feel unmotivated to study. Any practical advice?",
    "How do I politely say no to extra work from my boss?",
    "What should I consider when buying a used car?",
    "Explain like I'm five: why do we need to sleep?",
    "My sourdough is too dense. What could be wrong?",
    "What are good habits for long-term financial health?",
    "Tell me a fun fact about octopuses and explain why it is true.",
    "Help me prepare for a job interview for a software engineer role: list likely questions and good answers.",
    "Is it better to rent or buy a home? Discuss trade-offs.",
    "Give me a beginner workout routine with no equipment.",
]

def post(url, body, timeout=900):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def one(base, i, prompt, think, max_tokens):
    kw = {"enable_thinking": True, "reasoning_effort": "low"} if think else {"enable_thinking": False, "reasoning_effort": "off"}
    msgs = [{"role": "user", "content": prompt}]
    r = post(f"{base}/v1/chat/completions", {"messages": msgs, "max_tokens": max_tokens, "temperature": 0.7, "top_p": 0.9,
                                            "chat_template_kwargs": kw, "seed": i})
    m = r["choices"][0]["message"]
    a = {"role": "assistant", "content": m.get("content") or ""}
    if m.get("reasoning_content"): a["reasoning_content"] = m["reasoning_content"]
    t = post(f"{base}/apply-template", {"messages": msgs + [a], "chat_template_kwargs": kw})
    return t["prompt"], r["usage"]["completion_tokens"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080); ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=768); ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--prompts", help="file with one prompt per line (\\n for newlines) instead of the built-in set")
    a = ap.parse_args()
    global PROMPTS
    if a.prompts:
        PROMPTS = [l.rstrip("\n").replace("\\n", "\n") for l in open(a.prompts) if l.strip()]
    base = f"http://127.0.0.1:{a.port}"
    jobs = [(r * len(PROMPTS) + i, p, (i + r) % 2 == 0) for r in range(a.reps) for i, p in enumerate(PROMPTS)]
    random.Random(0).shuffle(jobs)
    n_tok = 0
    with ThreadPoolExecutor(a.parallel) as ex, open(a.out, "w") as f:
        for k, (text, n) in enumerate(ex.map(lambda j: one(base, *j, a.max_tokens), jobs)):
            f.write(text + "\n\n"); f.flush(); n_tok += n
            print(f"{k + 1}/{len(jobs)} conversations, {n_tok} generated tokens", file=sys.stderr, flush=True)

if __name__ == "__main__":
    main()
