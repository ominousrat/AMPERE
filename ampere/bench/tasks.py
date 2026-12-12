"""Prompt sets by task type for `ampere.bench.ab --prompts <type>` (8 prompts each; the bench cycles them to keep --users N busy).

  prose  explanations and essays: MTP drafts are accepted least here
  code   write new code
  math   step-by-step arithmetic and proofs
  edit   rewrite a given file: the output mostly copies the prompt (n-gram drafting helps)
  long   about 6k tokens of repo text plus a short question: prompt processing dominates
  mixed  prose and long alternating (even index = prose, odd = long): do long prompts stall the users who are generating?
"""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]

PROSE = ["Explain how a transistor works.", "Summarize the causes of the French Revolution.",
         "Describe photosynthesis in C4 plants.", "Write a short story about a lighthouse keeper who finds a message in a bottle.",
         "Explain why the sky is blue to a ten-year-old.", "Compare the economic systems of ancient Rome and ancient China.",
         "Describe the water cycle and how climate change affects it.", "Write a persuasive essay on why cities should plant more trees."]
CODE = ["Write a Python function that parses CSV with quoted fields, with tests.",
        "Write a C function that reverses a singly linked list in place, with a short main() that tests it.",
        "Implement an LRU cache class in Python with get and put in O(1).",
        "Write a Rust program that counts word frequencies in a text file and prints the top 10.",
        "Write a JavaScript debounce function and explain each line in a comment.",
        "Implement binary search over a sorted array in Go, with table-driven tests.",
        "Write a bash script that finds the 5 largest files under a directory, handling spaces in names.",
        "Write a SQL schema for a library (books, members, loans) and a query for overdue loans."]
MATH = ["Compute 347 * 289 step by step.", "Solve for x: 3x^2 - 12x + 9 = 0. Show every step.",
        "Prove that the square root of 2 is irrational.", "What is the sum of the integers from 1 to 1000? Show two different methods.",
        "A train leaves at 9:40 and travels 312 km at 78 km/h. When does it arrive? Show the work.",
        "Find the derivative of f(x) = x^3 * sin(x) and evaluate it at x = 0.",
        "How many ways can 5 people sit around a round table? Explain the reasoning.",
        "Compute the determinant of the matrix [[2, 1, 3], [0, -1, 4], [5, 2, 1]] step by step."]

def edit():
    srcs = [ROOT/"ampere/planner/plan.py", ROOT/"ampere/bench/run.py", ROOT/"tools/gguf_dump.py", ROOT/"ampere/cli.py"]
    asks = ["Rename every local variable `f` to `flags` and change nothing else.", "Add a one-line docstring to every function and change nothing else.",
            "Add type hints to every function signature and change nothing else.", "Replace every double-quoted string with a single-quoted one and change nothing else."]
    return [f"```python\n{srcs[i % 4].read_text()[:3500]}\n```\n\n{asks[(i // 4 + i) % 4]} Output the complete code.\n\n```python\n" for i in range(8)]

def long():
    """About 6k tokens each: different slices of the repo's docs and code, so no two prompts share a prefix."""
    text = "".join(p.read_text() for p in [ROOT/"docs/ARCHITECTURE.md", ROOT/"docs/STATUS.md", ROOT/"README.md"])
    text += "".join(p.read_text() for p in sorted((ROOT/"ampere").rglob("*.py")))
    asks = ["Summarize the text above in five bullet points.", "List every number with a unit (t/s, GiB, MiB) that appears above, with what it measures.",
            "What are the open questions or unfinished items mentioned above?", "Explain the main design decision described above in one paragraph."]
    n, step = 22000, max(1, (len(text) - 22000) // 8)
    return [f"{text[i*step:i*step + n]}\n\n{asks[i % 4]}\n" for i in range(8)]

def mixed():
    return [p for pair in zip(PROSE, long()) for p in pair]

def prompts(kind, chat):
    return {"chat": lambda: chat, "prose": lambda: PROSE, "code": lambda: CODE, "math": lambda: MATH, "edit": edit, "long": long, "mixed": mixed}[kind]()

KINDS = ("chat", "prose", "code", "math", "edit", "long", "mixed")
