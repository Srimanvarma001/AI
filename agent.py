import ollama
import time

history = []

def run_model(label, model, messages, max_tokens=800):
    print(f"[ {label} ]  running", end="", flush=True)
    start = time.time()
    response = ollama.chat(
        model=model,
        messages=messages,
        options={
            "num_predict": max_tokens,
            "temperature": 0.7,
        }
    )
    elapsed = round(time.time() - start, 1)
    print(f" ...  finished  ({elapsed}s)")
    return response["message"]["content"]

def truncate(text, max_chars=600):
    return text[:max_chars] + "..." if len(text) > max_chars else text

print("----------------------------------------")
print("  agent ready — type GO to submit")
print("  type EXIT to quit")
print("----------------------------------------")

while True:
    print()
    print("you:")

    lines = []
    while True:
        line = input()
        if line.strip().upper() == "EXIT":
            print()
            print("session ended.")
            exit()
        if line.strip().upper() == "GO":
            break
        lines.append(line)

    question = "\n".join(lines)
    history.append({"role": "user", "content": question})

    print()
    print("----------------------------------------")

    # step 1 — phi3.5 quick draft, capped at 800 tokens
    first_draft = run_model("phi3.5 draft", "phi3.5", history, max_tokens=800)

    # step 2 — qwen3 refines, only gets truncated draft to keep input small
    refined_answer = run_model("qwen3 refine", "qwen3:4b", [
        {
            "role": "user",
            "content": f"""question: {question}

draft answer to improve: {truncate(first_draft, 600)}

rewrite with corrections. show reasoning steps. give final answer."""
        }
    ], max_tokens=1000)

    # step 3 — qwen3 verifies, only gets the refined answer
    result = run_model("qwen3 verify", "qwen3:4b", [
        {
            "role": "user",
            "content": f"""question: {question}

answer to verify: {truncate(refined_answer, 600)}

rate 1-10. if below 7, rewrite correctly.
if 7 or above, repeat the answer then write APPROVED on the last line."""
        }
    ], max_tokens=1000)

    # pick final answer
    if "APPROVED" in result.upper():
        final = refined_answer
    else:
        final = result

    history.append({"role": "assistant", "content": final})

    print("----------------------------------------")
    print(f"answer: (turn {len(history)//2})")
    print()
    print(final)
    print()
    print("----------------------------------------")