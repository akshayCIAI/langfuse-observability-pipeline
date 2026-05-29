import os
from dotenv import load_dotenv

load_dotenv()

from langfuse import get_client, observe, Evaluation

# ── Langfuse init ──────────────────────────────────────────────────
langfuse = get_client()
assert langfuse.auth_check(), "Langfuse auth failed — check keys/host in .env"
langfuse_url = os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL")
print(f"Connected to Langfuse at {langfuse_url}")

# ── Azure OpenAI init ──────────────────────────────────────────────
from openai import AzureOpenAI

AZURE_ENDPOINT   = os.environ["AZURE_OPENAI_ENDPOINT"]
AZURE_KEY        = os.environ["AZURE_OPENAI_API_KEY"]
AZURE_VERSION    = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
AZURE_DEPLOYMENT = os.environ["AZURE_OPENAI_DEPLOYMENT"]

client = AzureOpenAI(
    azure_endpoint=AZURE_ENDPOINT,
    api_key=AZURE_KEY,
    api_version=AZURE_VERSION,
)

print(f"LLM backend: Azure OpenAI ({AZURE_DEPLOYMENT})")


# ── LLM helper (always traced as a Langfuse generation) ───────────
def llm_chat(messages, *, temperature=0.2, name=None, langfuse_prompt=None) -> str:
    gen_kwargs = dict(#packages a dictionary (gen_kwargs) containing the metadata for Langfuse 
        as_type="generation",
        name=name or "azure-chat",
        model=AZURE_DEPLOYMENT,
        input=messages,
    )
    if langfuse_prompt is not None:
        gen_kwargs["prompt"] = langfuse_prompt

    with langfuse.start_as_current_observation(**gen_kwargs) as gen:#The Context Manager & Live API Call
        resp = client.chat.completions.create(
            model=AZURE_DEPLOYMENT,
            messages=messages,
            temperature=temperature,
        )
        text = resp.choices[0].message.content or ""
        usage = getattr(resp, "usage", None)
        usage_details = None
        if usage:
            usage_details = {
                "input_tokens": getattr(usage, "prompt_tokens", None),
                "output_tokens": getattr(usage, "completion_tokens", None),
            }
        gen.update(output=text, usage_details=usage_details)#Before the function finishes, it updates the active Langfuse observation span with the final generated answer text and the token counts
        return text


# ===================================================================
# PART 1 — Decorator-based tracing
# ===================================================================
print("\nPART 1 — Decorator tracing")


@observe()#child span
def write_story(topic: str) -> str:
    return llm_chat(
        [{"role": "user", "content": f"Write a one-sentence story about {topic}."}],
        name="story-generation",
    )


@observe()#root trace for the entire story pipeline, which includes the write_story span as a child
def story_pipeline(topic: str) -> str:
    return write_story(topic)


print("→", story_pipeline("a debugging robot"))


# ===================================================================
# PART 2 — Manual RAG trace (fix: capture trace_id inside @observe)
# ===================================================================
print("\nPART 2 — Manual RAG trace")

_KB = { # A simple dictionary acting as my database
    "refund": "Refunds are processed within 5-7 business days to the original method.",
    "warranty": "All products carry a 1-year limited manufacturer warranty.",
}


@observe(name="retrieve") #looks at user Q and searches _kn for matching keywords refund or warranty
def retrieve(question: str):
    q = question.lower()
    hits = [v for k, v in _KB.items() if k in q] or list(_KB.values())
    return hits[:2]


@observe(name="rag-pipeline")
def rag_pipeline(question: str) -> str:
    context = "\n".join(retrieve(question))
    return llm_chat(
        [
            {"role": "system", "content": "Answer the question using ONLY the provided context."},
            {"role": "user",   "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
        name="rag-answer",
    )


# Wrapper to capture trace_id while still inside an observed context
rag_trace_id = None


@observe(name="rag-wrapper")#root span for rag process 
def run_rag():
    global rag_trace_id
    answer = rag_pipeline("How long do refunds take?")
    rag_trace_id = langfuse.get_current_trace_id()
    return answer


rag_answer = run_rag()
print("→", rag_answer)


# ===================================================================
# PART 3 — Prompt management
# ===================================================================
print("\nPART 3 — Prompt management")
#The script explicitly creates a prompt template named "support-agent" and uploads it to your Langfuse instance
langfuse.create_prompt(
    name="support-agent",
    type="chat",
    prompt=[
        {"role": "system", "content": "You are a {{tone}} customer-support agent for {{company}}. Be concise."},
        {"role": "user",   "content": "{{question}}"},
    ],
    labels=["production"],
    config={"model": AZURE_DEPLOYMENT, "temperature": 0.2},
)

#Go to the server and fetch whatever version currently has the 'production' label."
prompt = langfuse.get_prompt("support-agent", type="chat")
compiled = prompt.compile(
    tone="friendly",
    company="Acme",
    question="Do you offer express shipping?",
)
print("Compiled prompt:", compiled)


@observe(name="prompt-managed-call")
def answer_with_managed_prompt():
    return llm_chat(compiled, name="support-reply", langfuse_prompt=prompt)


print("→", answer_with_managed_prompt())


# ===================================================================
# PART 4 — Scoring (numeric / categorical / boolean / inline)
# ===================================================================
print("\nPART 4 — Scoring")

#checks if a specific keyword exists inside the AI's response text. If it is present1 or else 0
def keyword_overlap(answer: str, expected_keyword: str) -> float:
    return 1.0 if expected_keyword.lower() in (answer or "").lower() else 0.0


# Attach numeric scores to the RAG trace
if rag_trace_id:
    langfuse.create_score(
        name="groundedness",
        value=keyword_overlap(rag_answer, "5"),
        trace_id=rag_trace_id,
        data_type="NUMERIC",
        comment="Heuristic: mentions the documented refund window.",
    )
    langfuse.create_score(# Attach categorical scores to the RAG trace
        name="user_feedback",
        value="helpful",
        trace_id=rag_trace_id,
        data_type="CATEGORICAL",
    )
    langfuse.create_score(#attach boolean scores to the RAG trace
        name="resolved",
        value=1,
        trace_id=rag_trace_id,
        data_type="BOOLEAN",
    )
    print("  Scores attached to RAG trace:", rag_trace_id)
else:
    print("  Warning: rag_trace_id was not captured; skipping score attachment.")


# Inline scoring inside a span
@observe(name="scored-call")
def scored_call():
    out = llm_chat(
        [{"role": "user", "content": "What is the capital of Japan?"}],
        name="capital-q",
    )
    with langfuse.start_as_current_observation(as_type="span", name="grade") as span:
        span.score(name="correct", value=keyword_overlap(out, "Tokyo"), data_type="NUMERIC")
        span.score_trace(name="trace_quality", value=0.9, data_type="NUMERIC")
    return out


print("→", scored_call(), "(scores attached)")


# ===================================================================
# PART 5 — Datasets & experiments (fix: no custom string id)
# ===================================================================
print("\nPART 5 — Datasets & experiments")

DATASET = "capital-cities-tutorial"
langfuse.create_dataset(name=DATASET, description="Capital-city QA benchmark")

_items = [
    ("What is the capital of France?",  "Paris"),
    ("What is the capital of Germany?", "Berlin"),
    ("What is the capital of Japan?",   "Tokyo"),
    ("What is the capital of Italy?",   "Rome"),
]

for i, (q, a) in enumerate(_items):
    langfuse.create_dataset_item(
        dataset_name=DATASET,
        input={"question": q},
        expected_output=a,
        metadata={"label": f"cap-{i}"},   # metadata instead of custom id
    )


def capital_task(*, item, **kwargs):
    question = item.input["question"] if isinstance(item.input, dict) else item.input
    return llm_chat(
        [{"role": "user", "content": question}],
        name="experiment-answer",
    )


def accuracy(*, input, output, expected_output, metadata=None, **kwargs):
    hit = bool(expected_output) and expected_output.lower() in (output or "").lower()
    return Evaluation(
        name="accuracy",
        value=1.0 if hit else 0.0,
        comment="exact-match contains check",
    )


def conciseness(*, input, output, **kwargs):
    return Evaluation(name="char_length", value=float(len(output or "")))


def mean_accuracy(*, item_results, **kwargs):
    vals = [e.value for r in item_results for e in r.evaluations if e.name == "accuracy"]
    avg = sum(vals) / len(vals) if vals else 0.0
    return Evaluation(name="mean_accuracy", value=avg, comment=f"{avg:.0%} correct")


dataset = langfuse.get_dataset(DATASET)
result = dataset.run_experiment(
    name="capitals-baseline-azure",
    description="Baseline run using Azure OpenAI deployment",
    task=capital_task,
    evaluators=[accuracy, conciseness],
    run_evaluators=[mean_accuracy],
    max_concurrency=4,
)
print(result.format())

# ── Flush & finish ─────────────────────────────────────────────────
langfuse.flush()
print("\nDone! Check your Langfuse dashboard:")
print(f"  {langfuse_url}")
print("  • Tracing  → Parts 1-4 (nested spans & generations)")
print("  • Prompts  → support-agent (versioned)")
print("  • Scores   → groundedness / user_feedback / resolved / trace_quality")
print(f"  • Datasets → {DATASET} experiment run")
