"""
RAG Evaluation Module — RAGAS-style metrics implemented with local Ollama
Metrics: Faithfulness, Answer Relevancy, Context Precision, Context Recall
"""

import re
import httpx
import asyncio
from typing import List, Optional
from dataclasses import dataclass, field

OLLAMA_BASE_URL = "http://localhost:11434"

# ── Data class for one evaluation sample ─────────────────────────────────────
@dataclass
class EvalSample:
    question: str
    answer: str
    contexts: List[str]           # retrieved chunks
    ground_truth: Optional[str] = None  # only needed for Context Recall

@dataclass
class EvalResult:
    faithfulness: float           # 0–1: is answer grounded in context?
    answer_relevancy: float       # 0–1: does answer address the question?
    context_precision: float      # 0–1: are retrieved chunks actually relevant?
    context_recall: Optional[float] = None  # 0–1: does context cover ground truth?
    faithfulness_detail: str = ""
    relevancy_detail: str = ""
    precision_detail: str = ""
    recall_detail: str = ""

# ── LLM helper ────────────────────────────────────────────────────────────────
async def llm(model: str, prompt: str, system: str = "") -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    async with httpx.AsyncClient(timeout=120.0) as client:
        r = await client.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={"model": model, "messages": messages, "stream": False},
        )
        r.raise_for_status()
        return r.json()["message"]["content"].strip()

def parse_score(text: str) -> float:
    """Extract a 0-1 or 0-10 score from LLM output and normalize to 0-1."""
    # Look for patterns like "Score: 0.8", "8/10", "0.75", "8 out of 10"
    patterns = [
        r"score[:\s]+([0-9]*\.?[0-9]+)\s*/\s*10",  # X/10
        r"score[:\s]+([0-9]*\.?[0-9]+)",             # Score: X
        r"([0-9]*\.?[0-9]+)\s*/\s*10",               # X/10 without prefix
        r"([0-9]*\.?[0-9]+)\s+out\s+of\s+10",        # X out of 10
        r"\b([0-9]*\.?[0-9]+)\b",                     # bare number fallback
    ]
    for pattern in patterns:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            val = float(m.group(1))
            if val > 1.0:          # assume 0-10 scale
                val = val / 10.0
            return min(max(val, 0.0), 1.0)
    return 0.5  # neutral fallback if parsing fails

# ── Metric 1: Faithfulness ─────────────────────────────────────────────────
# "Is every claim in the answer supported by the retrieved context?"
# Method: extract statements from answer → verify each against context
async def evaluate_faithfulness(sample: EvalSample, model: str) -> tuple[float, str]:
    context_str = "\n\n".join(sample.contexts)

    # Step 1: Extract factual statements from the answer
    statements_raw = await llm(
        model,
        f"""Break the following answer into individual factual statements.
Return each statement on a new line, numbered. No preamble.

Answer:
{sample.answer}""",
        system="You are a precise text analyst. Extract factual statements only."
    )

    # Step 2: Verify each statement against context
    verdict_raw = await llm(
        model,
        f"""For each statement below, decide if it is SUPPORTED or NOT SUPPORTED by the context.
Reply with a numbered list: "1. SUPPORTED" or "1. NOT SUPPORTED"

Context:
{context_str}

Statements:
{statements_raw}""",
        system="You are a strict fact-checker. Only mark SUPPORTED if the context explicitly contains the information."
    )

    # Parse verdicts
    supported = len(re.findall(r"SUPPORTED", verdict_raw, re.IGNORECASE))
    not_supported = len(re.findall(r"NOT SUPPORTED", verdict_raw, re.IGNORECASE))
    total = supported + not_supported

    if total == 0:
        return 0.5, "Could not parse statements"

    score = supported / total
    detail = f"{supported}/{total} statements supported by context"
    return round(score, 3), detail

# ── Metric 2: Answer Relevancy ─────────────────────────────────────────────
# "Does the answer actually address what was asked?"
# Method: ask LLM to generate N questions the answer would answer, compare to original
async def evaluate_answer_relevancy(sample: EvalSample, model: str) -> tuple[float, str]:
    # Generate 3 questions that the answer would be a good response to
    gen_questions_raw = await llm(
        model,
        f"""Given this answer, generate 3 questions that this answer would be a perfect response to.
Return only the questions, one per line, no numbering.

Answer:
{sample.answer}""",
        system="You are evaluating an answer. Generate questions it answers well."
    )

    gen_questions = [q.strip() for q in gen_questions_raw.strip().split("\n") if q.strip()][:3]

    if not gen_questions:
        return 0.5, "Could not generate comparison questions"

    # Score similarity between each generated question and the original
    scores = []
    for gq in gen_questions:
        score_raw = await llm(
            model,
            f"""Rate the semantic similarity between these two questions on a scale of 0 to 10.
Only reply with a number.

Question 1: {sample.question}
Question 2: {gq}""",
            system="You are a semantic similarity scorer. Reply with a single number 0-10."
        )
        scores.append(parse_score(score_raw))

    avg = sum(scores) / len(scores) if scores else 0.5
    detail = f"Avg similarity across {len(scores)} generated questions"
    return round(avg, 3), detail

# ── Metric 3: Context Precision ────────────────────────────────────────────
# "How many of the retrieved chunks are actually relevant to the question?"
async def evaluate_context_precision(sample: EvalSample, model: str) -> tuple[float, str]:
    relevant_count = 0
    verdicts = []

    for i, ctx in enumerate(sample.contexts):
        verdict_raw = await llm(
            model,
            f"""Is the following context passage relevant to answering the question?
Reply with YES or NO only.

Question: {sample.question}

Context passage:
{ctx[:600]}""",
            system="You are evaluating retrieval quality. Reply YES or NO only."
        )
        is_relevant = "yes" in verdict_raw.lower()
        if is_relevant:
            relevant_count += 1
        verdicts.append("✓" if is_relevant else "✗")

    total = len(sample.contexts)
    score = relevant_count / total if total > 0 else 0.0
    detail = f"{relevant_count}/{total} chunks relevant [{' '.join(verdicts)}]"
    return round(score, 3), detail

# ── Metric 4: Context Recall ───────────────────────────────────────────────
# "Does the retrieved context contain the information needed to answer correctly?"
# Requires a ground truth answer for comparison
async def evaluate_context_recall(sample: EvalSample, model: str) -> tuple[float, str]:
    if not sample.ground_truth:
        return None, "No ground truth provided"

    context_str = "\n\n".join(sample.contexts)

    score_raw = await llm(
        model,
        f"""Given the ground truth answer and the retrieved context, rate on a scale of 0-10:
"How completely does the retrieved context cover the information in the ground truth?"

Ground truth answer:
{sample.ground_truth}

Retrieved context:
{context_str[:1200]}

Reply with a number 0-10 only.""",
        system="You are evaluating how well retrieved context supports the ground truth. Reply with a single number."
    )

    score = parse_score(score_raw)
    detail = "Context coverage of ground truth"
    return round(score, 3), detail

# ── Full evaluation runner ─────────────────────────────────────────────────
async def evaluate_sample(sample: EvalSample, model: str) -> EvalResult:
    """Run all 4 metrics on a single QA sample. Runs metrics in parallel."""
    tasks = [
        evaluate_faithfulness(sample, model),
        evaluate_answer_relevancy(sample, model),
        evaluate_context_precision(sample, model),
        evaluate_context_recall(sample, model),
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    def safe(r, default=0.5):
        if isinstance(r, Exception):
            return default, str(r)
        return r

    f_score, f_detail = safe(results[0])
    r_score, r_detail = safe(results[1])
    p_score, p_detail = safe(results[2])
    c_result = safe(results[3], (None, "Error"))
    c_score, c_detail = c_result if isinstance(c_result, tuple) else (None, "Error")

    return EvalResult(
        faithfulness=f_score,
        answer_relevancy=r_score,
        context_precision=p_score,
        context_recall=c_score,
        faithfulness_detail=f_detail,
        relevancy_detail=r_detail,
        precision_detail=p_detail,
        recall_detail=c_detail,
    )

# ── Batch evaluation ────────────────────────────────────────────────────────
async def evaluate_batch(samples: List[EvalSample], model: str) -> dict:
    """Evaluate multiple samples and return aggregated scores."""
    all_results = []
    for s in samples:
        result = await evaluate_sample(s, model)
        all_results.append(result)

    def avg(vals):
        valid = [v for v in vals if v is not None]
        return round(sum(valid) / len(valid), 3) if valid else None

    return {
        "per_sample": all_results,
        "aggregate": {
            "faithfulness":      avg([r.faithfulness for r in all_results]),
            "answer_relevancy":  avg([r.answer_relevancy for r in all_results]),
            "context_precision": avg([r.context_precision for r in all_results]),
            "context_recall":    avg([r.context_recall for r in all_results]),
        }
    }
