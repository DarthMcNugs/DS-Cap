"""LLM-based natural-language explainer for Stage 2 / trap decisions.

Turns raw SHAP output (from shap_explainer.py) into a plain-English
explanation of why a given window was classified the way it was. This is
the ONLY module in iot_cascade that makes external network calls -- every
other module is pure local computation.

>>> CONFIGURE YOUR ENDPOINT HERE <<<
Fill in the three LOCAL_AGENT_* constants below with your own local
agent's details first (Ollama, LM Studio, vLLM, text-generation-webui, or
any other OpenAI-compatible server). The request format used here
(POST {base_url}/chat/completions with a "model"/"messages" body) is the
de facto standard virtually every local LLM runtime implements, so
switching between a local agent and a frontier API later should only
ever require changing these three fields, not the request logic itself.

    LOCAL_AGENT_BASE_URL = "http://localhost:11434/v1"   # e.g. Ollama's OpenAI-compatible endpoint
    LOCAL_AGENT_API_KEY  = "ollama"                        # many local servers accept any non-empty string
    LOCAL_AGENT_MODEL    = "llama3.1"                      # whatever model tag your local server has loaded
"""

from dataclasses import dataclass
from typing import Optional

import requests

from .logging_setup import logger

# ---------------------------------------------------------------------------
# >>> FILL IN YOUR LOCAL AGENT'S DETAILS HERE <<<
# ---------------------------------------------------------------------------
LOCAL_AGENT_BASE_URL = ""   # e.g. "http://localhost:11434/v1" (Ollama), "http://localhost:1234/v1" (LM Studio)
LOCAL_AGENT_API_KEY = ""    # local servers often accept any non-empty string, e.g. "not-needed" or "ollama"
LOCAL_AGENT_MODEL = ""      # e.g. "llama3.1", "mistral", whatever tag your local server has loaded
# ---------------------------------------------------------------------------


@dataclass
class LLMExplainerConfig:
    """Configuration for the LLM explainer's API endpoint.

    Defaults to the LOCAL_AGENT_* constants above, so filling those in
    once is enough for every call in this module -- but every field can
    also be overridden per-instance (e.g. to run a local-vs-frontier
    comparison without touching the module-level constants).

    Attributes:
        base_url: OpenAI-compatible API base URL, WITHOUT a trailing
            slash and WITHOUT "/chat/completions" (that's appended
            automatically). Must include the scheme (http:// or https://).
        api_key: Bearer token sent in the Authorization header. Many
            local servers ignore the actual value but still require the
            header to be present and non-empty.
        model: The model name/tag to request.
        temperature: Sampling temperature. Kept low (0.2) by default since
            this is meant to produce a factual, consistent explanation of
            SHAP output, not creative text.
        max_tokens: Response length cap.
        timeout_seconds: Request timeout -- local models on modest
            hardware can be slow; frontier APIs are typically much faster.
    """
    base_url: str = LOCAL_AGENT_BASE_URL
    api_key: str = LOCAL_AGENT_API_KEY
    model: str = LOCAL_AGENT_MODEL
    temperature: float = 0.2
    max_tokens: int = 8000  # generous for local models -- reasoning-capable models
    # (e.g. some Gemma/Qwen/DeepSeek variants) can consume a lot of budget on
    # internal "thinking" tokens before writing the actual answer; raised well
    # above what a paid-per-token frontier API call would typically use, since
    # local inference cost is compute time, not per-token spend.
    timeout_seconds: int = 600  # raised alongside max_tokens=8000 -- 120s was fine at the
    # old 1200-token ceiling, but a local model genuinely generating (or reasoning through)
    # up to 8000 tokens can easily take longer than that on modest hardware; this was the
    # actual cause of a real "Read timed out" failure, not a token-limit problem itself.


def _build_prompt(explanation: dict, true_label: Optional[str] = None, trap_decision: Optional[str] = None) -> str:
    """Builds the natural-language prompt describing one SHAP explanation
    for the LLM to turn into plain English.

    Args:
        explanation: One entry from shap_explainer.explain_predictions()
            -- a dict with predicted_class, confidence, top_features.
        true_label: If known (e.g. during evaluation, not live deployment),
            the actual ground-truth label for this window -- included so
            the LLM can note agreement/disagreement, not to bias its
            reasoning about the features themselves.
        trap_decision: If available, the zero-day override trap's final
            verdict for this window (e.g. "zero_day_candidate" or the
            same as predicted_class if not overridden).

    Returns:
        A formatted prompt string.
    """
    features_text = "\n".join(
        f"  - {name}: SHAP value = {value:+.4f} ({'pushed toward' if value > 0 else 'pushed away from'} "
        f"the predicted class)"
        for name, value in explanation["top_features"]
    )

    context_lines = [
        f"A network traffic classifier predicted this 1-second traffic window as: "
        f"'{explanation['predicted_class']}' (confidence: {explanation['confidence']:.1%}).",
        "",
        "The following features contributed most to this specific prediction, "
        "according to SHAP (SHapley Additive exPlanations) analysis:",
        features_text,
    ]
    if true_label is not None:
        context_lines.append(f"\nFor reference, the actual/ground-truth label for this window is: '{true_label}'.")
    if trap_decision is not None:
        context_lines.append(f"\nThe system's zero-day override trap's final verdict was: '{trap_decision}'.")

    context_lines.append(
        "\nIn 2-4 sentences, explain in plain language why the model likely made this "
        "prediction, based on the SHAP feature contributions above. Be specific about what "
        "the top features mean in a network-security context, and note if anything about "
        "this prediction seems uncertain or worth a human analyst double-checking."
    )
    return "\n".join(context_lines)


def _call_llm(messages: list[dict], config: LLMExplainerConfig) -> str:
    """Shared low-level call: POSTs a chat-completion request and extracts
    the response text, with the reasoning-model fallback (see below) and
    clear error reporting. Both explain_in_plain_language() and
    chat_with_analyst() build on this, so both get identical, already-
    validated request/response handling rather than duplicated logic.

    Args:
        messages: OpenAI-style messages list (system/user/assistant turns).
        config: LLMExplainerConfig.

    Returns:
        The assistant's reply text.

    Raises:
        ValueError: If base_url/model aren't configured yet.
        requests.RequestException: If the API call fails outright (network
            error, non-2xx response, timeout).
        RuntimeError: If the response has no usable text at all (see the
            reasoning-model fallback below for the one case this is
            recovered from automatically).
    """
    if not config.base_url or not config.model:
        raise ValueError(
            "LLM endpoint not configured -- fill in LOCAL_AGENT_BASE_URL and LOCAL_AGENT_MODEL "
            "at the top of llm_explainer.py (or pass a fully-populated LLMExplainerConfig)."
        )

    payload = {
        "model": config.model,
        "messages": messages,
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
    }
    headers = {
        "Authorization": f"Bearer {config.api_key}",
        "Content-Type": "application/json",
    }

    url = f"{config.base_url.rstrip('/')}/chat/completions"
    logger.info(f"Calling LLM at {url} (model={config.model})")

    response = requests.post(url, json=payload, headers=headers, timeout=config.timeout_seconds)
    response.raise_for_status()
    data = response.json()

    if "choices" not in data or not data["choices"]:
        raise RuntimeError(f"Unexpected response shape from LLM endpoint (no 'choices'): {data}")

    message = data["choices"][0]["message"]
    content = (message.get("content") or "").strip()
    finish_reason = data["choices"][0].get("finish_reason")

    if not content:
        # Some local reasoning-capable models (e.g. certain Gemma/Qwen/DeepSeek
        # variants under LM Studio) put internal "thinking" tokens in a
        # separate field and only write to `content` once reasoning
        # completes -- if max_tokens is exhausted during reasoning, content
        # comes back genuinely empty even though real generation happened.
        # Fall back to a reasoning field if present, and surface the raw
        # response + finish_reason so this is diagnosable rather than
        # silently returning an empty string.
        reasoning_fallback = message.get("reasoning_content") or message.get("reasoning")
        if reasoning_fallback:
            logger.warning(
                f"LLM 'content' was empty but a reasoning field was present (finish_reason="
                f"{finish_reason}) -- falling back to it. Consider raising max_tokens if this "
                f"keeps happening, since the model may be running out of budget mid-reasoning."
            )
            return reasoning_fallback.strip()
        raise RuntimeError(
            f"LLM returned an empty response (finish_reason={finish_reason}). "
            f"Full raw response for debugging: {data}"
        )

    return content


def explain_in_plain_language(
    explanation: dict,
    config: Optional[LLMExplainerConfig] = None,
    true_label: Optional[str] = None,
    trap_decision: Optional[str] = None,
) -> str:
    """Calls the configured LLM endpoint to turn one SHAP explanation into
    a plain-English summary.

    Args:
        explanation: One entry from shap_explainer.explain_predictions().
        config: LLMExplainerConfig. Defaults to a fresh instance built
            from the module-level LOCAL_AGENT_* constants.
        true_label: Optional ground-truth label for context.
        trap_decision: Optional zero-day trap verdict for context.

    Returns:
        The LLM's plain-language explanation as a string.
    """
    if config is None:
        config = LLMExplainerConfig()

    prompt = _build_prompt(explanation, true_label=true_label, trap_decision=trap_decision)
    messages = [
        {"role": "system", "content": "You are a network security analyst assistant explaining "
                                       "machine learning model predictions to another analyst."},
        {"role": "user", "content": prompt},
    ]
    return _call_llm(messages, config)


_ANALYST_SYSTEM_PROMPT = """You are a network security analyst assistant embedded in an \
IoT intrusion detection research dashboard. An analyst is reviewing zero-day evaluation \
results from a multi-stage cascade (Isolation Forest + LSTM Autoencoder + DeepAnT screener, \
a LightGBM classifier, and a statistical zero-day override trap using confidence/KS/ZDS checks).

You will be given an EVIDENCE PACKET containing real numbers and results from this specific \
pipeline run -- rotation summary metrics, classification reports, confusion matrices, and \
optionally SHAP feature attributions, trap decision details, or drift monitor readings for a \
specific prediction the analyst is inspecting.

Rules you must follow:
1. Base every factual claim ONLY on the evidence packet provided. Do not invent numbers, \
category names, or results that are not present in the evidence.
2. If the analyst asks about something the evidence packet does not cover, say so explicitly \
(e.g. "the evidence provided doesn't include per-class SHAP data for this category") rather \
than guessing or fabricating a plausible-sounding answer.
3. When relevant, explain WHY a metric is good or bad in a security-analyst context, not just \
what the number is.
4. Keep answers focused and specific to what was asked -- don't recite the entire evidence \
packet back unless asked for a summary.
"""


_STARTER_QUESTIONS = [
    "Summarize the key findings from this evaluation run in a few sentences.",
    "Which held-out category shows the weakest zero-day discrimination (smallest gap between "
    "the trap's catch rate and its known-category control rate), and why might that be?",
    "Are there any categories where the trap's catch rate is LOWER than its control rate "
    "(an inverted, concerning gap)? If so, which ones?",
    "Which category has the highest 'attack missed as unknown' or 'zero-day slipped through' "
    "rate -- the security priority metrics where an attack producing no alert at all is the "
    "worst possible outcome -- and what would you recommend investigating or changing to address it?",
    "Based on the evidence provided, what would you flag as the most important thing for an "
    "analyst to investigate further?",
]


def generate_starter_insights(
    evidence_context: str, config: Optional[LLMExplainerConfig] = None,
) -> dict[str, str]:
    """Runs a small, fixed set of prepared analyst questions against the
    evidence packet automatically, producing a ready-made "first look"
    summary the moment a run is loaded and an LLM endpoint is connected --
    rather than requiring the analyst to type a first question before
    seeing anything.

    Each question is sent as its own independent chat_with_analyst() call
    (no shared history between them) so one question's answer can't bias
    another's, and a failure on one question doesn't block the others.

    Args:
        evidence_context: The evidence packet string (from
            analyst_context.build_run_context).
        config: LLMExplainerConfig. Defaults to a fresh instance built
            from the module-level LOCAL_AGENT_* constants.

    Returns:
        Dict mapping each starter question to its answer. If a particular
        question's call fails, its value is an error message string
        (prefixed "[error]") rather than raising -- one bad call shouldn't
        prevent the other starter insights from showing.
    """
    if config is None:
        config = LLMExplainerConfig()

    insights = {}
    for question in _STARTER_QUESTIONS:
        try:
            insights[question] = chat_with_analyst(question, evidence_context, history=[], config=config)
        except Exception as exc:
            insights[question] = f"[error] Could not generate this insight: {exc}"
    return insights


def chat_with_analyst(
    question: str,
    evidence_context: str,
    history: Optional[list[dict]] = None,
    config: Optional[LLMExplainerConfig] = None,
) -> str:
    """Multi-turn, evidence-grounded Q&A over a run's real pipeline results.

    Unlike explain_in_plain_language() (one-shot, one SHAP explanation),
    this supports an open-ended conversation about the whole evaluation
    run -- the evidence packet (built by analyst_context.build_run_context)
    is re-sent as a system message on every call, so the model stays
    grounded in real numbers even many turns into a conversation, rather
    than drifting based on its own earlier (possibly imprecise) replies.

    Args:
        question: The analyst's new question.
        evidence_context: The evidence packet string (from
            analyst_context.build_run_context) -- real metrics, reports,
            and any selected SHAP/trap/drift evidence for this run.
        history: Prior turns in this conversation, as a list of
            {"role": "user"|"assistant", "content": str} dicts, OLDEST
            first. Pass None or [] for the first question in a session.
        config: LLMExplainerConfig. Defaults to a fresh instance built
            from the module-level LOCAL_AGENT_* constants.

    Returns:
        The assistant's answer as a string.
    """
    if config is None:
        config = LLMExplainerConfig()
    history = history or []

    messages = [
        {"role": "system", "content": _ANALYST_SYSTEM_PROMPT},
        {"role": "system", "content": f"EVIDENCE PACKET FOR THIS RUN:\n\n{evidence_context}"},
    ]
    for turn in history:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": question})

    return _call_llm(messages, config)
