from __future__ import annotations
import logging
from functools import lru_cache
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel
from package.app.settings import settings

logger = logging.getLogger(__name__)

_DEFAULT_MODELS: dict[str, str] = {
    "openrouter": "nvidia/nemotron-3-ultra-550b-a55b:free",
    "openai": "gpt-4o-mini",
    "ollama": "llama3.2:1b",
}


def _litellm_model_name(model: str, provider: str) -> str:
    """Return the LiteLLM model identifier for the configured provider."""
    model = str(model or "").strip()
    if not model:
        raise ValueError("A model name is required for every Auto Router tier")

    if provider == "ollama":
        if model.startswith(("ollama/", "ollama_chat/")):
            return model
        return f"ollama_chat/{model}"

    if model.startswith(f"{provider}/"):
        return model
    return f"{provider}/{model}"


def _answer_reasoning_mode() -> str:
    """Prefer the current answer setting while preserving the legacy env name."""
    return str(
        getattr(settings, "ANSWER_REASONING_MODE", "")
        or getattr(settings, "OPENROUTER_REASONING_EFFORT", "")
        or ""
    ).strip().lower()


def _openrouter_reasoning_extra_body(mode: str) -> dict | None:
    """Return the OpenRouter reasoning extra_body dict for the given mode, or None.

    OpenRouter reasoning effort is model-dependent; the effort name does not map to
    a universal percentage of the completion-token budget. ``exclude`` only controls
    whether reasoning text is returned. It does not guarantee reasoning tokens stop
    consuming the completion budget. Unsupported effort values may be rejected by
    the selected model/provider; an empty or unrecognised value leaves provider defaults.
    """
    if mode == "none":
        return {"reasoning": {"effort": "none"}}
    if mode == "off":
        return {"reasoning": {"exclude": True}}
    if mode in {"low", "medium", "high"}:
        return {"reasoning": {"effort": mode}}
    return None


def _build_auto_router_llm() -> "BaseChatModel" | Any:
    """Build the LangChain adapter for LiteLLM's local heuristic Auto Router.

    The Router classifies each invocation locally and chooses one of the three
    configured tier deployments. It does not make an extra classifier LLM call.

    NOTE: The answer router receives the assembled answer prompt and may route
    based on its overall size and contents. Its routing decision is independent
    of the dedicated planner model. For reasoning-enabled answer models, prefer
    a provider-supported low/none reasoning setting or a suitable non-reasoning
    deployment; `reasoning.exclude` only hides reasoning text and does not itself
    guarantee that reasoning tokens stop consuming the completion budget.
    """
    from litellm import Router
    from langchain_litellm import ChatLiteLLMRouter

    provider = settings.LLM_PROVIDER.strip().lower()
    api_key = settings.LLM_API_KEY

    if provider not in {"openrouter", "openai", "ollama"}:
        raise ValueError(
            f"LiteLLM Auto Router does not support configured provider {provider!r} "
            "in this WhiteLotusAI adapter. Use openrouter, openai, or ollama."
        )

    if provider in {"openrouter", "openai"} and not api_key:
        raise ValueError(
            "LLM_API_KEY is required when AUTO_ROUTER_ENABLED=true "
            f"with LLM_PROVIDER={provider}."
        )

    # ANSWER_REASONING_MODE applies to answer-generation deployments only.
    # The planner uses its own LLM instance (PLANNER) and is not affected.
    _reasoning_extra_body: dict | None = None
    if provider == "openrouter":
        _reasoning_extra_body = _openrouter_reasoning_extra_body(
            _answer_reasoning_mode()
        )

    def deployment(alias: str, configured_model: str) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": _litellm_model_name(configured_model, provider),
            "timeout": settings.LLM_TIMEOUT,
        }

        if provider in {"openrouter", "openai"}:
            params["api_key"] = api_key

        if provider == "openrouter":
            params["api_base"] = settings.OPENROUTER_BASE_URL
            params["extra_headers"] = {
                "HTTP-Referer": "https://whitelotus.ai",
                "X-Title": "Whitelotus AI",
            }
            # Inject reasoning control into litellm_params so it is sent as
            # part of the request body for every call through this deployment.
            # litellm >=1.106 merges extra_body into the provider request body.
            if _reasoning_extra_body:
                params["extra_body"] = _reasoning_extra_body
        elif provider == "ollama":
            params["api_base"] = settings.OLLAMA_BASE_URL
            if api_key:
                params["api_key"] = api_key

        return {"model_name": alias, "litellm_params": params}

    tier_aliases = {
        "SIMPLE": "wl-simple",
        "MEDIUM": "wl-medium",
        "COMPLEX": "wl-complex",
        # The project currently has three configured model tiers. LiteLLM's
        # fourth complexity class uses the strongest configured model.
        "REASONING": "wl-complex",
    }
    routing_config = {
        "classifier_type": "heuristic",
        "tiers": tier_aliases,
        "return_raw_model_name": True,
    }

    model_list = [
        deployment("wl-simple", settings.MODEL_NAME_SIMPLE),
        deployment("wl-medium", settings.MODEL_NAME_MEDIUM),
        deployment("wl-complex", settings.MODEL_NAME_COMPLEX),
        {
            "model_name": settings.AUTO_ROUTER_MODEL_ALIAS,
            "litellm_params": {
                "model": "auto_router/complexity_router",
                "complexity_router_config": routing_config,
                "complexity_router_default_model": "wl-medium",
            },
        },
    ]

    # WhiteLotus already implements bounded retries and circuit breaking around
    # LangChain invocations. Disable Router-level retries to avoid multiplying
    # those retry budgets.
    router = Router(model_list=model_list, num_retries=0)
    logging.getLogger("LiteLLM Router").setLevel(logging.INFO)

    logger.info(
        "LiteLLM Auto Router enabled classifier=heuristic provider=%s "
        "simple=%s medium=%s complex=%s default=wl-medium",
        provider,
        settings.MODEL_NAME_SIMPLE,
        settings.MODEL_NAME_MEDIUM,
        settings.MODEL_NAME_COMPLEX,
    )

    return ChatLiteLLMRouter(
        router=router,
        model_name=settings.AUTO_ROUTER_MODEL_ALIAS,
        temperature=settings.LLM_TEMPERATURE,
        max_tokens=settings.MAX_TOKENS,
        request_timeout=settings.LLM_TIMEOUT,
        # WhiteLotusAI owns retry/backoff/circuit-breaker policy in resilience.py.
        max_retries=0,
    )


def get_agent_completion_config(model: str | None = None, max_tokens: int | None = None) -> dict[str, Any]:
    """Return the direct LiteLLM request configuration for the tool-calling agent model.

    The agent bypasses LiteLLM's heuristic Auto Router: its prompt, tool list and
    history are not a valid proxy for the latest user request's complexity.
    ``model`` selects the primary or fallback model; ``max_tokens`` overrides the
    default completion budget when a length-limited call is retried.
    """
    provider = settings.LLM_PROVIDER.strip().lower()
    model_id = _litellm_model_name(model or settings.PLANNER_MODEL, provider)
    budget = int(max_tokens or settings.PLANNER_MAX_TOKENS)
    config: dict[str, Any] = {
        "model": model_id,
        "temperature": 0.0,
        "timeout": settings.PLANNER_TIMEOUT,
        # WhiteLotus owns retry, fallback and circuit-breaker policy.
        "num_retries": 0,
        "max_retries": 0,
    }

    if provider == "openrouter":
        if not settings.LLM_API_KEY:
            raise ValueError("LLM_API_KEY is required for the OpenRouter agent model.")
        config.update({
            "api_key": settings.LLM_API_KEY,
            "api_base": settings.OPENROUTER_BASE_URL,
            "extra_headers": {
                "HTTP-Referer": "https://whitelotus.ai",
                "X-Title": "Nexesis",
            },
            "max_completion_tokens": budget,
            # Route only to endpoints that support every request parameter (tools, reasoning).
            # gpt-oss rejects reasoning effort "none"; settings already maps it to "low".
            "extra_body": {
                "reasoning": {"effort": settings.PLANNER_REASONING_EFFORT},
                "provider": {"require_parameters": True},
            },
        })
    elif provider == "openai":
        if not settings.LLM_API_KEY:
            raise ValueError("LLM_API_KEY is required for the OpenAI agent model.")
        config.update({"api_key": settings.LLM_API_KEY, "max_tokens": budget})
    elif provider == "ollama":
        config.update({
            "api_base": settings.OLLAMA_BASE_URL.rstrip("/"),
            "api_key": settings.LLM_API_KEY or "ollama",
            "max_tokens": budget,
        })
    else:
        raise ValueError(f"Unsupported LLM_PROVIDER for the agent model: {provider!r}")

    logger.info(
        "Agent model configured provider=%s model=%s timeout_seconds=%.1f "
        "max_completion_tokens=%d reasoning_effort=%s",
        provider, model_id, settings.PLANNER_TIMEOUT, budget,
        settings.PLANNER_REASONING_EFFORT if provider == "openrouter" else "provider_default",
    )
    return config


@lru_cache(maxsize=1)
def get_llm() -> "BaseChatModel" | Any:
    if settings.AUTO_ROUTER_ENABLED:
        return _build_auto_router_llm()

    provider = settings.LLM_PROVIDER.lower()
    api_key  = settings.LLM_API_KEY
    model    = settings.MODEL_NAME or _DEFAULT_MODELS.get(provider, "")

    logger.info("LLM: provider=%s model=%s", provider, model)

    if provider == "ollama":
        from langchain_openai import ChatOpenAI
        base_url = getattr(settings, "OLLAMA_BASE_URL", None) or "http://localhost:11434"
        # Use the real API key when the remote Ollama requires Bearer auth;
        # fall back to the conventional "ollama" placeholder for unauthenticated local instances.
        ollama_key = api_key or "ollama"
        return ChatOpenAI(
            model=model,
            api_key=ollama_key,
            base_url=f"{base_url}/v1",
            temperature=settings.LLM_TEMPERATURE,
            max_tokens=settings.MAX_TOKENS,
            timeout=settings.LLM_TIMEOUT,
        )

    if not api_key:
        raise ValueError(f"LLM_API_KEY is not set. Set LLM_PROVIDER and LLM_API_KEY in .env")

    if provider == "openrouter":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=settings.OPENROUTER_BASE_URL,
            temperature=settings.LLM_TEMPERATURE,
            max_tokens=settings.MAX_TOKENS,
            timeout=settings.LLM_TIMEOUT,
            default_headers={
                "HTTP-Referer": "https://whitelotus.ai",
                "X-Title":      "Whitelotus AI",
            },
            # Optional: cap hidden chain-of-thought on reasoning models so the visible
            # answer is not starved of its max_tokens budget (ANSWER_REASONING_MODE).
            **(
                {"extra_body": _openrouter_reasoning_extra_body(_answer_reasoning_mode())}
                if _openrouter_reasoning_extra_body(_answer_reasoning_mode()) else {}
            ),
        )

    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=model,
            api_key=api_key,
            temperature=settings.LLM_TEMPERATURE,
            max_tokens=settings.MAX_TOKENS,
            timeout=settings.LLM_TIMEOUT,
        )

    raise ValueError(
        f"Unsupported LLM_PROVIDER: '{provider}'. Supported values: openai, openrouter, ollama. "
        "Anthropic, Gemini, and other model families are not direct LLM_PROVIDER adapters; "
        "to access them through OpenRouter, set LLM_PROVIDER=openrouter and MODEL_NAME "
        "to the exact model ID listed by OpenRouter (see openrouter.ai/models)."
    )


def make_llm(model: str) -> "BaseChatModel" | Any:
    """Build an LLM instance for *model* using the current provider settings.

    Unlike get_llm() this is not cached; use it only for one-off fallback calls.
    ANSWER_REASONING_MODE is applied so fallback models also respect reasoning control.
    """
    provider = settings.LLM_PROVIDER.lower()
    api_key = settings.LLM_API_KEY
    if provider == "openrouter":
        from langchain_openai import ChatOpenAI
        _extra: dict = {}
        _rb = _openrouter_reasoning_extra_body(_answer_reasoning_mode())
        if _rb:
            _extra["extra_body"] = _rb
        return ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=settings.OPENROUTER_BASE_URL,
            temperature=settings.LLM_TEMPERATURE,
            max_tokens=settings.MAX_TOKENS,
            timeout=settings.LLM_TIMEOUT,
            default_headers={
                "HTTP-Referer": "https://whitelotus.ai",
                "X-Title": "Whitelotus AI",
            },
            **_extra,
        )
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=model,
            api_key=api_key,
            temperature=settings.LLM_TEMPERATURE,
            max_tokens=settings.MAX_TOKENS,
            timeout=settings.LLM_TIMEOUT,
        )
    if provider == "ollama":
        from langchain_openai import ChatOpenAI
        base_url = getattr(settings, "OLLAMA_BASE_URL", None) or "http://localhost:11434"
        return ChatOpenAI(
            model=model,
            api_key=api_key or "ollama",
            base_url=f"{base_url}/v1",
            temperature=settings.LLM_TEMPERATURE,
            max_tokens=settings.MAX_TOKENS,
            timeout=settings.LLM_TIMEOUT,
        )
    raise ValueError(f"Unsupported LLM_PROVIDER for make_llm: {provider!r}")


def get_respond_llm() -> "BaseChatModel" | Any:
    """LLM for the tool-less respond step: low temperature, streaming through LangChain.

    The respond step only phrases evidence, so its temperature is capped at
    RESPOND_TEMPERATURE (<= 0.2) regardless of LLM_TEMPERATURE.
    """
    return get_llm().bind(temperature=settings.RESPOND_TEMPERATURE)
