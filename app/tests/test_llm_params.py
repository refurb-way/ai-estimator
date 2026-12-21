from types import SimpleNamespace

from app.services.llm_params import (
    REASONING_HEADROOM_TOKENS,
    cached_tokens_of,
    is_reasoning_model,
    llm_kwargs,
)


def test_four_series_keeps_temperature_and_max_tokens():
    assert llm_kwargs("gpt-4o", temperature=0.3, max_tokens=400, effort="low") == {
        "temperature": 0.3,
        "max_tokens": 400,
    }
    assert llm_kwargs("gpt-4o-mini", api="responses", temperature=0) == {"temperature": 0}


def test_gpt6_drops_temperature_and_uses_completion_cap_with_headroom():
    kw = llm_kwargs("gpt-6-luna", temperature=0.3, max_tokens=400, effort="low")
    assert "temperature" not in kw and "max_tokens" not in kw
    assert kw["max_completion_tokens"] == 400 + REASONING_HEADROOM_TOKENS
    assert kw["reasoning_effort"] == "low"


def test_gpt6_responses_api_shape():
    kw = llm_kwargs("gpt-6-luna", api="responses", temperature=0, max_tokens=100, effort="low")
    assert kw == {
        "max_output_tokens": 100 + REASONING_HEADROOM_TOKENS,
        "reasoning": {"effort": "low"},
    }


def test_gpt6_without_effort_keeps_the_model_default():
    assert llm_kwargs("gpt-6-luna", temperature=0) == {}


def test_reasoning_family_detection():
    assert is_reasoning_model("gpt-6-luna") and is_reasoning_model("gpt-5-mini")
    assert not is_reasoning_model("gpt-4o") and not is_reasoning_model(None)


def test_cached_tokens_reads_both_usage_shapes():
    chat = SimpleNamespace(prompt_tokens_details=SimpleNamespace(cached_tokens=2048))
    resp = SimpleNamespace(input_tokens_details=SimpleNamespace(cached_tokens=1024))
    assert cached_tokens_of(chat) == 2048
    assert cached_tokens_of(resp) == 1024
    assert cached_tokens_of(None) == 0
    assert cached_tokens_of(SimpleNamespace()) == 0


def test_ai_fill_match_call_uses_low_effort_so_a_big_pack_answers_inside_the_proxy_limit():
    from app.services import llm_params

    assert llm_params.PREVIEW_EFFORT == "low"
    assert llm_params.llm_kwargs("gpt-6-luna", effort=llm_params.PREVIEW_EFFORT)["reasoning_effort"] == "low"
    assert "reasoning_effort" not in llm_params.llm_kwargs("gpt-4o", effort=llm_params.PREVIEW_EFFORT)
