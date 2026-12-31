import ast
import logging
from pathlib import Path
from types import SimpleNamespace as NS

from app.services.llm_usage import log_llm_usage, usage_numbers


def _chat_usage():
    return NS(
        prompt_tokens=1610,
        completion_tokens=151,
        prompt_tokens_details=NS(cached_tokens=1514, cache_write_tokens=93),
        completion_tokens_details=NS(reasoning_tokens=85),
    )


def _responses_usage():
    return NS(
        input_tokens=2000,
        output_tokens=300,
        input_tokens_details=NS(cached_tokens=1000),
        output_tokens_details=NS(reasoning_tokens=40),
    )


def test_the_same_numbers_come_out_of_both_answer_shapes():
    assert usage_numbers(_chat_usage()) == {
        "prompt": 1610,
        "cached": 1514,
        "cache_write": 93,
        "completion": 151,
        "reasoning": 85,
    }
    assert usage_numbers(_responses_usage()) == {
        "prompt": 2000,
        "cached": 1000,
        "cache_write": 0,
        "completion": 300,
        "reasoning": 40,
    }


def test_one_labelled_line_with_the_hit_rate(caplog):
    with caplog.at_level(logging.INFO, logger="llm_usage"):
        log_llm_usage("scope_from_pack", _responses_usage())
    assert "llm_usage label=scope_from_pack prompt=2000 cached=1000" in caplog.text
    assert "hit_rate=0.50" in caplog.text


def test_missing_usage_or_odd_objects_never_raise(caplog):
    with caplog.at_level(logging.INFO, logger="llm_usage"):
        log_llm_usage("x", None)
        log_llm_usage("x", object())
        log_llm_usage("x", NS(prompt_tokens="many"))
    assert "label=x prompt=0 cached=0" in caplog.text


def test_the_usage_lines_reach_stdout_although_the_service_configures_no_logging(capsys):
    log_llm_usage("ai_fill_preview", _chat_usage())
    assert "llm_usage label=ai_fill_preview prompt=1610 cached=1514" in capsys.readouterr().out


def test_every_model_call_records_what_it_used():
    """The cost report is made from these lines, so a call that writes none is money the report never sees."""
    calls = (
        "responses.parse(",
        "responses.create(",
        "chat.completions.parse(",
        "chat.completions.create(",
        "images.edit(",
        "images.generate(",
        "audio.transcriptions.create(",
    )
    services = Path(__file__).resolve().parents[1] / "services"
    silent = []
    for path in sorted(services.glob("*.py")):
        source = path.read_text()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                body = ast.get_source_segment(source, node) or ""
                if any(call in body for call in calls) and "log_llm_usage" not in body:
                    silent.append(f"{path.name}:{node.name}")
    assert silent == []
