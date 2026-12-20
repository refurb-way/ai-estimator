from unittest import mock

import httpx
import openai
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.schemas import PreviewRequest
from app.services.openai_failures import AIAccountUnavailableError, is_account_problem


def _live():
    """Other tests reload these modules; take them as they are now, not as they were at import time."""
    import app.services.llm_client as llm_client
    import app.services.matcher as matcher

    return llm_client, matcher


def openai_error(cls, status, code=None, message="refused"):
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    response = httpx.Response(status, request=request)
    body = {"error": {"message": message, "code": code}} if code else None
    return cls(message, response=response, body=body)


class TestClassifier:
    def test_a_spent_balance_is_an_account_problem_not_a_busy_moment(self):
        assert is_account_problem(
            openai_error(openai.RateLimitError, 429, "insufficient_quota")
        )

    def test_the_providers_credit_balance_exhausted_answer_is_an_account_problem(self):
        """Production, 20 Dec 2026: the provider's body was type insufficient_quota with code credit_balance_exhausted.
        The classifier only knew the old code, so every attempt was retried for about two minutes and the person got a 504."""
        request = httpx.Request("POST", "https://api.openai.com/v1/responses")
        response = httpx.Response(429, request=request)
        body = {
            "error": {
                "message": "You have no credits remaining.",
                "type": "insufficient_quota",
                "param": None,
                "code": "credit_balance_exhausted",
            }
        }
        assert is_account_problem(
            openai.RateLimitError("no credits", response=response, body=body)
        )
        # Whatever the code is called next month, the type still says it.
        body["error"]["code"] = "something_new"
        assert is_account_problem(
            openai.RateLimitError("no credits", response=response, body=body)
        )

    def test_a_bad_or_revoked_key_and_a_missing_permission_are_account_problems(self):
        assert is_account_problem(
            openai_error(openai.AuthenticationError, 401, "invalid_api_key")
        )
        assert is_account_problem(openai_error(openai.PermissionDeniedError, 403))

    def test_an_ordinary_rate_limit_or_a_timeout_is_worth_retrying(self):
        assert not is_account_problem(
            openai_error(openai.RateLimitError, 429, "rate_limit_exceeded")
        )
        assert not is_account_problem(
            openai.APITimeoutError(httpx.Request("POST", "https://api.openai.com"))
        )
        assert not is_account_problem(RuntimeError("anything else"))
        assert not is_account_problem(None)

    def test_the_cause_behind_a_wrapper_is_looked_at(self):
        llm_client, _ = _live()
        wrapped = llm_client.LLMRequestError("LLM request failed")
        wrapped.__cause__ = openai_error(
            openai.RateLimitError, 429, "insufficient_quota"
        )
        assert is_account_problem(wrapped)


class TestNoRetriesWhenTheAccountIsUnusable:
    def test_the_sdk_does_not_retry_inside_the_preview_clients_own_attempts(self):
        llm_client, _ = _live()
        fake_settings = mock.Mock(
            openai_api_key="sk-test",
            openai_model="test-model",
            openai_timeout_seconds=45.0,
        )
        with (
            mock.patch.object(llm_client, "settings", fake_settings),
            mock.patch("openai.OpenAI") as sdk,
        ):
            llm_client.LLMClient()
        assert sdk.call_args.kwargs["max_retries"] == 0

    def test_the_preview_client_stops_after_one_attempt_and_says_why(self):
        llm_client, _ = _live()
        client = llm_client.LLMClient()
        client.enabled = True
        client.client = mock.MagicMock()
        calls = []

        def refused(**_kwargs):
            calls.append(1)
            error = llm_client.LLMRequestError("LLM request failed")
            error.__cause__ = openai_error(
                openai.RateLimitError, 429, "insufficient_quota"
            )
            raise error

        with (
            mock.patch.object(
                client, "_request_structured_preview", side_effect=refused, create=True
            ),
            mock.patch("app.services.llm_client.sleep") as slept,
        ):
            with pytest.raises(AIAccountUnavailableError):
                client.preview_match(prompt="bathroom", candidate_rows=[])
        assert len(calls) == 1
        slept.assert_not_called()


def _request() -> PreviewRequest:
    return PreviewRequest(
        quote_guid="q",
        prompt="paint walls 20 m2",
        candidate_rows=[
            {"INSIDEQUOTESGUID": "r1", "WorkName": "Paint walls", "Unit": "m2"}
        ],
    )


class TestNoQuietDowngrade:
    def test_an_account_problem_is_not_replaced_by_a_keyword_guess(self):
        """Outside production the matcher used to answer a failed model call with a degraded mock and a 200."""
        _, matcher = _live()
        with (
            mock.patch.object(
                matcher,
                "_generate_llm_preview",
                side_effect=AIAccountUnavailableError("no credits"),
            ),
            mock.patch.object(matcher.LLMClient, "is_enabled", return_value=True),
            mock.patch.object(
                type(matcher.settings),
                "allow_mock_fallback",
                new_callable=mock.PropertyMock,
                return_value=True,
            ),
        ):
            with pytest.raises(AIAccountUnavailableError):
                matcher.generate_preview(_request())

    def test_any_other_failure_still_falls_back_where_that_is_allowed(self):
        _, matcher = _live()
        with (
            mock.patch.object(
                matcher, "_generate_llm_preview", side_effect=RuntimeError("boom")
            ),
            mock.patch.object(matcher.LLMClient, "is_enabled", return_value=True),
            mock.patch.object(
                type(matcher.settings),
                "allow_mock_fallback",
                new_callable=mock.PropertyMock,
                return_value=True,
            ),
        ):
            assert matcher.generate_preview(_request()) is not None


class TestHttpAnswer:
    def test_the_service_answers_503_with_a_code_the_app_can_show(self, monkeypatch):
        monkeypatch.setenv("SERVICE_API_KEY", "test-secret")
        with mock.patch(
            "app.api.preview.generate_preview",
            side_effect=AIAccountUnavailableError("no credits"),
        ):
            response = TestClient(app).post(
                "/v1/estimate/preview",
                json=_request().model_dump(by_alias=True, mode="json"),
                headers={"x-api-key": "test-secret"},
            )
        assert response.status_code == 503
        assert response.json()["code"] == "ai_unavailable"
        assert "cannot be used" in response.json()["detail"]
