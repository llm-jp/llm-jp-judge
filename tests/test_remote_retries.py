import asyncio
from unittest.mock import AsyncMock

import httpx
import openai

from llm_jp_judge.client.remote import OpenAI
from llm_jp_judge.dataset.safety import SafetyDatasetItem


def test_bad_request_error_sleeps_once_per_retry_and_not_after_final_attempt(monkeypatch) -> None:
    sleep_calls: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    client = OpenAI(model_name="test-model", api_key="...", max_retries=2, async_request_interval=1.5)
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    response = httpx.Response(400, request=request)
    err = openai.BadRequestError("bad request", response=response, body=None)
    monkeypatch.setattr(client, "async_request", AsyncMock(side_effect=err))

    item = SafetyDatasetItem(ID=1, prompt=["hello"], text=["hello"], reference=["ref"])
    asyncio.run(client._process_single_request(item, score_extractor=None, system_prompt=None, wait=0.0))

    # Initial wait=0.0, then 2 retries sleeping 1.5s each (no double sleep and no sleep after final attempt).
    assert len(item.error_messages[0]) == 3
    assert sleep_calls == [0.0, 0.0, 1.5, 1.5]
