"""022 — bring-your-own-key: la key propia del cliente (vía el perfil del CRM)
llega hasta la llamada real al LLM en un turno completo, texto y audio.
"""
from __future__ import annotations

import asyncio

import httpx

from app.profile import ProfileProvider
from tests.conftest import CRM_URL, mock_crm_basics, wa_body


def _profile_payload(openai_api_key: str | None) -> dict:
    payload = {
        "profile": {"name": "Nea", "tone": None, "instructions": None,
                    "escalationRules": None, "greeting": None},
        "kb": "(knowledge base vacío)",
        "resources": [],
    }
    if openai_api_key is not None:
        payload["openaiApiKey"] = openai_api_key
    return payload


async def test_turno_de_texto_usa_la_key_propia_del_cliente(ctx, client, respx_mock):
    routes = mock_crm_basics(respx_mock)
    respx_mock.get(f"{CRM_URL}/api/bot/profile").mock(
        return_value=httpx.Response(200, json=_profile_payload("sk-cliente-propia"))
    )
    ctx.profile = ProfileProvider(ctx.crm, ttl=600)

    await client.post("/webhook", content=wa_body(text="hola"))
    await asyncio.sleep(0.25)

    assert routes["messages"].call_count == 1
    assert ctx.llm.calls, "el LLM debió recibir al menos una llamada"
    assert ctx.llm.calls[-1]["api_key"] == "sk-cliente-propia"


async def test_turno_de_texto_sin_key_propia_usa_none(ctx, client, respx_mock):
    routes = mock_crm_basics(respx_mock)
    respx_mock.get(f"{CRM_URL}/api/bot/profile").mock(
        return_value=httpx.Response(200, json=_profile_payload(None))
    )
    ctx.profile = ProfileProvider(ctx.crm, ttl=600)

    await client.post("/webhook", content=wa_body(text="hola"))
    await asyncio.sleep(0.25)

    assert routes["messages"].call_count == 1
    assert ctx.llm.calls[-1]["api_key"] is None


async def test_transcripcion_de_audio_tambien_usa_la_key_propia(ctx, client, respx_mock):
    routes = mock_crm_basics(respx_mock)
    respx_mock.get(f"{CRM_URL}/api/bot/profile").mock(
        return_value=httpx.Response(200, json=_profile_payload("sk-cliente-propia"))
    )
    ctx.profile = ProfileProvider(ctx.crm, ttl=600)

    await client.post("/webhook", content=wa_body(msg_type="audio"))
    await asyncio.sleep(0.25)

    assert routes["messages"].call_count == 1
    assert ctx.llm.transcriptions, "debió transcribirse el audio"
    assert ctx.llm.transcriptions[-1]["api_key"] == "sk-cliente-propia"
