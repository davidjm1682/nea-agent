"""022 — bring-your-own-key: OpenAiLlm enruta por api_key sin tocar la red.

El cliente HTTP real de OpenAI nunca se ejercita aquí: solo se verifica que
`_client_for` resuelve el AsyncOpenAI correcto (default vs. por-cliente) y que
cachea el mismo cliente para no reabrir conexiones en cada turno.
"""
from __future__ import annotations

from app.llm import OpenAiLlm


def test_sin_api_key_usa_el_cliente_default():
    llm = OpenAiLlm(api_key="sk-agencia", model="gpt-5.6-terra")
    assert llm._client_for(None) is llm._client


def test_api_key_igual_a_la_default_reusa_el_mismo_cliente():
    llm = OpenAiLlm(api_key="sk-agencia", model="gpt-5.6-terra")
    assert llm._client_for("sk-agencia") is llm._client


def test_api_key_de_cliente_crea_cliente_distinto():
    llm = OpenAiLlm(api_key="sk-agencia", model="gpt-5.6-terra")
    cliente = llm._client_for("sk-cliente-propia")
    assert cliente is not llm._client


def test_misma_key_de_cliente_reusa_el_cliente_cacheado():
    llm = OpenAiLlm(api_key="sk-agencia", model="gpt-5.6-terra")
    primero = llm._client_for("sk-cliente-propia")
    segundo = llm._client_for("sk-cliente-propia")
    assert primero is segundo


def test_dos_clientes_distintos_no_comparten_instancia():
    llm = OpenAiLlm(api_key="sk-agencia", model="gpt-5.6-terra")
    cliente_a = llm._client_for("sk-cliente-a")
    cliente_b = llm._client_for("sk-cliente-b")
    assert cliente_a is not cliente_b
