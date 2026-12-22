"""Inmobiliarias — Nea consulta el catálogo de propiedades del CRM.

`buscar_propiedades` solo existe con `PROPIEDADES_ENABLED=true`. Llama a
`GET /api/bot/propiedades` y le devuelve al modelo lo que el CRM encontró (con
el costo mensual total ya calculado y los avisos), sin tocar nada.
"""
from __future__ import annotations

import json

import httpx

from app.llm import LlmReply, ToolCall
from app.main import create_app
from tests.conftest import CRM_URL, despachar, make_ctx, make_settings, mock_crm_basics

DEPTO = {
    "id": "prop_1",
    "nombre": "Depto 2D2B",
    "operacion": "arriendo",
    "comuna": "Ñuñoa",
    "precio": 550000,
    "moneda": "CLP",
    "gastosComunes": 60000,
    "costoMensualTotalClp": 610000,
    "avisos": [],
}


def _nombres(schemas):
    return {t["function"]["name"] for t in schemas or []}


async def _turno(ctx, texto="busco depto en arriendo en Ñuñoa"):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(ctx=ctx)), base_url="http://bot.test"
    ) as client:
        await despachar(client, ctx, esperar=True, text=texto)


async def test_apagada_no_se_ensena(respx_mock):
    ctx = make_ctx()
    mock_crm_basics(respx_mock)
    await _turno(ctx)
    assert "buscar_propiedades" not in _nombres(ctx.llm.calls[0]["tools"])
    await ctx.crm.aclose()


async def test_encendida_busca_y_devuelve_el_total(respx_mock):
    ctx = make_ctx(make_settings(propiedades_enabled=True))
    mock_crm_basics(respx_mock)
    ruta = respx_mock.get(f"{CRM_URL}/api/bot/propiedades").mock(
        return_value=httpx.Response(200, json={"propiedades": [DEPTO], "total": 1})
    )
    ctx.llm.replies = [
        LlmReply(
            content=None,
            tool_calls=[
                ToolCall(
                    id="p",
                    name="buscar_propiedades",
                    arguments={"operacion": "arriendo", "comuna": "Ñuñoa", "precio_max": 650000, "dormitorios_min": 0},
                )
            ],
        ),
        LlmReply(content="Encontré un depto en Ñuñoa por $610.000 al mes con gastos comunes."),
    ]
    await _turno(ctx)

    assert "buscar_propiedades" in _nombres(ctx.llm.calls[0]["tools"])
    consulta = dict(ruta.calls[0].request.url.params)
    assert consulta == {"operacion": "arriendo", "comuna": "Ñuñoa", "precio_max": "650000", "moneda": "CLP"}
    resultado = json.loads(ctx.llm.calls[1]["messages"][-1]["content"])
    assert resultado["ok"] is True
    assert resultado["propiedades"][0]["costoMensualTotalClp"] == 610000
    await ctx.crm.aclose()


async def test_si_el_crm_falla_el_turno_sigue(respx_mock):
    ctx = make_ctx(make_settings(propiedades_enabled=True))
    rutas = mock_crm_basics(respx_mock)
    respx_mock.get(f"{CRM_URL}/api/bot/propiedades").mock(return_value=httpx.Response(404))
    ctx.llm.replies = [
        LlmReply(content=None, tool_calls=[ToolCall(id="p", name="buscar_propiedades", arguments={"comuna": "Ñuñoa"})]),
        LlmReply(content="Déjame conectarte con un corredor."),
    ]
    await _turno(ctx)
    resultado = json.loads(ctx.llm.calls[1]["messages"][-1]["content"])
    assert resultado["ok"] is False and resultado["error"] == "crm_error"
    assert rutas["messages"].called
    await ctx.crm.aclose()


async def test_la_foto_la_manda_el_crm_con_ids(respx_mock):
    ctx = make_ctx(make_settings(propiedades_enabled=True))
    mock_crm_basics(respx_mock)
    ruta = respx_mock.post(f"{CRM_URL}/api/bot/propiedades/foto").mock(
        return_value=httpx.Response(200, json={"messageId": "msg_1", "ambiente": "cocina"})
    )
    ctx.llm.replies = [
        LlmReply(
            content=None,
            tool_calls=[
                ToolCall(id="f", name="enviar_foto_propiedad", arguments={"propiedad_id": "prop_1", "ambiente": "cocina"})
            ],
        ),
        LlmReply(content="Te mandé la foto de la cocina."),
    ]
    await _turno(ctx, "me muestras la cocina?")

    assert "enviar_foto_propiedad" in _nombres(ctx.llm.calls[0]["tools"])
    cuerpo = json.loads(ruta.calls[0].request.content)
    assert cuerpo["propiedadId"] == "prop_1" and cuerpo["ambiente"] == "cocina"
    resultado = json.loads(ctx.llm.calls[1]["messages"][-1]["content"])
    assert resultado["ok"] is True and resultado["ambiente"] == "cocina"
    await ctx.crm.aclose()


async def test_propiedad_sin_foto_vuelve_al_modelo(respx_mock):
    ctx = make_ctx(make_settings(propiedades_enabled=True))
    mock_crm_basics(respx_mock)
    respx_mock.post(f"{CRM_URL}/api/bot/propiedades/foto").mock(return_value=httpx.Response(404, json={}))
    ctx.llm.replies = [
        LlmReply(content=None, tool_calls=[ToolCall(id="f", name="enviar_foto_propiedad", arguments={"propiedad_id": "prop_9"})]),
        LlmReply(content="Esa propiedad aún no tiene fotos cargadas."),
    ]
    await _turno(ctx, "tienes fotos?")
    resultado = json.loads(ctx.llm.calls[1]["messages"][-1]["content"])
    assert resultado["ok"] is False and resultado["error"] == "sin_foto"
    await ctx.crm.aclose()


def _no_existe():
    return httpx.Response(404, json={"error": {"code": "propiedad_no_existe", "message": "no"}})


async def test_id_perdido_al_mandar_foto_devuelve_los_ids_vigentes(respx_mock):
    """Los ids no sobreviven entre turnos: un id inventado no es «sin foto»."""
    ctx = make_ctx(make_settings(propiedades_enabled=True))
    mock_crm_basics(respx_mock)
    respx_mock.post(f"{CRM_URL}/api/bot/propiedades/foto").mock(return_value=_no_existe())
    respx_mock.get(f"{CRM_URL}/api/bot/propiedades").mock(
        return_value=httpx.Response(200, json={"propiedades": [DEPTO], "total": 1})
    )
    ctx.llm.replies = [
        LlmReply(content=None, tool_calls=[ToolCall(id="f", name="enviar_foto_propiedad", arguments={"propiedad_id": "inventado", "ambiente": "living"})]),
        LlmReply(content="Dame un segundo."),
    ]
    await _turno(ctx, "muéstrame el living")
    resultado = json.loads(ctx.llm.calls[1]["messages"][-1]["content"])
    assert resultado["error"] == "propiedad_no_existe"
    assert resultado["propiedades"] == [{"id": "prop_1", "nombre": "Depto 2D2B", "comuna": "Ñuñoa"}]
    await ctx.crm.aclose()


async def test_buscar_con_id_perdido_cae_a_la_busqueda_general(respx_mock):
    ctx = make_ctx(make_settings(propiedades_enabled=True))
    mock_crm_basics(respx_mock)

    def responder(request):
        lista = [] if "id" in request.url.params else [DEPTO]
        return httpx.Response(200, json={"propiedades": lista, "total": len(lista)})

    respx_mock.get(f"{CRM_URL}/api/bot/propiedades").mock(side_effect=responder)
    ctx.llm.replies = [
        LlmReply(content=None, tool_calls=[ToolCall(id="p", name="buscar_propiedades", arguments={"propiedad_id": "inventado"})]),
        LlmReply(content="Sigue disponible."),
    ]
    await _turno(ctx, "sigue disponible?")
    resultado = json.loads(ctx.llm.calls[1]["messages"][-1]["content"])
    assert resultado["propiedades"][0]["id"] == "prop_1"
    assert "no corresponde" in resultado["nota"]
    await ctx.crm.aclose()


async def test_filtro_de_mas_cae_a_la_comuna_y_queda_registrado(respx_mock, caplog):
    ctx = make_ctx(make_settings(propiedades_enabled=True))
    mock_crm_basics(respx_mock)

    def responder(request):
        lista = [] if "operacion" in request.url.params else [DEPTO]
        return httpx.Response(200, json={"propiedades": lista, "total": len(lista)})

    respx_mock.get(f"{CRM_URL}/api/bot/propiedades").mock(side_effect=responder)
    ctx.llm.replies = [
        LlmReply(content=None, tool_calls=[ToolCall(id="p", name="buscar_propiedades", arguments={"operacion": "venta", "comuna": "Ñuñoa"})]),
        LlmReply(content="En venta no hay, pero en arriendo sí."),
    ]
    with caplog.at_level("INFO"):
        await _turno(ctx)
    resultado = json.loads(ctx.llm.calls[1]["messages"][-1]["content"])
    assert resultado["propiedades"][0]["id"] == "prop_1"
    assert "otros filtros" in resultado["nota"]
    assert "herramienta buscar_propiedades" in caplog.text and "venta" in caplog.text
    await ctx.crm.aclose()
