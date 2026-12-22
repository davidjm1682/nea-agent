"""GLM a veces deja su formato interno dentro de un argumento: dos datos llegan
pegados en una sola casilla. Los casos salen de registros de producción."""
from __future__ import annotations

import pytest

from app.llm import separar_argumentos


@pytest.mark.parametrize(
    "sucio, limpio",
    [
        (
            {"comuna": 'Ñuñoa</arg_value><arg_key>operacion</arg_key>\t"arriendo"'},
            {"comuna": "Ñuñoa", "operacion": "arriendo"},
        ),
        (
            {"comuna": "Ñuñoa</arg_value><arg_key>operacion</arg_key>\tarriendo", "tipo": "Departamento"},
            {"comuna": "Ñuñoa", "operacion": "arriendo", "tipo": "Departamento"},
        ),
        (
            {"comuna": "Ñuñoa</arg_value><arg_key>precio_max</arg_key><arg_value>600000</arg_value>"
                       "<arg_key>moneda</arg_key><arg_value>CLP"},
            {"comuna": "Ñuñoa", "precio_max": 600000, "moneda": "CLP"},
        ),
    ],
)
def test_separa_lo_pegado(sucio, limpio):
    assert separar_argumentos(sucio) == limpio


def test_lo_normal_no_se_toca():
    args = {"comuna": "Ñuñoa", "precio_max": 5, "texto": "precio < 600 y </b>"}
    assert separar_argumentos(args) == args


def test_no_pisa_un_argumento_que_ya_venia_bien():
    sucio = {"tipo": "Casa", "comuna": "Ñuñoa</arg_value><arg_key>tipo</arg_key>\tOficina"}
    assert separar_argumentos(sucio) == {"tipo": "Casa", "comuna": "Ñuñoa"}
