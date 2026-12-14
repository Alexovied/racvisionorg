"""Alarma Wi-Fi: el ESP32 consulta /admin/api/alarma con su token y prende LED rojo y buzzer."""
from datetime import datetime, timedelta

import pytest

import admin
import data_store

TOKEN = "token-de-alarma-para-tests"


@pytest.fixture
def con_token(monkeypatch):
    monkeypatch.setenv("ALARMA_TOKEN", TOKEN)
    monkeypatch.delenv("ALARMA_SEGUNDOS", raising=False)


def _pedir(client, token=TOKEN):
    return client.get("/admin/api/alarma", headers={"Authorization": f"Bearer {token}"})


def _ev(tipo, hace_s, ahora, **extra):
    return {"id": f"id-{tipo}-{hace_s}", "type": tipo, "camera": "Portón",
            "timestamp": (ahora - timedelta(seconds=hace_s)).isoformat(), **extra}


def test_sin_token_configurado_queda_apagada(client, monkeypatch):
    monkeypatch.delenv("ALARMA_TOKEN", raising=False)
    assert _pedir(client).status_code == 503


def test_token_malo_o_ausente(client, con_token):
    assert client.get("/admin/api/alarma").status_code == 401
    assert _pedir(client, "otro").status_code == 401


def test_sin_alertas_esta_ok(client, con_token, tmp_data):
    r = _pedir(client)
    assert r.status_code == 200 and r.json == {"estado": "ok"}


def test_alerta_reciente_prende_la_alarma(client, con_token, tmp_data):
    ev = data_store.append_event("sin_casco", 91.0, "Portón")
    r = _pedir(client)
    assert r.json["estado"] == "alerta"
    assert (r.json["id"], r.json["tipo"], r.json["etiqueta"]) == (ev["id"], "sin_casco", "Sin Casco")


def test_reglas_de_la_ventana():
    ahora = datetime.now()
    assert admin.estado_de_alarma([], ahora, 20) == {"estado": "ok"}
    # la más nueva manda; "con_casco" y la salud de cámaras no hacen sonar
    eventos = [_ev("con_casco", 1, ahora), _ev("camara_tapada", 2, ahora),
               _ev("hombre_caido", 5, ahora), _ev("sin_casco", 8, ahora)]
    r = admin.estado_de_alarma(eventos, ahora, 20)
    assert (r["tipo"], r["hace_s"]) == ("hombre_caido", 5)
    # otra alerta vieja: ya pasó
    assert admin.estado_de_alarma([_ev("hombre_caido", 30, ahora)], ahora, 20) == {"estado": "ok"}
    # alguien ya la revisó en el panel: se calla
    revisada = _ev("sin_casco", 3, ahora, feedback={"veredicto": "falsa"})
    assert admin.estado_de_alarma([revisada], ahora, 20) == {"estado": "ok"}


def test_no_pide_csrf_ni_sesion(flask_app, con_token, tmp_data, monkeypatch):
    monkeypatch.setitem(flask_app.app.config, "WTF_CSRF_ENABLED", True)
    assert _pedir(flask_app.app.test_client()).status_code == 200


def test_sin_casco_sigue_sonando_hasta_que_se_lo_pone():
    ahora = datetime.now()
    # la persona sigue sin casco: la alarma no se calla a los 20 s
    assert admin.estado_de_alarma([_ev("sin_casco", 90, ahora)], ahora, 20)["estado"] == "alerta"
    # se puso el casco en esa cámara: se apaga
    assert admin.estado_de_alarma([_ev("con_casco", 5, ahora), _ev("sin_casco", 90, ahora)], ahora, 20) == {"estado": "ok"}
    # el "con_casco" de otra cámara no la apaga
    otra = dict(_ev("con_casco", 5, ahora), camera="Depósito")
    assert admin.estado_de_alarma([otra, _ev("sin_casco", 90, ahora)], ahora, 20)["estado"] == "alerta"
    # tope: a los 5 minutos se calla sola
    assert admin.estado_de_alarma([_ev("sin_casco", 400, ahora)], ahora, 20) == {"estado": "ok"}
