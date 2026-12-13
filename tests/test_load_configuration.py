# -*- coding: utf-8 -*-
"""Pruebas de load_configuration sin arrancar la GUI ni el motor TTS.

Se carga main.py con módulos simulados para customtkinter, sounddevice,
matplotlib, PIL y voxflow_core, y se ejercita solo el método de carga.
"""
import importlib.util
import json
import os
import sys
from unittest.mock import MagicMock

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_main_module():
    stubs = {}
    for name in ("customtkinter", "sounddevice", "matplotlib",
                 "matplotlib.pyplot", "PIL", "numpy", "voxflow_core"):
        stubs[name] = MagicMock(name=name)
    # VoxFlowApp hereda de ctk.CTk: necesita una clase real, no un mock.
    stubs["customtkinter"].CTk = type("CTk", (), {})
    saved = {name: sys.modules.get(name) for name in stubs}
    sys.modules.update(stubs)
    try:
        spec = importlib.util.spec_from_file_location(
            "voxflow_main_under_test", os.path.join(ROOT, "main.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
    return module


@pytest.fixture(scope="module")
def main_module():
    return _load_main_module()


def _app_with_config(main_module, tmp_path, config):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    main_module.filedialog.askopenfilename = MagicMock(return_value=str(path))
    app = main_module.VoxFlowApp.__new__(main_module.VoxFlowApp)
    app.text_input = MagicMock()
    app.speaker_dropdown = MagicMock()
    app.speaker_dropdown.cget.return_value = ["speaker_1"]
    app.status_label = MagicMock()
    return app


def test_text_no_str_no_toca_el_texto_y_avisa(main_module, tmp_path):
    app = _app_with_config(main_module, tmp_path, {"text": 123, "speaker": "speaker_1"})
    app.load_configuration()
    app.text_input.delete.assert_not_called()
    app.text_input.insert.assert_not_called()
    status = app.status_label.configure.call_args.kwargs["text"]
    assert status.startswith("Error al cargar la configuración")


def test_text_str_se_carga_como_antes(main_module, tmp_path):
    app = _app_with_config(main_module, tmp_path, {"text": "Hola", "speaker": "speaker_1"})
    app.load_configuration()
    app.text_input.delete.assert_called_once_with("1.0", "end")
    app.text_input.insert.assert_called_once_with("1.0", "Hola")
    app.speaker_dropdown.set.assert_called_once_with("speaker_1")
    status = app.status_label.configure.call_args.kwargs["text"]
    assert status.startswith("Configuración cargada")


def test_sin_campo_text_carga_vacio_como_antes(main_module, tmp_path):
    app = _app_with_config(main_module, tmp_path, {"speaker": "speaker_1"})
    app.load_configuration()
    app.text_input.insert.assert_called_once_with("1.0", "")
