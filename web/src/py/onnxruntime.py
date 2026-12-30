"""Sostituto di onnxruntime per il browser: i modelli girano in un worker a parte (motore.js).

Copre solo quello che usano homr e RapidOCR.
"""

import json
from enum import Enum
from pathlib import Path

import js
import numpy as np
from pyodide.ffi import to_js

_AS_SENT = {"float32", "float64", "int64", "int32", "uint8", "bool"}


def _request(operation: str, model: str, arrays: dict, options: dict | None) -> tuple[str, list[bytes]]:
    described, payload = [], []
    for name, value in arrays.items():
        value = np.ascontiguousarray(value)
        if value.dtype.name not in _AS_SENT:
            raise TypeError(f"{name}: tipo {value.dtype} non gestito")
        described.append({"name": name, "type": value.dtype.name, "dims": list(value.shape)})
        payload.append(value.tobytes())
    return json.dumps({"operation": operation, "model": model, "arrays": described, "options": options or {}}), payload


def _call(operation: str, model: str, arrays: dict, options: dict | None = None) -> tuple[dict, dict]:
    """Manda la richiesta al motore e aspetta la risposta: (informazioni, matrici per nome)."""
    request, payload = _request(operation, model, arrays, options)
    return _unpack(js.askEngine(request, to_js(payload)))


def _unpack(reply) -> tuple[dict, dict]:
    header = json.loads(reply.header)
    data = reply.data.to_bytes()
    result, at = {}, 0
    for item in header["arrays"]:
        kind = np.dtype(item["type"])
        count = int(np.prod(item["dims"]))
        # copy(): homr modifica sul posto alcune matrici, e quelle da bytes sono in sola lettura
        result[item["name"]] = np.frombuffer(data, kind, count, at).reshape(item["dims"]).copy()
        at += count * kind.itemsize
    return header["info"], result


class Booked:
    """Una richiesta già mandata al motore, che ci lavora mentre Python prosegue. Si ritira una volta sola."""

    def __init__(self, operation: str, model: str, arrays: dict, options: dict | None = None) -> None:
        request, payload = _request(operation, model, arrays, options)
        self._ticket = js.bookEngine(request, to_js(payload))

    def collect(self) -> dict:
        return _unpack(js.collectEngine(self._ticket))[1]


class _Named:
    def __init__(self, name: str) -> None:
        self.name = name


class _Meta:
    def __init__(self, values: dict) -> None:
        self.custom_metadata_map = values


class SessionOptions:
    pass


class GraphOptimizationLevel(Enum):
    ORT_ENABLE_ALL = 99


class OrtValue:
    def __init__(self, value: np.ndarray) -> None:
        self._value = value

    @staticmethod
    def ortvalue_from_numpy(value: np.ndarray, *_: object) -> "OrtValue":
        return OrtValue(value)

    def numpy(self) -> np.ndarray:
        return self._value


class IOBinding:
    def __init__(self) -> None:
        self.inputs: dict[str, np.ndarray] = {}
        self.wanted: list[str] = []
        self.results: list[OrtValue] = []

    def bind_cpu_input(self, name: str, value: np.ndarray) -> None:
        self.inputs[name] = value

    def bind_ortvalue_input(self, name: str, value: OrtValue) -> None:
        self.inputs[name] = value.numpy()

    def bind_output(self, name: str, *_: object) -> None:
        if name not in self.wanted:
            self.wanted.append(name)

    def get_outputs(self) -> list[OrtValue]:
        return self.results


class InferenceSession:
    def __init__(self, path: str, sess_options: object = None, providers: object = None) -> None:
        self.model = Path(path).stem
        self._info, _ = _call("load", self.model, {})

    def get_inputs(self) -> list[_Named]:
        return [_Named(n) for n in self._info["inputs"]]

    def get_outputs(self) -> list[_Named]:
        return [_Named(n) for n in self._info["outputs"]]

    def get_modelmeta(self) -> _Meta:
        return _Meta(self._info["meta"])

    def get_providers(self) -> list[str]:
        return get_available_providers()

    def io_binding(self) -> IOBinding:
        return IOBinding()

    def run(self, names: list[str] | None, inputs: dict) -> list[np.ndarray]:
        names = names or self._info["outputs"]
        if len(inputs) == 1:
            (value,) = inputs.values()
            if isinstance(value, Booked):  # prenotata da browser.py
                results = value.collect()
                return [results[n] for n in names]
        _, results = _call("run", self.model, inputs, {"outputs": names})
        return [results[n] for n in names]

    def highest(self, value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(argmax, max) sull'ultimo asse; le righe del gruppo si dividono fra i calcolatori."""
        name = self._info["inputs"][0]
        found = _call("run", self.model, {name: value}, {"divide": True, "reduce": "last"})[1]
        return found["winner"], found["top"]

    def run_with_iobinding(self, iobinding: IOBinding) -> None:
        iobinding.results = [OrtValue(v) for v in self.run(iobinding.wanted, iobinding.inputs)]


def get_available_providers() -> list[str]:
    return ["CPUExecutionProvider"]


def get_device() -> str:
    return "CPU"


def preload_dlls() -> None:
    pass
