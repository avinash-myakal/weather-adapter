# =========================
# weather_adapter.py  (full)
# =========================
from __future__ import annotations

import importlib.util
import io
import json
import logging
import os
import sys
import threading
import time
import uuid
from contextlib import redirect_stdout
from typing import Any, Dict, Tuple, Union, Optional

import requests
from flask import Flask, jsonify, request


# ----------------------- Registration & logging ----------------------- #

def _public_base_url(default_service: str) -> str:
    url = os.getenv("ADAPTER_PUBLIC_URL")
    if url:
        return url.rstrip("/")
    host = os.getenv("ADAPTER_PUBLIC_HOST") or os.getenv("ADAPTER_SERVICE") or default_service
    port = os.getenv("ADAPTER_PUBLIC_PORT") or os.getenv("ADAPTER_PORT", "8000")
    return f"http://{host}:{port}"

def _registry_post(url: str, payload: Dict[str, Any], timeout: Union[float, Tuple[float, float]]) -> requests.Response:
    return requests.post(url, json=payload, timeout=timeout)

def register_with_registry(app_name: str, description: str, endpoints: list[str], logger: logging.Logger) -> None:
    registry = os.getenv("REGISTRY_ENDPOINT")
    if not registry:
        logger.info("REGISTRY_ENDPOINT not set; skipping auto-registration")
        return

    base_url = _public_base_url(default_service=f"{app_name}-adapter")
    version = os.getenv("MODEL_VERSION", "1.0.0")
    max_workers = int(os.getenv("MODEL_MAX_WORKERS", "1"))
    used_workers = int(os.getenv("MODEL_USED_WORKERS", "0"))

    first_timeout: Tuple[float, float] = (
        float(os.getenv("REGISTRY_FIRST_CONNECT_TIMEOUT", "3.05")),
        float(os.getenv("REGISTRY_FIRST_READ_TIMEOUT", "15")),
    )
    retry_timeout: Tuple[float, float] = (
        float(os.getenv("REGISTRY_RETRY_CONNECT_TIMEOUT", "3.05")),
        float(os.getenv("REGISTRY_RETRY_READ_TIMEOUT", "5")),
    )

    new_api_url = f"{registry.rstrip('/')}/registry/"
    old_api_url = f"{registry.rstrip('/')}/models/register"

    def attempt_once(initial: bool) -> bool:
        timeout = first_timeout if initial else retry_timeout
        # new API
        try:
            payload_new = {
                "name": app_name,
                "uri": base_url,
                "version": version,
                "max_workers": max_workers,
                "used_workers": used_workers,
            }
            r = _registry_post(new_api_url, payload_new, timeout=timeout)
            if r.status_code == 404:
                raise FileNotFoundError("new /registry/ not found; fallback to /models/register")
            r.raise_for_status()
            logger.info("Registered with registry (new API) at %s", new_api_url)
            return True
        except FileNotFoundError:
            pass
        except Exception as e:
            logger.warning("New API registration failed: %s", e)

        # old API
        try:
            payload_old = {
                "name": app_name,
                "description": description,
                "url": base_url,
                "endpoints": endpoints,
            }
            r = _registry_post(old_api_url, payload_old, timeout=timeout)
            r.raise_for_status()
            logger.info("Registered with registry (old API) at %s", old_api_url)
            return True
        except Exception as e:
            logger.warning("Old API registration failed: %s", e)
            return False

    if not attempt_once(initial=True):
        logger.info("Will retry registration in background until success...")

    def heartbeat() -> None:
        while True:
            ok = attempt_once(initial=False)
            time.sleep(60 if ok else 10)

    threading.Thread(target=heartbeat, daemon=True).start()


# ------------------------------ Run lifecycle ----------------------------- #

class RunState:
    PENDING = "PENDING"
    INITIALISED = "INITIALISED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    ERROR = "ERROR"

# ---- stdout tee so prints reach docker logs while still being captured ----
class _StdoutTee(io.TextIOBase):
    def __init__(self, *streams):
        self._streams = streams
    def write(self, s):
        for st in self._streams:
            try:
                st.write(s)
                st.flush()
            except Exception:
                pass
        return len(s)
    def flush(self):
        for st in self._streams:
            try:
                st.flush()
            except Exception:
                pass

class WeatherModelAdapter:
    """Receives requests, ingests JSON/file (scenario, etc.), runs final_weather_model.py."""

    def __init__(self) -> None:
        logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
        self.logger = logging.getLogger("WeatherModelAdapter")
        self._runs: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self.logger.info("WeatherModelAdapter started")

    def create_run(self) -> str:
        run_id = f"{os.getenv('RUN_ID_PREFIX', 'run')}-{uuid.uuid4()}"
        with self._lock:
            self._runs[run_id] = {
                "state": RunState.PENDING,
                "config": {},
                "thread": None,
                "result": None,
                "error": None,
            }
        return run_id

    def _merge_config(self, run_id: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            run = self._runs.get(run_id)
            if not run:
                raise KeyError(f"Run {run_id} not found")
            run["config"].update(cfg or {})
            return run

    def _extract_scenario(self, obj: Dict[str, Any]) -> Optional[str]:
        # Accept several common shapes from Airflow.
        candidate_keys = ("scenario", "climate_scenario", "SCENARIO")
        for k in candidate_keys:
            if k in obj and obj[k]:
                return str(obj[k]).strip()
        for nest in ("inputs", "params", "config"):
            nested = obj.get(nest)
            if isinstance(nested, dict):
                for k in candidate_keys:
                    if k in nested and nested[k]:
                        return str(nested[k]).strip()
        return None

    def initialise_run(self, run_id: str, config: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            run = self._runs.get(run_id)
            if not run:
                raise KeyError(f"Run {run_id} not found")
            if run["state"] not in [RunState.PENDING, RunState.INITIALISED]:
                return run
            run["config"].update(config or {})
            if "scenario" not in run["config"]:
                run["config"]["scenario"] = os.getenv("DEFAULT_SCENARIO", "8.5")
            run["state"] = RunState.INITIALISED
            return run

    def ingest_json_for_run(self, run_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        updated = self._merge_config(run_id, payload)
        scen = self._extract_scenario(payload)
        if scen:
            updated["config"]["scenario"] = scen
        return updated

    def start_run(self, run_id: str) -> Dict[str, Any]:
        with self._lock:
            run = self._runs.get(run_id)
            if not run:
                raise KeyError(f"Run {run_id} not found")
            if run["state"] in [RunState.RUNNING, RunState.SUCCEEDED, RunState.ERROR]:
                return run
            scenario = run["config"].get("scenario")
            if not scenario:
                run["state"] = RunState.ERROR
                run["error"] = "Missing 'scenario' (provide via JSON body or file upload)"
                return run

            env = os.environ.copy()
            env["SCENARIO"] = str(scenario)
            env["RUN_ID"] = run_id
            if "RSCRIPT" in run["config"]:
                env["RSCRIPT"] = str(run["config"]["RSCRIPT"])
            for var in [
                "S3_ENDPOINT","S3_ACCESS_KEY","S3_SECRET_KEY","S3_BUCKET",
                "S3_NETCDF_PREFIX","S3_OBS_PREFIX","S3_OUTPUT_PREFIX",
            ]:
                if var in run["config"]:
                    env[var] = str(run["config"][var])

            run["state"] = RunState.RUNNING
            t = threading.Thread(target=self._exec_run, args=(run_id, env), daemon=True)
            run["thread"] = t
            t.start()
            return run

    def _exec_run(self, run_id: str, env: Dict[str, str]) -> None:
        try:
            original_env = os.environ.copy()
            os.environ.update(env)
            try:
                module = _load_weather_model_in_this_thread("final_weather_model.py")
                self.logger.info("Loaded final_weather_model.py in run thread")

                # Tee stdout: prints go to Docker logs (sys.stdout) AND to buffer for parsing
                buf = io.StringIO()
                tee = _StdoutTee(sys.stdout, buf)
                with redirect_stdout(tee):
                    result = module.run_weather_model()

                lines = buf.getvalue().strip().splitlines()
            finally:
                os.environ.clear()
                os.environ.update(original_env)

            # Prefer a dict returned by the model; else try last JSON line
            if isinstance(result, dict):
                out = result
            else:
                out = {}
                if lines:
                    try:
                        out = json.loads(lines[-1])
                    except Exception:
                        out = {"message": "Weather model completed"}

            with self._lock:
                run = self._runs.get(run_id)
                if run:
                    run["state"] = RunState.SUCCEEDED
                    run["result"] = out

        except Exception as e:
            logging.getLogger("WeatherModelAdapter").exception("Run %s failed", run_id)
            with self._lock:
                run = self._runs.get(run_id)
                if run:
                    run["state"] = RunState.ERROR
                    run["error"] = str(e)

    def get_run(self, run_id: str) -> Dict[str, Any]:
        with self._lock:
            run = self._runs.get(run_id)
            if not run:
                raise KeyError(f"Run {run_id} not found")
            return run

    def remove_run(self, run_id: str) -> None:
        with self._lock:
            self._runs.pop(run_id, None)


# ------------------------------- Module loader ---------------------------- #

def _load_weather_model_in_this_thread(module_filename: str) -> Any:
    file_path = os.path.join(os.path.dirname(__file__), module_filename)
    spec = importlib.util.spec_from_file_location("weather_model_module", file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load weather model module from {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore
    if not hasattr(module, "run_weather_model"):
        raise AttributeError("final_weather_model.run_weather_model() is missing")
    return module


# --------------------------------- Flask app ------------------------------- #

def create_app() -> Flask:
    adapter = WeatherModelAdapter()
    app = Flask(__name__)

    register_with_registry(
        app_name=os.getenv("MODEL_NAME", "weather_model"),
        description=os.getenv("MODEL_DESCRIPTION", "Generates EPW weather files from NetCDF inputs"),
        endpoints=[
            "/model/request",
            "/model/initialize/<run_id>",
            "/model/config/<run_id>",
            "/model/config-file/<run_id>",
            "/model/run/<run_id>",
            "/model/status/<run_id>",
            "/model/results/<run_id>",
            "/model/remove/<run_id>",
            "/healthz",
        ],
        logger=adapter.logger,
    )

    @app.get("/healthz")
    def healthz():
        return jsonify({"ok": True})

    @app.post("/model/request")
    def request_run():
        return jsonify({"run_id": adapter.create_run()})

    @app.post("/model/initialize/<run_id>")
    def initialise(run_id: str):
        try:
            cfg = request.get_json() or {}
            run = adapter.initialise_run(run_id, cfg)
            return jsonify({"run_id": run_id, "state": run["state"], "config": run["config"]})
        except KeyError as e:
            return jsonify({"error": str(e)}), 404

    @app.post("/model/config/<run_id>")
    def config_json(run_id: str):
        try:
            payload = request.get_json(force=True, silent=False) or {}
            run = adapter.ingest_json_for_run(run_id, payload)
            return jsonify({"run_id": run_id, "state": run["state"], "config": run["config"]})
        except Exception as e:
            return jsonify({"error": str(e)}), 400

    @app.post("/model/config-file/<run_id>")
    def config_file(run_id: str):
        try:
            if "file" not in request.files:
                return jsonify({"error": "No file part 'file' in request"}), 400
            f = request.files["file"]
            data = json.loads(f.read().decode("utf-8"))
            run = adapter.ingest_json_for_run(run_id, data)
            return jsonify({"run_id": run_id, "state": run["state"], "config": run["config"]})
        except Exception as e:
            return jsonify({"error": str(e)}), 400

    @app.post("/model/run/<run_id>")
    def run(run_id: str):
        try:
            info = adapter.start_run(run_id)
            code = 400 if info["state"] == RunState.ERROR else 200
            return jsonify({"run_id": run_id, "state": info["state"], "error": info.get("error")}), code
        except KeyError as e:
            return jsonify({"error": str(e)}), 404

    @app.get("/model/status/<run_id>")
    def status(run_id: str):
        try:
            info = adapter.get_run(run_id)
            return jsonify({"run_id": run_id, "state": info["state"], "error": info.get("error")})
        except KeyError as e:
            return jsonify({"error": str(e)}), 404

    @app.get("/model/results/<run_id>")
    def results(run_id: str):
        try:
            info = adapter.get_run(run_id)
            if info["state"] != RunState.SUCCEEDED:
                return jsonify({"run_id": run_id, "state": info["state"], "error": info.get("error")}), 400
            return jsonify({"run_id": run_id, "state": info["state"], "result": info.get("result", {})})
        except KeyError as e:
            return jsonify({"error": str(e)}), 404

    @app.delete("/model/remove/<run_id>")
    def remove(run_id: str):
        adapter.remove_run(run_id)
        return jsonify({"ok": True})

    return app

def main() -> None:
    app = create_app()
    host = os.getenv("ADAPTER_HOST", "0.0.0.0")
    port = int(os.getenv("ADAPTER_PORT", "8000"))
    app.run(host=host, port=port)

if __name__ == "__main__":
    main()

# 👇 expose a module-level 'app' so gunicorn 'weather_adapter:app' also works
app = create_app()
