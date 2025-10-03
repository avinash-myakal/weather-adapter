# weather_adapter.py
from __future__ import annotations

import importlib.util
import io
import json
import logging
import os
import threading
import time
import uuid
from contextlib import redirect_stdout
from typing import Any, Dict, Tuple, Union

import requests
from flask import Flask, jsonify, request


# ----------------------- utils: model loader & url ----------------------- #
def _load_weather_model_in_this_thread() -> Any:
    """
    Import the weather model module on *this* thread.

    Why:
      rpy2 keeps its active converter in a ContextVar. If we import the model
      (and thus initialize rpy2) on the main thread but execute on a different
      worker thread, conversions may look 'missing'. Importing here ensures
      rpy2 initializes on the same thread we run on.
    """
    # (Best-effort) ensure rpy2 converters are active on this thread
    try:
        import rpy2.robjects as ro  # noqa: F401
        from rpy2.robjects import pandas2ri, numpy2ri
        pandas2ri.activate()
        numpy2ri.activate()
    except Exception:
        # If rpy2 isn't used by the model until later import, that's fine.
        pass

    file_path = os.path.join(os.path.dirname(__file__), "mm_final_weather_model.py")
    spec = importlib.util.spec_from_file_location("weather_model_module", file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load weather model module from {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore
    return module


def _public_base_url(default_service: str) -> str:
    # 0.0.0.0 is not reachable from other containers; advertise a resolvable DNS name.
    url = os.getenv("ADAPTER_PUBLIC_URL")
    if url:
        return url.rstrip("/")
    host = os.getenv("ADAPTER_PUBLIC_HOST") or os.getenv("ADAPTER_SERVICE") or default_service
    port = os.getenv("ADAPTER_PUBLIC_PORT") or os.getenv("ADAPTER_PORT", "8000")
    return f"http://{host}:{port}"


def _registry_post(
    url: str,
    payload: Dict[str, Any],
    timeout: Union[float, Tuple[float, float]] = 5.0,
) -> requests.Response:
    return requests.post(url, json=payload, timeout=timeout)


def register_with_registry(app_name: str, description: str, endpoints: list[str], logger: logging.Logger) -> None:
    """Autoregister; prefer /registry/ (new API), fallback to /models/register (old)."""
    registry = os.getenv("REGISTRY_ENDPOINT")
    if not registry:
        logger.info("REGISTRY_ENDPOINT not set; skipping auto-registration")
        return

    base_url = _public_base_url(default_service=f"{app_name}-adapter")
    version = os.getenv("MODEL_VERSION", "1.0.0")
    max_workers = int(os.getenv("MODEL_MAX_WORKERS", "1"))
    used_workers = int(os.getenv("MODEL_USED_WORKERS", "0"))

    # First-attempt timeouts (tunable via env)
    first_connect = float(os.getenv("REGISTRY_FIRST_CONNECT_TIMEOUT", "3.05"))
    first_read = float(os.getenv("REGISTRY_FIRST_READ_TIMEOUT", "15"))
    first_timeout: Tuple[float, float] = (first_connect, first_read)

    # Retry/heartbeat timeouts (shorter, repeatable)
    retry_connect = float(os.getenv("REGISTRY_RETRY_CONNECT_TIMEOUT", "3.05"))
    retry_read = float(os.getenv("REGISTRY_RETRY_READ_TIMEOUT", "5"))
    retry_timeout: Tuple[float, float] = (retry_connect, retry_read)

    new_api_url = f"{registry.rstrip('/')}/registry/"
    old_api_url = f"{registry.rstrip('/')}/models/register"

    def attempt_once(initial: bool) -> bool:
        # Pick timeout based on whether it's the first attempt or a heartbeat retry
        timeout = first_timeout if initial else retry_timeout

        # Try new registry schema first
        try:
            payload_new = {
                "name": app_name,
                "uri": base_url,          # resolvable from registry/orchestrator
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

        # Fallback: old API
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

    # First try immediately, then heartbeat every 60s
    if not attempt_once(initial=True):
        logger.info("Will retry registration in background until success...")

    def heartbeat() -> None:
        while True:
            ok = attempt_once(initial=False)
            # Re-announce every 60s to keep last_seen fresh (idempotent on new API)
            time.sleep(60 if ok else 10)

    threading.Thread(target=heartbeat, daemon=True).start()


# ------------------------------ run lifecycle ----------------------------- #
class RunState:
    PENDING = "PENDING"
    INITIALISED = "INITIALISED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    ERROR = "ERROR"


class WeatherModelAdapter:
    def __init__(self) -> None:
        self.logger = logging.getLogger("WeatherModelAdapter")
        logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
        self._runs: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        # Do NOT import the model here (main thread). We load it inside the run thread.
        self.logger.info("WeatherModelAdapter started (model will be loaded per-run thread)")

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

    def initialise_run(self, run_id: str, config: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            run = self._runs.get(run_id)
            if not run:
                raise KeyError(f"Run {run_id} not found")
            if run["state"] not in [RunState.PENDING, RunState.INITIALISED]:
                return run
            run["config"].update(config or {})
            if "scenario" not in run["config"]:
                run["config"]["scenario"] = os.getenv("DEFAULT_SCENARIO", "")
            run["state"] = RunState.INITIALISED
            return run

    def start_run(self, run_id: str) -> Dict[str, Any]:
        with self._lock:
            run = self._runs.get(run_id)
            if not run:
                raise KeyError(f"Run {run_id} not found")
            if run["state"] in [RunState.RUNNING, RunState.SUCCEEDED, RunState.ERROR]:
                return run
            if not run["config"].get("scenario"):
                run["state"] = RunState.ERROR
                run["error"] = "Missing 'scenario'"
                return run

            env = os.environ.copy()
            env["SCENARIO"] = str(run["config"]["scenario"])
            env["RUN_ID"] = run_id
            # pass-through S3 vars if provided at init; otherwise rely on container env
            for var in [
                "S3_ENDPOINT", "S3_ACCESS_KEY", "S3_SECRET_KEY", "S3_BUCKET",
                "S3_NETCDF_PREFIX", "S3_OBS_PREFIX", "S3_OUTPUT_PREFIX",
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
                # Load the model *in this worker thread* (fix for rpy2 ContextVar)
                model_module = _load_weather_model_in_this_thread()
                self.logger.info("Weather model module loaded successfully (thread-local)")

                buf = io.StringIO()
                with redirect_stdout(buf):
                    result = model_module.run_weather_model()  # type: ignore
                lines = buf.getvalue().strip().splitlines()
            finally:
                os.environ.clear()
                os.environ.update(original_env)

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
            self.logger.exception("Run %s failed", run_id)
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


# --------------------------------- Flask app ------------------------------- #
def create_app() -> Flask:
    adapter = WeatherModelAdapter()
    app = Flask(__name__)

    # Auto-register on startup (resolves 0.0.0.0 problem)
    register_with_registry(
        app_name=os.getenv("MODEL_NAME", "weather_model"),
        description=os.getenv("MODEL_DESCRIPTION", "Generates EPW weather files from NetCDF inputs"),
        endpoints=[
            "/model/request",
            "/model/initialize/<run_id>",
            "/model/run/<run_id>",
            "/model/status/<run_id>",
            "/model/results/<run_id>",
            "/model/remove/<run_id>",
        ],
        logger=adapter.logger,
    )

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
                return jsonify({"run_id": run_id, "state": info["state"], "error": info.get("error")}), 202
            return jsonify({"run_id": run_id, "state": info["state"], "result": info["result"]})
        except KeyError as e:
            return jsonify({"error": str(e)}), 404

    @app.post("/model/remove/<run_id>")
    def remove(run_id: str):
        adapter.remove_run(run_id)
        return jsonify({"status": "removed", "run_id": run_id})

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host=os.getenv("ADAPTER_HOST", "0.0.0.0"), port=int(os.getenv("ADAPTER_PORT", "8000")), debug=False)
