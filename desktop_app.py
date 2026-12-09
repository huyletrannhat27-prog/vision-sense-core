"""Standalone Windows Desktop wrapper for VisionSense AI using PyWebView + Streamlit."""

import atexit
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Optional
from urllib.error import URLError
from urllib.request import urlopen

import webview

BASE_DIR = Path(__file__).resolve().parent
WEB_APP_PATH = BASE_DIR / "web_app.py"
LOG_DIR = BASE_DIR / "logs"

APP_TITLE = "VisionSense AI - Real-Time Object & Dimension Analyzer"
SERVER_HOST = "localhost"
SERVER_PORT = 8501
APP_URL = f"http://{SERVER_HOST}:{SERVER_PORT}"
HEALTH_URL = f"{APP_URL}/_stcore/health"

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def configure_logging() -> logging.Logger:
    """Configure file-backed logging (safe even when launched via pythonw.exe)."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / "desktop_app.log"
    handlers = [logging.FileHandler(log_file, encoding="utf-8")]
    if sys.stderr is not None:
        handlers.append(logging.StreamHandler(sys.stderr))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
    )
    return logging.getLogger(__name__)


def resolve_python_executable() -> str:
    """Resolve console python.exe in the active venv for running Streamlit."""
    current = Path(sys.executable)
    if os.name == "nt" and current.name.lower() == "pythonw.exe":
        console_python = current.with_name("python.exe")
        if console_python.is_file():
            return str(console_python)
    return str(current)


def start_streamlit_server(logger: logging.Logger) -> subprocess.Popen:
    """Launch the Streamlit server headlessly in a background process."""
    if not WEB_APP_PATH.is_file():
        raise FileNotFoundError(f"Could not find web_app.py at {WEB_APP_PATH}")

    python_exe = resolve_python_executable()
    cmd = [
        python_exe,
        "-m",
        "streamlit",
        "run",
        str(WEB_APP_PATH),
        "--server.headless",
        "true",
        "--server.port",
        str(SERVER_PORT),
        "--browser.gatherUsageStats",
        "false",
    ]
    logger.info("Starting Streamlit server: %s", " ".join(cmd))

    return subprocess.Popen(
        cmd,
        cwd=str(BASE_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=_CREATE_NO_WINDOW,
    )


def wait_for_server(
    process: subprocess.Popen,
    timeout_sec: float = 30.0,
    poll_interval: float = 0.25,
) -> None:
    """Block until Streamlit responds to health checks or raise on startup failure."""
    deadline = time.monotonic() + timeout_sec

    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"Streamlit server exited prematurely with code {process.returncode}."
            )
        try:
            with urlopen(HEALTH_URL, timeout=1.0) as response:
                if response.status == 200:
                    return
        except (URLError, OSError):
            pass
        time.sleep(poll_interval)

    raise TimeoutError(
        f"Timed out after {timeout_sec:.0f}s waiting for Streamlit at {APP_URL}."
    )


def stop_streamlit_server(
    process: Optional[subprocess.Popen],
    logger: logging.Logger,
) -> None:
    """Terminate the Streamlit server process tree cleanly to release all resources."""
    if process is None or process.poll() is not None:
        return

    logger.info("Stopping Streamlit server (PID=%d)...", process.pid)
    try:
        process.terminate()
        process.wait(timeout=3.0)
        logger.info("Streamlit server terminated cleanly.")
        return
    except subprocess.TimeoutExpired:
        pass
    except Exception:
        logger.exception("Error during graceful Streamlit termination.")

    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=_CREATE_NO_WINDOW,
                check=False,
            )
            logger.info("Force-killed Streamlit process tree (PID=%d).", process.pid)
            return
        except Exception:
            logger.exception("Failed to run taskkill for PID=%d.", process.pid)

    try:
        process.kill()
    except Exception:
        pass


def main() -> int:
    """Start Streamlit in the background, display Desktop window, and clean up on close."""
    logger = configure_logging()
    server_process: Optional[subprocess.Popen] = None

    def _cleanup() -> None:
        stop_streamlit_server(server_process, logger)

    atexit.register(_cleanup)

    try:
        server_process = start_streamlit_server(logger)
        wait_for_server(server_process, timeout_sec=30.0)
        logger.info("Streamlit ready at %s. Opening desktop window...", APP_URL)

        window = webview.create_window(
            APP_TITLE,
            APP_URL,
            width=1366,
            height=820,
            min_size=(1024, 680),
        )
        window.events.closed += _cleanup
        webview.start()
        return 0
    except Exception as exc:
        logger.exception("Desktop application failed: %s", exc)
        return 1
    finally:
        _cleanup()


if __name__ == "__main__":
    sys.exit(main())
