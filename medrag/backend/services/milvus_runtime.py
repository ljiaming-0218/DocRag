"""Keep embedded Milvus native libraries outside the API process on Windows."""

import atexit
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic, sleep


_lock = Lock()
_servers = {}


def _stop(process):
    if process.stdin:
        process.stdin.close()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


@atexit.register
def close_local_servers():
    with _lock:
        for process, _ in _servers.values():
            _stop(process)
        _servers.clear()


def local_uri(source: Path, timeout: int) -> str:
    source = source.resolve()
    source.parent.mkdir(parents=True, exist_ok=True)
    with _lock:
        previous = _servers.get(source)
        if previous and previous[0].poll() is None:
            return previous[1]
        if previous:
            _stop(previous[0])
            _servers.pop(source)

        with TemporaryDirectory(prefix="docrag-milvus-") as temp:
            ready = Path(temp) / "port"
            log_path = source.with_name(source.name + ".log")
            with log_path.open("ab") as log:
                process = subprocess.Popen(
                    [sys.executable, "-X", "faulthandler", "-m", "services.milvus_runtime", str(source), str(ready)],
                    cwd=Path(__file__).resolve().parents[1],
                    stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            try:
                deadline = monotonic() + timeout
                while monotonic() < deadline and process.poll() is None:
                    if ready.exists():
                        port = int(ready.read_text(encoding="ascii"))
                        uri = f"http://127.0.0.1:{port}"
                        _servers[source] = (process, uri)
                        return uri
                    sleep(0.1)
                raise RuntimeError("Local Milvus failed to start; see the database .log file")
            except BaseException:
                _stop(process)
                raise


if __name__ == "__main__":
    from services.windows_runtime import preload_msvc

    _msvc_runtime = preload_msvc()
    from milvus_lite.adapter.grpc.server import start_server_in_thread

    server, database, port = start_server_in_thread(sys.argv[1], host="127.0.0.1")
    try:
        target = Path(sys.argv[2])
        staging = target.with_suffix(".tmp")
        staging.write_text(str(port), encoding="ascii")
        staging.replace(target)
        sys.stdin.buffer.read(1)
    finally:
        server.stop(grace=2).wait(timeout=3)
        database.close()
