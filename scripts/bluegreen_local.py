"""Blue/Green local, sans Docker.

Deux copies de l'API tournent en parallèle (blue : 8001, green : 8002).
Un petit proxy sur le port 8080 envoie les requêtes à la couleur active.
Basculer = démarrer l'autre couleur, vérifier /health, puis changer la
couleur active : les requêtes en cours ne sont jamais coupées.

Commandes :
  python scripts/bluegreen_local.py start             # lance blue, green et le proxy
  python scripts/bluegreen_local.py status            # état des 3 services
  python scripts/bluegreen_local.py switch            # bascule vers l'autre couleur
  python scripts/bluegreen_local.py switch blue       # bascule vers une couleur précise
  python scripts/bluegreen_local.py stop              # arrête tout
"""
import http.client
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / ".bluegreen"
ACTIVE_FILE = BASE / "ACTIVE"
PIDS_FILE = BASE / "pids.json"
MODEL = ROOT / "models" / "best.pt"
PORTS = {"blue": 8001, "green": 8002}
PROXY_PORT = 8088
HEALTH_TIMEOUT = 120  # secondes (le chargement du modèle peut être long)


# ---------- utilitaires ----------
def read_active() -> str:
    try:
        color = ACTIVE_FILE.read_text().strip()
    except OSError:
        return "blue"
    return color if color in PORTS else "blue"


def load_pids() -> dict:
    try:
        return json.loads(PIDS_FILE.read_text())
    except (OSError, ValueError):
        return {}


def save_pids(pids: dict) -> None:
    BASE.mkdir(exist_ok=True)
    PIDS_FILE.write_text(json.dumps(pids))


def http_status(port: int, path: str = "/health") -> int:
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        conn.request("GET", path)
        return conn.getresponse().status
    except OSError:
        return 0


def wait_healthy(port: int, timeout: int = HEALTH_TIMEOUT) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if http_status(port) == 200:
            return True
        time.sleep(2)
    return False


def kill(pid: int) -> None:
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
            )
        else:
            os.kill(pid, signal.SIGTERM)
    except OSError:
        pass


def spawn(cmd: list, cwd: Path, log_name: str) -> int:
    BASE.mkdir(exist_ok=True)
    log = open(BASE / log_name, "ab")
    flags = 0
    if os.name == "nt":
        flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )
    proc = subprocess.Popen(
        cmd, cwd=cwd, stdout=log, stderr=log, creationflags=flags
    )
    return proc.pid


# ---------- gestion des couleurs ----------
def prepare(color: str) -> Path:
    """Copie le code de l'API et le modèle actuel dans le dossier de la couleur."""
    if not MODEL.exists():
        sys.exit(f"Modèle introuvable : {MODEL}")
    target = BASE / color
    if (target / "backend").exists():
        shutil.rmtree(target / "backend")
    shutil.copytree(
        ROOT / "backend",
        target / "backend",
        ignore=shutil.ignore_patterns("tests", "__pycache__"),
    )
    (target / "models").mkdir(parents=True, exist_ok=True)
    shutil.copy2(MODEL, target / "models" / "best.pt")
    return target


def start_color(color: str) -> None:
    target = prepare(color)
    pid = spawn(
        [
            sys.executable, "-m", "uvicorn", "backend.app.server:app",
            "--host", "127.0.0.1", "--port", str(PORTS[color]),
        ],
        target,
        f"{color}.log",
    )
    pids = load_pids()
    pids[color] = pid
    save_pids(pids)


def stop_color(color: str) -> None:
    pids = load_pids()
    if color in pids:
        kill(pids.pop(color))
        save_pids(pids)
        time.sleep(1)


# ---------- proxy ----------
class Proxy(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _forward(self):
        color = read_active()  # relu à chaque requête : bascule instantanée
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None
        headers = {
            k: v for k, v in self.headers.items()
            if k.lower() not in ("host", "connection")
        }
        try:
            conn = http.client.HTTPConnection(
                "127.0.0.1", PORTS[color], timeout=120
            )
            conn.request(self.command, self.path, body=body, headers=headers)
            resp = conn.getresponse()
            data = resp.read()
        except OSError:
            data = b'{"detail":"Backend indisponible"}'
            self.send_response(502)
            self._cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.send_response(resp.status)
        skip = ("transfer-encoding", "connection", "content-length",
                "access-control-allow-origin")
        for k, v in resp.getheaders():
            if k.lower() not in skip:
                self.send_header(k, v)
        self._cors()
        self.send_header("X-Served-By", color)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = do_PUT = do_DELETE = _forward


def run_proxy() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", PROXY_PORT), Proxy)
    server.serve_forever()


# ---------- commandes ----------
def cmd_start() -> None:
    BASE.mkdir(exist_ok=True)
    if not ACTIVE_FILE.exists():
        ACTIVE_FILE.write_text("blue")
    for color in PORTS:
        print(f"Démarrage de {color} (port {PORTS[color]})...")
        start_color(color)
    pids = load_pids()
    pids["proxy"] = spawn(
        [sys.executable, str(Path(__file__).resolve()), "proxy"],
        ROOT,
        "proxy.log",
    )
    save_pids(pids)
    print("Attente du chargement du modèle (jusqu'à 2 minutes)...")
    for color in PORTS:
        ok = wait_healthy(PORTS[color])
        print(f"  {color} : {'OK' if ok else 'ECHEC (voir .bluegreen/' + color + '.log)'}")
    print(f"\nProxy : http://localhost:{PROXY_PORT}  (actif : {read_active()})")


def cmd_status() -> None:
    print(f"Couleur active : {read_active()}")
    for color, port in PORTS.items():
        code = http_status(port)
        print(f"  {color:5} port {port} : {'healthy' if code == 200 else 'arrêté ou KO'}")
    code = http_status(PROXY_PORT)
    print(f"  proxy port {PROXY_PORT} : {'OK' if code == 200 else 'arrêté ou KO'}")


def cmd_switch(new: str = "") -> None:
    cur = read_active()
    if not new:
        new = "green" if cur == "blue" else "blue"
    if new not in PORTS:
        sys.exit("Usage : switch [blue|green]")
    print(f"Actif : {cur} -> nouveau : {new}")
    stop_color(new)
    start_color(new)
    print("Attente de /health sur la nouvelle couleur...")
    if not wait_healthy(PORTS[new]):
        print(f"Health KO : pas de bascule, {cur} reste actif")
        sys.exit(1)
    ACTIVE_FILE.write_text(new)
    print(f"Bascule faite : {new} est actif.")
    print(f"Retour arrière : python scripts/bluegreen_local.py switch {cur}")


def cmd_stop() -> None:
    for name, pid in load_pids().items():
        kill(pid)
        print(f"Arrêté : {name}")
    save_pids({})


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else ""
    if action == "start":
        cmd_start()
    elif action == "status":
        cmd_status()
    elif action == "switch":
        cmd_switch(sys.argv[2] if len(sys.argv) > 2 else "")
    elif action == "stop":
        cmd_stop()
    elif action == "proxy":
        run_proxy()
    else:
        print(__doc__) 
