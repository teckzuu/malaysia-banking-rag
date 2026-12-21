"""Local portfolio launcher. Uses synthetic demo accounts and a persistent demo DB."""
import asyncio
import errno
import os
import secrets
import socket
import webbrowser
from pathlib import Path

import uvicorn
import identity


HOST = "127.0.0.1"


def bind_demo():
    """Reserve the actual listener before rotating any credentials."""
    try:
        port = int(os.getenv("DEMO_PORT", "8000"))
        if not 0 <= port <= 65535:
            raise ValueError
    except ValueError:
        raise SystemExit("DEMO_PORT must be an integer from 0 to 65535.") from None

    listener = socket.socket()
    try:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            listener.bind((HOST, port))
        except OSError as exc:
            if exc.errno not in (errno.EADDRINUSE, errno.EACCES) or not port:
                raise
            print(f"Port {port} unavailable. Selecting a free local port.")
            listener.bind((HOST, 0))
        listener.listen()
        return listener
    except OSError:
        listener.close()
        raise


class DemoServer(uvicorn.Server):
    async def startup(self, sockets=None):
        await super().startup(sockets=sockets)
        if self.started:
            port = sockets[0].getsockname()[1]
            url = f"http://{HOST}:{port}"
            print(f"Open {url} and use the credentials above. Stop with Ctrl+C.", flush=True)
            if os.getenv("DEMO_BROWSER", "1") == "1":
                await asyncio.to_thread(webbrowser.open, url)


def run_demo(listener):
    os.environ.update(PYTHON_DOTENV_DISABLED="1", LLM_API_KEY="", POLICY_OFFLINE="1",
                      REFUND_MODE="mcp", TOOL_TIMEOUT="40", JWT_SECRET=secrets.token_urlsafe(48))
    os.environ["POLICY_DB"] = str(Path(__file__).with_name("demo.sqlite3"))
    print("Local mock accounts for this session only. Use sample data only.")
    for role in identity.ROLES:
        password = secrets.token_urlsafe(12)
        name = "demo-" + role
        salt = secrets.token_hex(16)
        with identity.db() as run:
            run("""INSERT INTO accounts(service, username, role, salt, digest)
                VALUES (?,?,?,?,?) ON CONFLICT(service,username) DO UPDATE SET
                salt=excluded.salt,digest=excluded.digest,role=excluded.role""",
                (identity.SERVICE, name, role, salt, identity.digest(password, salt)))
        print(f"  {name}    {password}")
    config = uvicorn.Config("app:app", host=HOST, port=listener.getsockname()[1])
    DemoServer(config).run(sockets=[listener])


def main():
    with bind_demo() as listener:
        run_demo(listener)


if __name__ == "__main__":
    main()
