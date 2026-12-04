"""EXECUTION layer, connection side: the one way every script gets a robot handle.

1 Dec 2026: the connection is normally held by the perception engine (scripts/perception_engine.py),
which replaced scripts/robot_server.py. The engine serves the same robot calls as before, plus
engine requests (frames, detections, world state) through RobotProxy.engine(op, **kwargs), and it
records when a motion call ran so detections only use frames from after the arm settled.

The Ned2's PyNiryo server (TCP port 40001) serves one client at a time. When vision_gui.py
is running it holds that connection, and shares it through a small broker on this Mac
(127.0.0.1 only, password-protected). Scripts then send their robot calls through the GUI
instead of opening a second connection that would hang.

    from execution.connection import connect
    robot = connect(host)    # via vision_gui.py if it is running, otherwise a direct NiryoRobot

The connection can be held either by scripts/perception_engine.py (recommended: NedVision and
scripts are all clients, and the GUI can be restarted without dropping the robot) or, if no
server is running, by vision_gui.py itself.

Viewers (vision_gui.py) can connect alongside one controlling script. A second controlling
script is refused, so two trial runs can never drive the arm at once.

Set NED2_DIRECT=1 to always connect directly (nothing else may hold the robot then).
"""
import os
import secrets
import sys
import threading
from multiprocessing import AuthenticationError
from multiprocessing.connection import Client, Listener
from pathlib import Path

BROKER_ADDR = ("127.0.0.1", int(os.environ.get("NED2_BROKER_PORT", "8009")))
KEY_FILE = Path.home() / ".ned2_broker_key"   # outside the project, so it never reaches git
OWNER_FILE = Path.home() / ".ned2_owner.json" # 4 Dec 2026: who holds the robot (and the Bolt) right now


def _pid_alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError, TypeError):
        return False


def read_owner():
    """{owner, pid, folder, started, holds_bolt} of the live process sharing the robot, or None.

    A file left by a process that has died (crash, kill -9) is ignored."""
    try:
        import json
        o = json.loads(OWNER_FILE.read_text())
    except (OSError, ValueError):
        return None
    return o if _pid_alive(o.get("pid")) else None


def owner_text(o):
    """'perception_engine.py (ThirdYearProject, pid 4121, since 14:02:11)'."""
    return (f"{o.get('owner')} ({o.get('folder')}, pid {o.get('pid')}, since {str(o.get('started', ''))[11:19]})")


def write_owner(owner, holds_bolt=False):
    import json
    from datetime import datetime
    try:
        OWNER_FILE.write_text(json.dumps({"owner": owner, "pid": os.getpid(), "folder": Path.cwd().name,
                                          "started": datetime.now().isoformat(timespec="seconds"),
                                          "holds_bolt": bool(holds_bolt)}))
    except OSError:
        pass


def clear_owner():
    try:
        import json
        if json.loads(OWNER_FILE.read_text()).get("pid") == os.getpid():
            OWNER_FILE.unlink()
    except (OSError, ValueError):
        pass
VIEWERS = {"vision_gui.py"}                    # may connect alongside the controlling script
                                               # ("vision_gui.py#frames" etc. count as viewers too)


def is_viewer(name):
    return str(name).split("#")[0] in VIEWERS


def connect(host, name=None, quiet=False):
    """Return a robot handle: the shared connection if available, else a direct one."""
    if os.environ.get("NED2_DIRECT") != "1":
        proxy = _try_broker(host, name, quiet)
        if proxy is not None:
            return proxy
    from pyniryo import NiryoRobot
    return NiryoRobot(host)


def connect_engine(host, name=None, quiet=False):
    """The perception engine's shared connection. Exits with a hint if the engine is not running."""
    proxy = _try_broker(host, name, quiet) if os.environ.get("NED2_DIRECT") != "1" else None
    if proxy is None or not proxy.has_engine:
        if proxy is not None:
            proxy.close_connection()
        raise SystemExit("The perception engine is not running. Start it first (./start_ned2.sh, or "
                         "python3 scripts/perception_engine.py in its own terminal).")
    return proxy


def engine_info():
    """The probe reply ({"host", "owner", "engine": bool}) or None if nothing is sharing the robot."""
    try:
        conn = Client(BROKER_ADDR, authkey=KEY_FILE.read_bytes())
        conn.send(("probe",))
        status, info = conn.recv()
        conn.close()
        return info if status == "ok" else None
    except Exception:
        return None


def broker_available():
    """True if a robot server (or a GUI sharing its connection) is accepting scripts."""
    try:
        conn = Client(BROKER_ADDR, authkey=KEY_FILE.read_bytes())
        conn.send(("probe",))
        ok = conn.recv()[0] == "ok"
        conn.close()
        return ok
    except Exception:
        return False


def _try_broker(host, name=None, quiet=False):
    try:
        key = KEY_FILE.read_bytes()
    except OSError:
        return None                      # nothing has shared the robot yet, or it has stopped
    try:
        conn = Client(BROKER_ADDR, authkey=key)
    except (OSError, EOFError, AuthenticationError):
        return None                      # nothing listening, or a stale key
    try:
        conn.send(("hello", name or Path(sys.argv[0]).name, host))
        status, info = conn.recv()
    except (OSError, EOFError):
        return None
    if status != "ok":
        conn.close()
        raise SystemExit(f"The shared robot connection refused this script: {info}")
    if host and info.get("host") != host and not quiet:
        print(f"Note: the shared connection is to {info.get('host')}, not {host}. Using it anyway.")
    if not quiet:
        print(f"Using the shared robot connection from {info.get('owner', 'vision_gui.py')} ({info.get('host')}).")
    return RobotProxy(conn, info.get("host"), bool(info.get("engine")))


class RobotProxy:
    """Looks like a NiryoRobot; every method call is run by vision_gui.py on its connection."""

    def __init__(self, conn, host, has_engine=False):
        self._conn, self.host, self.has_engine = conn, host, has_engine
        self._lock = threading.Lock()

    def engine(self, op, **kwargs):
        """A perception engine request (frames, detect, observe, state, ...)."""
        if not self.has_engine:
            raise RuntimeError("the shared connection is not the perception engine")
        with self._lock:
            self._conn.send(("engine", op, kwargs))
            status, value = self._conn.recv()
        if status == "err":
            raise value
        return value

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)

        def call(*args, **kwargs):
            with self._lock:
                self._conn.send(("call", name, args, kwargs))
                status, value = self._conn.recv()
            if status == "err":
                raise value
            return value

        call.__name__ = name
        return call

    def broker_clients(self):
        """Names of every client currently connected to the shared connection."""
        with self._lock:
            self._conn.send(("clients",))
            return self._conn.recv()[1]

    def close_connection(self):
        """Ends this client's session only. The shared robot connection stays open."""
        # Wait (briefly) for any call another thread has in flight on this socket.
        got = self._lock.acquire(timeout=5)
        try:
            self._conn.send(("bye",))
        except Exception:
            pass
        finally:
            self._conn.close()
            if got:
                self._lock.release()


class RobotBroker:
    """Owns the sharing: runs robot calls from connected clients one at a time, under one lock.

    Used by scripts/perception_engine.py and, when no server is running, by vision_gui.py.
    on_client(name) is told when the controlling script changes (None when it leaves).
    on_drop() is called when a robot call fails with a connection error, so the owner can reconnect.
    """

    def __init__(self, get_robot, lock, host, log=print, on_client=None, on_drop=None, owner="vision_gui.py",
                 handlers=None, before_call=None, after_call=None):
        self.get_robot, self.lock, self.host, self.log, self.owner = get_robot, lock, host, log, owner
        self.on_client = on_client or (lambda name: None)
        self.on_drop = on_drop or (lambda: None)
        # perception engine: {op: fn(client_name, **kwargs)}, and hooks round every robot call
        self.handlers = handlers or {}
        self.before_call = before_call or (lambda method, args=(), kwargs=None: None)
        self.after_call = after_call or (lambda method, ok: None)
        self.client = None          # the controlling script, if any
        self.viewers = []
        self._client_lock = threading.Lock()
        self._listener = None
        self._key = None

    def start(self):
        # 4 Dec 2026: refuse with a clear message if another server already shares the robot
        # (robot_server.py, perception_engine.py and vision_gui.py all use the same port)
        other = read_owner()
        if other and other.get("pid") != os.getpid():
            raise OSError(f"the robot is already shared by {owner_text(other)}; stop it first (Ctrl+C in its window)")
        self._key = secrets.token_bytes(32)
        self._listener = Listener(BROKER_ADDR, authkey=self._key)
        KEY_FILE.write_bytes(self._key)
        os.chmod(KEY_FILE, 0o600)
        write_owner(self.owner, getattr(self, "holds_bolt", False))
        threading.Thread(target=self._accept, daemon=True).start()
        self.log(f"Sharing the robot connection with scripts on {BROKER_ADDR[0]}:{BROKER_ADDR[1]}")

    def stop(self):
        clear_owner()
        if self._listener is not None:
            listener, self._listener = self._listener, None
            try:
                listener.close()
            except Exception:
                pass
        try:
            if KEY_FILE.read_bytes() == self._key:
                KEY_FILE.unlink()
        except OSError:
            pass

    def _accept(self):
        while self._listener is not None:
            try:
                conn = self._listener.accept()
            except AuthenticationError:
                continue
            except (OSError, EOFError):
                if self._listener is None:
                    return
                continue
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn):
        try:
            hello = conn.recv()
            if hello and hello[0] == "probe":
                conn.send(("ok", {"host": self.host, "owner": self.owner, "engine": bool(self.handlers)}))
                conn.close()
                return
            name = str(hello[1]) if hello and hello[0] == "hello" else "unknown script"
        except (OSError, EOFError):
            conn.close()
            return
        viewer = is_viewer(name)
        with self._client_lock:
            if viewer:
                self.viewers.append(name)
            elif self.client is not None:
                conn.send(("refused", f"{self.client} is already using the robot. Wait for it to finish."))
                conn.close()
                return
            else:
                self.client = name
        quiet = "#" in name                      # the GUI's frame streams: do not log them
        if not viewer:
            self.on_client(name)
        if not quiet:
            self.log(f"{name} connected{' (viewer)' if viewer else ''}")
        try:
            conn.send(("ok", {"host": self.host, "owner": self.owner, "engine": bool(self.handlers)}))
            while True:
                msg = conn.recv()
                if msg[0] == "bye":
                    break
                if msg[0] == "clients":
                    with self._client_lock:
                        conn.send(("ok", self.viewers + ([self.client] if self.client else [])))
                    continue
                if msg[0] == "engine":
                    _, op, kwargs = msg
                    fn = self.handlers.get(op)
                    try:
                        if fn is None:
                            raise AttributeError(f"unknown engine request {op!r}")
                        reply = ("ok", fn(name, **kwargs))
                    except Exception as e:
                        reply = ("err", e)
                    try:
                        conn.send(reply)
                    except Exception as e:
                        conn.send(("err", RuntimeError(f"engine {op}: {type(e).__name__}: {e}")))
                    continue
                _, method, args, kwargs = msg
                if method.startswith("_") or method == "close_connection":
                    reply = ("err", AttributeError(f"{method} is not available through the shared connection"))
                else:
                    ok = False
                    try:
                        robot = self.get_robot()
                        with self.lock:
                            self.before_call(method, args, kwargs)
                            try:
                                reply = ("ok", getattr(robot, method)(*args, **kwargs))
                                ok = True
                            finally:
                                self.after_call(method, ok)
                    except Exception as e:
                        reply = ("err", e)
                        if isinstance(e, OSError) or "NotConnected" in type(e).__name__:
                            self.on_drop()
                try:
                    conn.send(reply)
                except Exception as e:           # result or error could not be pickled
                    conn.send(("err", RuntimeError(f"{method}: {type(e).__name__}: {e}")))
        except (OSError, EOFError):
            pass                                 # script exited or was interrupted
        finally:
            with self._client_lock:
                if viewer:
                    self.viewers.remove(name)
                else:
                    self.client = None
            if not viewer:
                self.on_client(None)
            if not quiet:
                self.log(f"{name} disconnected")
            conn.close()
