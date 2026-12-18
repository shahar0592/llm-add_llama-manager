#!/usr/bin/env python3
"""
llm-add (Windows) - download and configure GGUF models for llama-server (router mode)

  llm-add URL|PATH       download (resumable) or register a local .gguf. A link asks what the file is
                         (model / mmproj / MTP / LoRA) and saves it in the matching folder; a model then
                         gets a settings menu and a section in the INI
  llm-add URL --type T   skip the question: T = model | mmproj | mtp | lora
  llm-add --organize     one-time: sort .gguf files lying loose in the main folder into their folders
  llm-add --sync         add every .gguf in models/ that is missing from the INI
  llm-add --edit [NAME]  edit a model (no NAME: pick from a list; ".gguf" and
                         partial names are accepted)
  llm-add --fill [NAME]  fill MISSING keys of existing models from their GGUF
                         (context, jinja, sampling); never overwrites a value
  llm-add --global       edit the [*] section (hardware defaults for every model)
  llm-add --list         show models and their settings

llama-server builds (any llama.cpp build or fork that ships llama-server). They are found by scanning
the main folder and <main folder>/llama/: any folder holding a llama-server is a build, whatever
it is called. The active build is pinned so adding test builds never disrupts your running setup.
  llm-add --server start                 sync models and start the active llama-server in the background
  llm-add --server stop                  stop this installation's llama-server (and child processes)
  llm-add --server restart               stop and start the active llama-server
  llm-add --server status                show active build, PID, listen address, and log path
  llm-add --server update [ARCHIVE...]   install a new build from .zip/.7z/.rar (file dialog if omitted)
  llm-add --server use [NAME]            choose which build runs (matches tag, folder, or version)
  llm-add --server back                  switch back to the previously active build
  llm-add --server tag [NAME] [TAG]      label a build (use --server untag [NAME] to remove)
  llm-add --server list                  builds found, with tags and versions (* = active)
  llm-add --server remove [NAME]         delete a build folder (never the active one)

Settings & automation (SSH scripting / WinForms GUI backend):
  llm-add --show-config [--json]         show the settings in effect
  llm-add --list [--json]                show models and their settings
  llm-add --inspect [NAME|*] [--json]    show tiered Basic/Advanced/Expert schema & values
  llm-add --set NAME|* k=v ... [--json]  set flags non-interactively (k=true/false, k= to unset)
  llm-add --unset NAME|* k ... [--json]  remove flags non-interactively
  llm-add --api-key [ACTION] [--json]    manage API key: generate | set KEY | show | clear
  llm-add --diag [OUT.zip] [--json]      collect logs, config & system diagnostics into a .zip
  llm-add --print-env                    (used by the .bat files) print settings as `set` lines
  llm-add --wait-open                    (used by start-llama.vbs) wait for server, open web UI

Main folder = the folder above this tool's folder (any name, any drive, a USB stick is fine):
  <main folder>/models/  mmproj/  mtp/  lora/        the .gguf files, one folder per kind
  <main folder>/llama-models.ini                     the presets
  <main folder>/llama/<any folder>/llama-server.exe  llama builds/forks (also scanned directly under <main folder>/)
  <main folder>/<this tool's folder>/                llm-add.py, config.json

Env (all optional, they override config.json):
  LLM_ADD_CONFIG         config file           (default: config.json next to this script)
  LLM_ADD_ROOT           main folder           (default: the folder above this script's folder)
  LLM_ADD_MODELS_DIR     models directory      (default: <main folder>/models)
  LLM_ADD_INI            preset INI file       (default: <main folder>/llama-models.ini)
  LLM_ADD_SERVER         llama-server binary   (default: found by scanning the main folder)
  LLM_ADD_RESTART_CMD    command that restarts your server (only used for the hint)
"""
import argparse
import configparser
import functools
import io
import json
import os
import platform
import re
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import webbrowser
import zipfile
from pathlib import Path
from urllib.parse import unquote, urlparse

# ------------------------------------------------------------- settings
# No path is hard-coded here any more: everything comes from config.json (see load_config()).
IS_WIN = os.name == "nt"
SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = Path(os.environ.get("LLM_ADD_CONFIG") or SCRIPT_DIR / "config.json")
SERVER_EXE_NAME = "llama-server.exe" if IS_WIN else "llama-server"

# Filled in by apply_settings() at startup.
NO_SERVER = SCRIPT_DIR / "(no llama-server configured)"
CFG: dict = {}
ROOT = MODELS_DIR = INI_PATH = Path(".")
LLAMA_SERVER, SERVER_NOTE = NO_SERVER, ""
HOST, PORT = "0.0.0.0", 9931  # intentionally 0.0.0.0 for LAN / Tailscale remote access
RESTART_CMD = os.environ.get("LLM_ADD_RESTART_CMD", "")


def ini_path(p) -> str:
    """Path as written to the INI: forward slashes on Windows (no backslash-escape surprises)."""
    return Path(p).as_posix() if IS_WIN else str(p)

# [*] = HARDWARE defaults for every model. Written only when the INI has no [*].
# ctx-size and sampling are deliberately NOT here: they come per model from its GGUF.
GLOBAL_DEFAULTS = {
    "n-gpu-layers": "999",
    "flash-attn": "on",
    "parallel": "1",
    "cache-type-k": "q8_0",
    "cache-type-v": "q8_0",
    "sleep-idle-seconds": "600",
}
# Starting split for two GPUs (proportions, not GB). It is hardware- and model-specific and the
# ideal drifts as the context grows, so always verify with nvidia-smi.
GLOBAL_SPLIT_2GPU = "53,47"
MAX_SAFE_CTX = 32768         # cap for the context taken from the GGUF (protects your VRAM)
SAMPLING_KEYS = {"temp": "general.sampling.temp", "top-p": "general.sampling.top_p",
                 "top-k": "general.sampling.top_k", "min-p": "general.sampling.min_p"}

CTX_STEPS = [4096, 8192, 16384, 32768, 49152, 65536, 98304, 131072, 196608, 262144]
KV_TYPES = ["f16", "q8_0", "q4_0"]
# the only K/V pairs a default CUDA build can run with flash attention on the GPU
SAFE_KV_PAIRS = {("f16", "f16"), ("q8_0", "q8_0"), ("q4_0", "q4_0")}

CUSTOM_OK = {"ctx-size", "n-gpu-layers", "parallel", "sleep-idle-seconds", "chat-template-kwargs",
             "threads", "threads-batch", "batch-size", "ubatch-size", "rope-scale", "yarn-orig-ctx",
             "reasoning-budget", "cache-type-k", "cache-type-v", "fit-ctx", "fit-target",
             "load-mode", "lazy-mode", "cache-ram", "main-gpu", "image-min-tokens", "image-max-tokens",
             "n-predict", "draft-max", "draft-min", "n-gpu-layers-draft", "prio", "poll"}
INT_KEYS = {"ctx-size", "n-gpu-layers", "parallel", "sleep-idle-seconds", "top-k", "n-cpu-moe",
            "threads", "threads-batch", "batch-size", "ubatch-size", "yarn-orig-ctx",
            "dry-allowed-length", "cache-reuse", "mirostat", "fit-ctx", "fit-target",
            "main-gpu", "image-min-tokens", "image-max-tokens", "draft-max", "draft-min",
            "n-gpu-layers-draft", "poll"}
SIGNED_INT_KEYS = {"repeat-last-n", "dry-penalty-last-n", "reasoning-budget", "seed",
                   "cache-ram", "n-predict", "prio"}
FLOAT_KEYS = {"temp", "top-p", "min-p", "rope-scale", "repeat-penalty", "dry-multiplier", "dry-base",
              "xtc-probability", "xtc-threshold", "typical", "top-nsigma", "dynatemp-range",
              "dynatemp-exp", "mirostat-lr", "mirostat-ent", "yarn-ext-factor", "yarn-attn-factor",
              "yarn-beta-fast", "yarn-beta-slow", "rope-freq-base", "rope-freq-scale", "draft-p-min"}
SIGNED_FLOAT_KEYS = {"presence-penalty", "frequency-penalty"}
PATH_KEYS = {"mmproj": "mmproj", "lora": "lora", "lora-scaled": "lora", "model-draft": "mtp", "mtp": "mtp",
             "chat-template-file": "templates"}
CHAT_TEMPLATE_KWARGS_CHOICES = [
    '{"enable_thinking":false}',
    '{"enable_thinking":true}',
    '{"reasoning_effort":"minimal"}',
    '{"reasoning_effort":"low"}',
    '{"reasoning_effort":"medium"}',
    '{"reasoning_effort":"high"}',
    '{"reasoning_effort":"xhigh"}',
    '{"reasoning_effort":"max"}',
    '{"enable_thinking":true,"reasoning_effort":"minimal"}',
    '{"enable_thinking":true,"reasoning_effort":"low"}',
    '{"enable_thinking":true,"reasoning_effort":"medium"}',
    '{"enable_thinking":true,"reasoning_effort":"high"}',
    '{"enable_thinking":true,"reasoning_effort":"xhigh"}',
]
# Daemon/router-level flags that belong to the server command line, not per-model INI sections
ROUTER_ONLY_FLAGS = {
    "help", "version", "usage", "host", "port", "path", "api-prefix", "api-key", "api-key-file",
    "ssl-key-file", "ssl-cert-file", "timeout", "threads-http", "models-dir", "models-preset",
    "models-max", "models-autoload", "no-models-autoload", "model", "log-disable", "log-file",
    "log-colors", "log-timestamps", "log-prefix", "log-verbosity", "verbose", "verbosity",
    "webui", "no-webui", "webui-config", "webui-config-file", "webui-mcp-proxy", "no-webui-mcp-proxy",
    "metrics", "props", "slots", "no-slots", "slot-save-path", "media-path", "public",
    "list-devices", "show-system-info",
}
UNSET = "(unset - use default)"
CUSTOM = "custom..."
PASTE_PATH = "paste full path..."
BARE_FLAG = "(flag)"

SHARD_RE = re.compile(r"^(?P<base>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.I)


# -------------------------------------------------------------- helpers
JSON_MODE = False


def emit_json(obj) -> None:
    """Print UTF-8 JSON to stdout (safe for PowerShell ConvertFrom-Json)."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    print(json.dumps(obj, indent=2, ensure_ascii=False))


def die(msg, code=1):
    if JSON_MODE:
        emit_json({"ok": False, "error": str(msg)})
    else:
        print(msg, file=sys.stderr)
    sys.exit(code)


def fmt(value):
    """INI value for display: a bare key (flag without a value) is stored as None."""
    return "(flag)" if value is None else value


def supported(flags, key) -> bool:
    """Does this llama-server build have --KEY? Unknown build (flags is None) = assume yes."""
    return flags is None or f"--{key}" in flags


def require_questionary():
    try:
        import questionary
    except ImportError:
        die("The interactive menu needs the 'questionary' package:  pip install questionary")
    return questionary


def restart_hint():
    print("To apply, restart llama-server (the preset INI is read at startup):")
    if RESTART_CMD:
        print(f"  {RESTART_CMD}")
    else:
        print("  llm-add --server restart")
        if IS_WIN:
            print("  (or use the Stop Llama shortcut, then Start Llama again)")


# ------------------------------------------------------------ shared helpers
def _norm(p) -> str:
    return os.path.normpath(os.path.expanduser(str(p)))


def archive_stem(p: Path) -> str:
    n = p.name
    for ext in (".tar.gz", ".tgz", ".tar", ".zip", ".7z", ".rar"):
        if n.lower().endswith(ext):
            return n[: -len(ext)]
    return p.stem


def save_config(cfg: dict) -> None:
    tmp = CONFIG_PATH.with_name(CONFIG_PATH.name + ".tmp")
    try:
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, CONFIG_PATH)
    except OSError as e:
        tmp.unlink(missing_ok=True)
        die(f"Cannot write {CONFIG_PATH}: {e}")


def same_path(a, b) -> bool:
    return os.path.normcase(_norm(a)) == os.path.normcase(_norm(b))


class UI:
    """Every question goes through here, so a window-based version can replace the terminal one later
    without touching the commands. Today: terminal (questionary) plus a native file dialog."""

    @staticmethod
    def interactive() -> bool:
        return sys.stdin.isatty()

    @staticmethod
    def select(msg, choices, default=None):
        """One of `choices` (list of str), or None when cancelled."""
        if not UI.interactive():
            die(f"{msg}\nThis needs a terminal (or give the exact value on the command line).")
        extra = {"default": default} if default in choices else {}
        return require_questionary().select(msg, choices=list(choices), **extra).ask()

    @staticmethod
    def confirm(msg, default=False) -> bool:
        if not UI.interactive():
            die(f"{msg}\nThis needs a terminal.")
        return bool(require_questionary().confirm(msg, default=default).ask())

    @staticmethod
    def checkbox(msg, choices):
        """choices = [(label, value)] -> list of the chosen values (empty when cancelled)."""
        q = require_questionary()
        return q.checkbox(msg, choices=[q.Choice(lbl, value=val) for lbl, val in choices]).ask() or []

    @staticmethod
    def pick_files(title, start=None):
        """Native file dialog -> list of paths ([] = cancelled, None = no dialog available)."""
        try:
            import tkinter as tk
            from tkinter import filedialog
        except ImportError:
            return None
        try:
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            files = filedialog.askopenfilenames(
                title=title, initialdir=str(start) if start and Path(start).is_dir() else None, filetypes=[("Archives", "*.zip *.7z *.rar *.tar.gz *.tgz *.tar"), ("All files", "*.*")])
            root.destroy()
        except tk.TclError:  # no display
            return None
        return list(files)

    @staticmethod
    def ask_paths():
        """Fallback when there is no file dialog: paste paths one by one (quotes are removed)."""
        if not UI.interactive():
            return []
        q = require_questionary()
        out = []
        while True:
            p = q.text("Path of the archive (empty = done):").ask()
            if not p or not p.strip():
                return out
            out.append(p.strip().strip("\"'"))


def pick_one(found):
    if len(found) == 1:
        return found[0]
    sel = UI.select("Several llama-server files were found. Pick one:", [str(p) for p in found])
    return Path(sel) if sel else None


def find_servers(root: Path, max_depth=4):
    """llama-server executables under `root` (a few levels deep: archives are sometimes unpacked
    into an extra folder)."""
    found, base = [], len(Path(root).parts)
    for dirpath, dirnames, filenames in os.walk(root):
        if len(Path(dirpath).parts) - base >= max_depth:
            dirnames[:] = []
        found += [Path(dirpath) / f for f in filenames if f.lower() == SERVER_EXE_NAME.lower()]
    return sorted(found, key=lambda p: (len(p.parts), str(p)))


def probe_server(exe: Path):
    """Run `exe --version` from its own folder. Accepts any llama.cpp fork.
    -> (ok, label like 'b13004' or None, raw, problem)."""
    try:
        p = subprocess.run([str(exe), "--version"], capture_output=True, encoding="utf-8", errors="replace",
                           timeout=90, cwd=str(exe.parent))
    except subprocess.TimeoutExpired:
        return False, None, "", "it did not answer within 90 seconds"
    except OSError as e:
        return False, None, "", f"it cannot be started ({e})"
    out = ((p.stdout or "") + "\n" + (p.stderr or "")).strip()
    m = re.search(r"version:\s*(\S+)\s*\(([^)]*)\)", out, re.I)
    if p.returncode == 0:
        if m:
            num = m.group(1)
            label = f"b{num}" if num.isdigit() and int(num) > 0 else None
            return True, label, m.group(0).strip(), ""
        first = next((ln.strip() for ln in out.splitlines() if ln.strip()), "")
        if first:
            return True, None, first[:100], ""
        # Some forks exit 0 on --version with empty output: verify via --help
        try:
            hp = subprocess.run([str(exe), "--help"], capture_output=True, encoding="utf-8",
                                errors="replace", timeout=30, cwd=str(exe.parent))
            hout = (hp.stdout or "") + "\n" + (hp.stderr or "")
            if "--port" in hout or "--host" in hout:
                return True, None, f"custom ({exe.parent.name})", ""
        except Exception:  # noqa: BLE001
            pass
        return False, None, "", "it exited with code 0 but produced no version or help output"
    rc = p.returncode & 0xFFFFFFFF
    if rc == 0xC0000135:
        why = ("a required DLL is missing. CUDA builds come with a separate 'cudart' archive: select it "
               "together with the main archive (it must end up in the same folder), or install the "
               "Visual C++ Redistributable")
    elif rc == 0xC0000139:
        why = "a DLL does not match this build (wrong CUDA runtime version?)"
    else:
        tail = " | ".join(out.splitlines()[-3:]) if out else "no output"
        why = f"it exited with code {p.returncode} ({tail})"
    return False, None, "", why


def _server_state_path() -> Path:
    return CONFIG_PATH.with_name("server-state.json")


def _server_log_path() -> Path:
    return CONFIG_PATH.with_name("llama-server.log")


def _load_server_state():
    p = _server_state_path()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _save_server_state(state: dict) -> None:
    p = _server_state_path()
    tmp = p.with_name(p.name + ".tmp")
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, p)
    except OSError:
        tmp.unlink(missing_ok=True)


def _clear_server_state() -> None:
    try:
        _server_state_path().unlink(missing_ok=True)
    except OSError:
        pass


def _is_under_root(path_str: str) -> bool:
    if not path_str:
        return False
    try:
        root_real = os.path.normcase(os.path.realpath(str(ROOT)))
        target = os.path.normcase(os.path.realpath(path_str))
        return target == root_real or target.startswith(root_real + os.sep)
    except OSError:
        return False


def _win_list_llama_procs() -> list:
    """List running llama-server.exe processes on Windows -> [{'pid': int, 'exe': str, 'cmd': str}]."""
    ps_cmd = (
        "$p = Get-CimInstance Win32_Process -Filter \"Name='llama-server.exe'\" "
        "| Select-Object ProcessId,ExecutablePath,CommandLine; "
        "if ($p) { $p | ConvertTo-Json -Compress }"
    )
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd],
                           capture_output=True, encoding="utf-8", errors="replace", timeout=15)
        raw = (r.stdout or "").strip()
        if not raw:
            return []
        data = json.loads(raw)
        if isinstance(data, dict):
            data = [data]
        out = []
        for item in data:
            pid = item.get("ProcessId")
            if isinstance(pid, int):
                out.append({
                    "pid": pid,
                    "exe": item.get("ExecutablePath") or "",
                    "cmd": item.get("CommandLine") or "",
                })
        return out
    except Exception:  # noqa: BLE001
        return []


def _posix_proc_info(pid: int):
    """Return (alive, cmdline_str, exe_str) for a POSIX PID, filtering out zombies."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False, "", ""
    except PermissionError:
        pass
    stat_p = Path(f"/proc/{pid}/stat")
    if stat_p.exists():
        try:
            st = stat_p.read_text(encoding="utf-8", errors="replace")
            rp = st.rfind(")")
            if rp != -1 and st[rp + 2:rp + 3] == "Z":
                return False, "", ""
        except OSError:
            pass
    cmd, exe = "", ""
    cmd_p = Path(f"/proc/{pid}/cmdline")
    if cmd_p.exists():
        try:
            cmd = cmd_p.read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
        except OSError:
            pass
    exe_p = Path(f"/proc/{pid}/exe")
    if exe_p.exists():
        try:
            exe = os.path.realpath(str(exe_p))
        except OSError:
            pass
    if not cmd:
        try:
            r = subprocess.run(["ps", "-p", str(pid), "-o", "args="],
                               capture_output=True, encoding="utf-8", errors="replace", timeout=5)
            cmd = (r.stdout or "").strip()
        except Exception:  # noqa: BLE001
            pass
    return True, cmd, exe


def _posix_is_llama_argv(cmd: str, exe: str) -> bool:
    """True only if the process itself is llama-server (not a shell/script that merely mentions it)."""
    target = SERVER_EXE_NAME.lower()
    if exe and os.path.basename(exe).lower() == target:
        return True
    try:
        argv = shlex.split(cmd)
    except ValueError:
        argv = cmd.split()
    if not argv:
        return False
    base0 = os.path.basename(argv[0]).lower()
    if base0 == target:
        return True
    # Mock/wrapper scripts executed via an interpreter (e.g. `python3 /path/to/llama-server ...`)
    if base0.startswith("python") or base0 in ("env",):
        for tok in argv[1:3]:
            if tok.startswith("-"):
                continue
            if os.path.basename(tok).lower() == target:
                return True
            break
    return False


def _posix_list_our_procs() -> list:
    """Find llama-server processes belonging to THIS installation (under ROOT or using INI_PATH)."""
    root_real = os.path.realpath(str(ROOT))
    ini_real = os.path.realpath(str(INI_PATH))
    out = []
    try:
        r = subprocess.run(["ps", "-eo", "pid=,args="],
                           capture_output=True, encoding="utf-8", errors="replace", timeout=10)
        for line in (r.stdout or "").splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) < 2 or not parts[0].isdigit():
                continue
            pid = int(parts[0])
            if pid == os.getpid():
                continue
            cmd = parts[1]
            if SERVER_EXE_NAME.lower() not in cmd.lower():
                continue
            if not ((root_real in cmd) or (ini_real in cmd) or (str(ROOT) in cmd) or (str(INI_PATH) in cmd)):
                continue
            alive, _, exe = _posix_proc_info(pid)
            if alive and _posix_is_llama_argv(cmd, exe):
                out.append({"pid": pid, "exe": exe, "cmd": cmd})
    except Exception:  # noqa: BLE001
        pass
    return out


def find_running_servers() -> list:
    """Find running llama-server process(es) belonging to THIS installation only.
    Returns a list of dicts: [{'pid': int, 'exe': str, 'cmd': str, 'state': dict|None}]."""
    state = _load_server_state()
    state_pid = state.get("pid") if isinstance(state, dict) and isinstance(state.get("pid"), int) else None
    state_exe = state.get("exe", "") if isinstance(state, dict) else ""
    matches = []
    seen = set()

    if IS_WIN:
        procs = _win_list_llama_procs()
        ini_norm = os.path.normcase(os.path.realpath(str(INI_PATH)))
        ini_posix = os.path.normcase(Path(INI_PATH).as_posix())
        for p in procs:
            pid = p["pid"]
            exe_s, cmd_s = p["exe"], p["cmd"]
            cmd_norm = os.path.normcase(cmd_s)
            is_ours = (
                (state_pid is not None and pid == state_pid)
                or _is_under_root(exe_s)
                or (ini_norm and ini_norm in cmd_norm)
                or (ini_posix and ini_posix in cmd_norm)
            )
            if is_ours and pid not in seen:
                seen.add(pid)
                matches.append({**p, "state": state if pid == state_pid else None})
        # Fallback if PowerShell returned nothing but state file has a PID: verify via tasklist
        if not matches and state_pid is not None:
            try:
                out = subprocess.run(["tasklist", "/FI", f"PID eq {state_pid}", "/FO", "CSV", "/NH"],
                                     capture_output=True, encoding="utf-8", errors="replace", timeout=10).stdout
                if "llama-server.exe" in out.lower():
                    matches.append({"pid": state_pid, "exe": state_exe, "cmd": "", "state": state})
            except Exception:  # noqa: BLE001
                pass
    else:
        if state_pid is not None:
            alive, cmd, exe = _posix_proc_info(state_pid)
            if alive and (
                _posix_is_llama_argv(cmd, exe)
                or (state_exe and exe and same_path(exe, state_exe))
            ):
                seen.add(state_pid)
                matches.append({"pid": state_pid, "exe": exe or state_exe, "cmd": cmd, "state": state})
        for p in _posix_list_our_procs():
            if p["pid"] not in seen:
                seen.add(p["pid"])
                matches.append({**p, "state": state if p["pid"] == state_pid else None})

    if not matches and state is not None:
        _clear_server_state()  # stale PID file from a crashed/externally stopped server
    return matches


def server_http_ready(port=None, timeout=1.5) -> bool:
    """True if anything responds with HTTP on 127.0.0.1:PORT (404/503 still counts as listening)."""
    p = PORT if port is None else port
    url = f"http://127.0.0.1:{p}/"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        opener.open(url, timeout=timeout)
        return True
    except urllib.error.HTTPError:
        return True
    except Exception:  # noqa: BLE001
        return False


def _port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def server_running() -> bool:
    return bool(find_running_servers())


def _check_members(names, dest):
    """Refuse archives that would write outside `dest` (../ or absolute paths)."""
    root = os.path.realpath(dest)
    for n in names:
        target = os.path.realpath(os.path.join(root, n))
        if target != root and not target.startswith(root + os.sep):
            die(f"Unsafe path inside the archive, nothing was installed: {n}")


def _external_extract(arc: Path, dest: Path):
    seven = shutil.which("7z") or shutil.which("7za")
    if not seven and IS_WIN:
        for base in (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)")):
            if base and (Path(base) / "7-Zip" / "7z.exe").is_file():
                seven = str(Path(base) / "7-Zip" / "7z.exe")
                break
    if seven:
        cmd = [seven, "x", "-y", f"-o{dest}", str(arc)]
    elif shutil.which("tar"):
        cmd = ["tar", "-xf", str(arc), "-C", str(dest)]
    else:
        die(f"{arc.suffix} files need 7-Zip (https://www.7-zip.org) or a tar that can read them; neither was "
            "found. A .zip needs nothing extra.")
    r = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        tail = " | ".join(((r.stderr or "") + (r.stdout or "")).strip().splitlines()[-3:])
        die(f"Could not extract {arc.name} with {Path(cmd[0]).name}: {tail}\n"
            "If it is a .rar, installing 7-Zip usually fixes it.")


def extract_archive(arc: Path, dest: Path):
    name = arc.name.lower()
    try:
        if name.endswith(".zip"):
            with zipfile.ZipFile(arc) as z:
                _check_members([i.filename for i in z.infolist()], dest)
                z.extractall(dest)
        elif name.endswith((".tar.gz", ".tgz", ".tar")):
            with tarfile.open(arc) as t:
                members = t.getmembers()
                _check_members([m.name for m in members], dest)
                if hasattr(tarfile, "data_filter"):
                    t.extractall(dest, filter="data")
                else:
                    t.extractall(dest, members=[m for m in members if m.isreg() or m.isdir()])
        else:
            _external_extract(arc, dest)
    except (zipfile.BadZipFile, tarfile.TarError, OSError) as e:
        die(f"Could not extract {arc.name}: {e}")


def dir_size(p: Path) -> int:
    total = 0
    for dp, _, files in os.walk(p):
        for f in files:
            try:
                total += (Path(dp) / f).stat().st_size
            except OSError:
                pass
    return total


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


def move_with_retry(src: Path, dst: Path, tries=5):
    """Antivirus sometimes holds a freshly extracted folder for a moment on Windows."""
    for i in range(tries):
        try:
            os.replace(src, dst)
            return
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(1)


def cmd_wait_open(timeout=90) -> int:
    """Wait until the server answers, then open the web UI. 0 = opened, 2 = no answer in time.
    Any HTTP answer counts as up (a 404/503 still means the server is listening)."""
    url = f"http://127.0.0.1:{PORT}/"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never go through a system proxy
    deadline = time.time() + timeout
    while True:
        try:
            opener.open(url, timeout=2)
            break
        except urllib.error.HTTPError:
            break
        except Exception:  # noqa: BLE001  (connection refused while the server is still starting)
            if time.time() > deadline:
                return 2
            time.sleep(0.5)
    webbrowser.open(url)
    return 0


# ------------------------------------------------------------ config.json
# Layout: the "main folder" is simply the folder ABOVE the tool's own folder, whatever either is called
# and wherever it lives (C:, D:, a USB stick: nothing absolute is stored). For example:
#   gguf-models/models/ mmproj/ mtp/ lora/      <- one folder per kind of .gguf file
#   gguf-models/llama-models.ini                <- the presets
#   gguf-models/<any name>/llama-server.exe     <- every folder like this is a llama build
#   gguf-models/<tool folder>/llm-add.py        <- this tool
# (kind, folder, what the user sees)
KINDS = [("model", "models", "Model (language model)"),
         ("mmproj", "mmproj", "mmproj (vision / audio projector)"),
         ("mtp", "mtp", "MTP (multi-token prediction)"),
         ("lora", "lora", "LoRA adapter")]
TYPE_DIRS = {k: d for k, d, _ in KINDS}
SKIP_DIRS = set(TYPE_DIRS.values()) | {"diagnostics", "backups"}  # never searched for llama builds


def safe_name(s: str) -> str:
    return re.sub(r"[^\w.\-]+", "_", s).strip("._") or "llama"


def build_folder_name(label, stems) -> str:
    """Folder for a build we install: 'llama-b13004'. Nothing about CUDA or platform: that is
    whatever you downloaded, and the folder name is never used to decide anything."""
    return f"llama-{label}" if label else safe_name(stems[0] if stems else "llama-server")


def default_root() -> Path:
    return SCRIPT_DIR.parent


def default_models_dir(root: Path) -> Path:
    return root / TYPE_DIRS["model"]


def rel_to(root, exe):
    """exe relative to root with forward slashes, or None when it is not inside root."""
    try:
        return Path(os.path.realpath(exe)).relative_to(os.path.realpath(root)).as_posix()
    except ValueError:
        return None


def load_config() -> dict:
    """config.json holds only what cannot be derived: the selected llama build, host and port.
    Folders are never stored (they come from where the tool lives), so the whole tree can be moved."""
    if not CONFIG_PATH.exists():
        cfg = {"version": 3, "host": "0.0.0.0", "port": 9931}
        save_config(cfg)
        print(f"Created {CONFIG_PATH}", file=sys.stderr)
        return cfg
    try:
        cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))
        if not isinstance(cfg, dict):
            raise ValueError("the top level must be a JSON object")
    except (ValueError, OSError) as e:
        die(f"config.json is unreadable (fix it, or delete it to start from defaults):\n{CONFIG_PATH}\n{e}")
    old = [k for k in ("servers", "server_exe", "servers_dir", "root", "models_dir", "ini_path") if k in cfg]
    if old:  # written by an earlier version of this tool: drop everything that is stored but derivable
        if cfg.get("server_exe") and not cfg.get("server"):
            rel = rel_to(cfg.get("root") or default_root(), cfg["server_exe"])
            if rel:
                cfg["server"] = rel
        for k in old:
            cfg.pop(k, None)
        cfg["version"] = 3
        save_config(cfg)
    cfg.setdefault("host", "0.0.0.0")
    cfg.setdefault("port", 9931)
    try:
        cfg["port"] = int(cfg["port"])
        if not 0 < cfg["port"] < 65536:
            raise ValueError
    except (TypeError, ValueError):
        die(f"config.json: 'port' must be a number between 1 and 65535 ({CONFIG_PATH})")
    return cfg


def apply_settings(cfg: dict) -> None:
    """Every folder is derived from the main folder; environment variables override (for tests)."""
    global CFG, ROOT, MODELS_DIR, INI_PATH, LLAMA_SERVER, SERVER_NOTE, HOST, PORT
    CFG = cfg
    ROOT = Path(os.environ.get("LLM_ADD_ROOT") or default_root()).expanduser()
    MODELS_DIR = Path(os.environ.get("LLM_ADD_MODELS_DIR") or default_models_dir(ROOT)).expanduser()
    INI_PATH = Path(os.environ.get("LLM_ADD_INI") or ROOT / "llama-models.ini").expanduser()
    exe, SERVER_NOTE = resolve_server()
    LLAMA_SERVER = exe or NO_SERVER
    HOST, PORT = str(cfg["host"]), cfg["port"]


# ------------------------------------------------ finding llama builds
LLAMA_SUBDIR = "llama"  # optional dedicated subfolder for builds/forks: <root>/llama/<build>/


def discover_servers():
    """Every llama-server under the main folder and <main folder>/llama/.
    Folder names mean nothing; models/, mmproj/, mtp/, lora/, hidden folders and the tool's own folder are skipped."""
    found, tool, base = [], SCRIPT_DIR.resolve(), len(ROOT.parts)
    for dirpath, dirnames, filenames in os.walk(ROOT):
        rel_parts = Path(dirpath).parts[base:]
        depth = len(rel_parts)
        dirnames[:] = [d for d in dirnames
                       if not d.startswith(".") and not (depth == 0 and d.lower() in SKIP_DIRS)
                       and Path(dirpath, d).resolve() != tool]
        in_llama_container = bool(rel_parts) and rel_parts[0].lower() == LLAMA_SUBDIR
        max_depth = 5 if in_llama_container else 4
        if depth >= max_depth:
            dirnames[:] = []
        found += [Path(dirpath) / f for f in filenames if f.lower() == SERVER_EXE_NAME.lower()]
    return sorted(found, key=str)


def build_dir(exe):
    """The build folder that holds this exe (what 'remove' deletes), or None.
    Supports both <root>/llama/<build>/... and legacy <root>/<build>/... without ever deleting <root>/llama/."""
    try:
        parts = Path(exe).relative_to(ROOT).parts
    except ValueError:
        return None
    if len(parts) <= 1:
        return None
    if parts[0].lower() == LLAMA_SUBDIR:
        return (ROOT / parts[0] / parts[1]) if len(parts) >= 3 else None
    return ROOT / parts[0]


def _server_tags() -> dict:
    tags = CFG.get("server_tags")
    return tags if isinstance(tags, dict) else {}


def get_server_tag(exe: Path) -> str:
    rel = rel_to(ROOT, exe)
    if not rel:
        return ""
    tags = _server_tags()
    if rel in tags:
        return str(tags[rel])
    rel_low = rel.lower()
    for k, v in tags.items():
        if str(k).lower() == rel_low:
            return str(v)
    return ""


def set_server_tag(exe: Path, tag: str) -> None:
    rel = rel_to(ROOT, exe)
    if not rel:
        die(f"Cannot tag {exe}: it is outside the main folder {ROOT}")
    tags = dict(_server_tags())
    rel_low = rel.lower()
    for k in [k for k in tags if str(k).lower() == rel_low]:
        tags.pop(k, None)
    clean = (tag or "").strip()
    if clean:
        tags[rel] = clean
    if tags:
        CFG["server_tags"] = tags
    else:
        CFG.pop("server_tags", None)
    save_config(CFG)


def prune_tags_under(folder: Path) -> None:
    tags = _server_tags()
    if not tags:
        return
    folder_real = os.path.normcase(os.path.realpath(str(folder)))
    kept = {}
    changed = False
    for k, v in tags.items():
        target = os.path.normcase(os.path.realpath(str(ROOT / k)))
        if target == folder_real or target.startswith(folder_real + os.sep):
            changed = True
        else:
            kept[k] = v
    if changed:
        if kept:
            CFG["server_tags"] = kept
        else:
            CFG.pop("server_tags", None)
        save_config(CFG)


def build_display(exe: Path) -> str:
    """Human-friendly build identifier: '[tag] folder' or 'folder'."""
    try:
        folder = exe.relative_to(ROOT).parent.as_posix()
    except ValueError:
        folder = str(exe.parent)
    tag = get_server_tag(exe)
    return f"[{tag}] {folder}" if tag else folder


def _cache_key(exe: Path) -> str:
    return os.path.normcase(os.path.realpath(str(exe)))


def _server_cache_path() -> Path:
    return CONFIG_PATH.with_name("server-cache.json")


def _load_server_cache():
    """Load server-cache.json, normalize keys, and prune entries whose files no longer exist."""
    cache_path = _server_cache_path()
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {}, True
    except (OSError, ValueError):
        return {}, False
    cleaned, dirty = {}, False
    for k, v in raw.items():
        if not isinstance(v, dict) or not os.path.isfile(k):
            dirty = True
            continue
        nk = _cache_key(Path(k))
        if nk != k:
            dirty = True
        cleaned[nk] = v
    return cleaned, dirty


def _save_server_cache(cache: dict) -> None:
    cache_path = _server_cache_path()
    tmp = cache_path.with_name(cache_path.name + ".tmp")
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(cache, indent=1), encoding="utf-8")
        os.replace(tmp, cache_path)
    except OSError:
        tmp.unlink(missing_ok=True)


def probe_cached(exe: Path):
    """probe_server() with a cache keyed by normalized path + size + modification time (re-checked
    only when the file changes), pruning deleted builds automatically."""
    cache, dirty = _load_server_cache()
    st = exe.stat()
    sig = [st.st_size, st.st_mtime_ns]
    key = _cache_key(exe)
    hit = cache.get(key)
    if isinstance(hit, dict) and hit.get("sig") == sig and "raw" in hit:
        if dirty:
            _save_server_cache(cache)
        return True, hit.get("label"), hit.get("raw", ""), ""
    ok, label, raw, problem = probe_server(exe)
    if ok:
        entry = dict(hit) if isinstance(hit, dict) and hit.get("sig") == sig else {}
        entry.update({"sig": sig, "label": label, "raw": raw})
        cache[key] = entry
        _save_server_cache(cache)
    elif dirty:
        _save_server_cache(cache)
    return ok, label, raw, problem


def _pin_server_best_effort(exe: Path) -> None:
    """Auto-pin a single discovered build in config.json so adding a test build later never breaks startup."""
    rel = rel_to(ROOT, exe)
    if not rel or CFG.get("server") == rel:
        return
    CFG["server"] = rel
    try:
        tmp = CONFIG_PATH.with_name(CONFIG_PATH.name + ".tmp")
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(CFG, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, CONFIG_PATH)
    except OSError:
        pass


def resolve_server():
    """-> (exe or None, note). Order: LLM_ADD_SERVER, the build you selected, the only build there is
    (auto-pinned for safety), the build reporting the version you selected (its folder was renamed or moved)."""
    env = os.environ.get("LLM_ADD_SERVER")
    if env:
        return Path(env).expanduser(), "from the LLM_ADD_SERVER environment variable"
    sel = CFG.get("server")
    if sel and (ROOT / sel).is_file():
        return ROOT / sel, "your selection (llm-add --server use)"
    found = discover_servers()
    if len(found) == 1:
        _pin_server_best_effort(found[0])
        return found[0], "the only build found (pinned)"
    if not found:
        return None, f"No {SERVER_EXE_NAME} found under {ROOT}\nInstall one:  llm-add --server update"
    ver = CFG.get("server_version")
    if ver:
        same = [c for c in found if probe_cached(c)[2] == ver]
        if len(same) == 1:
            _pin_server_best_effort(same[0])
            return same[0], "found by the version you selected (its folder was renamed or moved)"
    return None, f"{len(found)} llama builds found under {ROOT}\nChoose one:  llm-add --server use"


def _rows():
    rows = []
    for c in discover_servers():
        ok, label, raw, problem = probe_cached(c)
        rows.append({
            "exe": c, "ok": ok, "label": label, "raw": raw, "problem": problem,
            "folder": c.relative_to(ROOT).parent.as_posix(),
            "tag": get_server_tag(c),
        })
    return rows


def _row_label(r, active) -> str:
    state = r["raw"] if r["ok"] else f"DOES NOT RUN: {r['problem']}"
    tag_prefix = f"[{r['tag']}]  " if r.get("tag") else ""
    return f"{'* ' if same_path(r['exe'], active) else '  '}{tag_prefix}{r['folder']}   -   {state}"


def _choose_build(name, msg):
    rows = _rows()
    if not rows:
        die(f"No llama builds found under {ROOT}\nInstall one:  llm-add --server update")
    key = (name or "").strip().lower()
    match = []
    if key:
        exact_tag = [r for r in rows if r["tag"] and r["tag"].lower() == key]
        match = exact_tag or [
            r for r in rows
            if key in r["tag"].lower() or key in r["folder"].lower() or key in r["raw"].lower()
        ]
    if key and not match:
        print(f"No build matches '{name}'.")
    pool = match or rows
    if len(pool) == 1:
        return pool[0]
    if not UI.interactive():
        server_list()
        die("Several builds match. Say which one:  llm-add --server use NAME")
    labels = {_row_label(r, LLAMA_SERVER): r for r in pool}
    sel = UI.select(msg, list(labels))
    if not sel:
        sys.exit(0)
    return labels[sel]


def _select_active_build(exe: Path, raw: str) -> None:
    """Persist new active build and remember the previous one for `--server back`."""
    new_rel = rel_to(ROOT, exe)
    prev_rel = CFG.get("server")
    if prev_rel and new_rel and os.path.normcase(prev_rel) != os.path.normcase(new_rel):
        CFG["prev_server"] = prev_rel
        if CFG.get("server_version"):
            CFG["prev_server_version"] = CFG["server_version"]
    CFG["server"] = new_rel
    CFG["server_version"] = raw
    save_config(CFG)


def server_note_running():
    if server_running():
        print("llama-server is running now: run  llm-add --server restart  to apply.")
    if os.environ.get("LLM_ADD_SERVER"):
        print("warning: the environment variable LLM_ADD_SERVER overrides this selection; remove it.")


def _delete_dirs(dirs):
    for d in dirs:
        try:
            shutil.rmtree(d)
        except OSError as e:
            die(f"Could not delete {d}: {e}\nIf llama-server is running, run:  llm-add --server stop")
        prune_tags_under(d)
        print(f"Deleted: {d}")


def server_update(paths):
    if not paths:
        paths = UI.pick_files("Choose the llama.cpp archive(s) (.zip / .7z / .rar). "
                              "CUDA builds: select the cudart archive too", ROOT)
        if paths is None:
            paths = UI.ask_paths()
        if not paths:
            print("Cancelled.")
            return
    archives = []
    for a in paths:
        p = Path(str(a).strip().strip("\"'")).expanduser()
        if not p.is_file():
            die(f"Not a file: {p}")
        archives.append(p)

    builds_base = (ROOT / LLAMA_SUBDIR) if (ROOT / LLAMA_SUBDIR).is_dir() else ROOT
    builds_base.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".incoming-", dir=builds_base))
    switched = True
    try:
        for a in archives:  # every archive goes into the same folder: DLL archives must sit next to the exe
            print(f"Extracting {a.name} ...")
            extract_archive(a, tmp)
        found = find_servers(tmp)
        if not found:
            die(f"No {SERVER_EXE_NAME} was found inside the archive(s). Nothing was changed.")
        exe = pick_one(found)
        if exe is None:
            print("Cancelled.")
            return
        if not IS_WIN:  # zip extraction drops the executable bit
            os.chmod(exe, os.stat(exe).st_mode | 0o111)
        # Companion files (e.g. cudart DLLs from a second archive, whether loose or nested in a subfolder)
        exe_dir_real = os.path.realpath(exe.parent)
        tmp_real = os.path.realpath(tmp)
        for dirpath, _, filenames in os.walk(tmp):
            dp_real = os.path.realpath(dirpath)
            if dp_real == exe_dir_real:
                continue
            is_top_loose = (dp_real == tmp_real and exe_dir_real != tmp_real)
            for fname in filenames:
                low = fname.lower()
                is_shared_lib = low.endswith((".dll", ".so", ".dylib")) or ".so." in low
                if is_top_loose or is_shared_lib:
                    dst_file = exe.parent / fname
                    if not dst_file.exists():
                        shutil.copy2(Path(dirpath) / fname, dst_file)

        print("Checking that it runs ...")
        ok, label, raw, problem = probe_server(exe)
        if not ok:
            die(f"This llama-server does not run: {problem}\nNothing was changed.")

        folder = build_folder_name(label, [archive_stem(a) for a in archives])
        dest = builds_base / folder
        if dest.exists():
            choice = UI.select(f"{folder} already exists ({human(dir_size(dest))}):",
                               ["replace it", "keep both (install under a new name)", "cancel"])
            if choice is None or choice == "cancel":
                print("Cancelled. Nothing was changed.")
                return
            if choice.startswith("keep"):
                i = 2
                while (builds_base / f"{folder}-{i}").exists():
                    i += 1
                folder = f"{folder}-{i}"
                dest = builds_base / folder

        backup = None
        if dest.exists():
            backup = dest.with_name("." + dest.name + ".old")
            shutil.rmtree(backup, ignore_errors=True)
            try:
                move_with_retry(dest, backup)
            except OSError as e:
                die(f"Cannot replace {dest}: {e}\nIf llama-server is running, run:  llm-add --server stop\n"
                    "Nothing was changed.")
        try:
            move_with_retry(exe.parent, dest)  # the folder with the exe in it: DLLs come along, wrappers do not
        except OSError as e:
            if backup:
                try:
                    move_with_retry(backup, dest)
                except OSError as re_err:
                    die(f"Cannot move the new build into {dest}: {e}\n"
                        f"AND failed to restore backup from {backup}: {re_err}")
            die(f"Cannot move the new build into {dest}: {e}\nNothing was changed.")

        installed_exe = dest / exe.name
        has_other_active = LLAMA_SERVER.is_file() and not same_path(LLAMA_SERVER, installed_exe)
        if has_other_active and UI.interactive():
            switched = UI.confirm(
                f"Switch active build to {build_display(installed_exe)} now? "
                f"(No = keep {build_display(LLAMA_SERVER)} active)",
                default=True,
            )
        if switched or not has_other_active:
            _select_active_build(installed_exe, raw)
            switched = True
        if backup:
            shutil.rmtree(backup, ignore_errors=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    rel_folder = dest.relative_to(ROOT).as_posix()
    if switched:
        print(f"\nInstalled and selected: {rel_folder}\n  {raw}")
        if CFG.get("prev_server"):
            print("  (previous build remembered -> rollback anytime with:  llm-add --server back)")
        server_note_running()
        offer_cleanup(dest / exe.name)
    else:
        print(f"\nInstalled side-by-side: {rel_folder}\n  {raw}")
        print(f"Active build unchanged: {build_display(LLAMA_SERVER)}")
        print(f"Switch to it anytime with:  llm-add --server use {folder}")


def offer_cleanup(active):
    """After an update: offer to delete the other build folders (nothing is deleted without a yes)."""
    others = [r for r in _rows() if not same_path(r["exe"], active) and build_dir(r["exe"])]
    if not others or not UI.interactive():
        return
    picks = UI.checkbox("Delete older builds to free disk space? (space = select, enter = continue)",
                        [(f"{('[' + r['tag'] + '] ' if r['tag'] else '')}{r['folder']}   {r['raw']}   "
                          f"({human(dir_size(build_dir(r['exe'])))})", r["folder"])
                         for r in others])
    dirs = [build_dir(r["exe"]) for r in others if r["folder"] in picks]
    if dirs and UI.confirm(f"Delete {len(dirs)} folder(s) with everything in them? This cannot be undone."):
        _delete_dirs(dirs)


def server_use(name):
    r = _choose_build(name, "Which build should llama-server run?")
    if not r["ok"]:
        die(f"That build does not run: {r['problem']}\nThe selection was not changed.")
    _select_active_build(r["exe"], r["raw"])
    print(f"Selected: {build_display(r['exe'])}\n  {r['raw']}")
    server_note_running()


def server_back():
    prev = CFG.get("prev_server")
    if not prev:
        die("No previous build is recorded yet. Use  llm-add --server use  to pick a build.")
    target = ROOT / prev
    if not target.is_file():
        die(f"The previous build no longer exists: {target}\nUse  llm-add --server use  to pick a build.")
    ok, _, raw, problem = probe_cached(target)
    if not ok:
        die(f"The previous build does not run: {problem}\nThe selection was not changed.")
    _select_active_build(target, raw)
    print(f"Switched back to: {build_display(target)}\n  {raw}")
    server_note_running()


def server_tag(args, clear=False):
    """Label a build: `llm-add --server tag [BUILD] [TAG]` (or `untag [BUILD]` / `--clear`)."""
    if not args:
        r = _choose_build("", "Which build do you want to tag?")
        if clear:
            set_server_tag(r["exe"], "")
        else:
            q = require_questionary()
            val = q.text(f"Tag for {r['folder']} (empty = clear):", default=r["tag"]).ask()
            if val is None:
                print("Cancelled.")
                return
            set_server_tag(r["exe"], val)
    else:
        build_key = args[0]
        r = _choose_build(build_key, "Which build do you want to tag?")
        if clear:
            set_server_tag(r["exe"], "")
        elif len(args) == 1:
            if not UI.interactive():
                die("Give a tag or use untag:  llm-add --server tag NAME TAG  |  llm-add --server untag NAME")
            q = require_questionary()
            val = q.text(f"Tag for {r['folder']} (empty = clear):", default=r["tag"]).ask()
            if val is None:
                print("Cancelled.")
                return
            set_server_tag(r["exe"], val)
        else:
            tag = " ".join(args[1:]).strip()
            set_server_tag(r["exe"], tag)
    new_tag = get_server_tag(r["exe"])
    if new_tag:
        print(f"Tagged {r['folder']} as [{new_tag}]")
    else:
        print(f"Cleared tag on {r['folder']}")


def _terminate_pid(pid: int, grace: float = 5.0) -> bool:
    """Stop one process (and its child tree) gracefully first, then forcefully."""
    if IS_WIN:
        soft_ok = False
        try:
            r_soft = subprocess.run(["taskkill", "/T", "/PID", str(pid)],
                                    capture_output=True, encoding="utf-8", errors="replace", timeout=10)
            soft_ok = (r_soft.returncode == 0)
        except Exception:  # noqa: BLE001
            pass
        if soft_ok:
            deadline = time.time() + grace
            while time.time() < deadline:
                out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                                     capture_output=True, encoding="utf-8", errors="replace", timeout=10).stdout
                if f'"{pid}"' not in out:
                    return True
                time.sleep(0.25)
        try:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                           capture_output=True, encoding="utf-8", errors="replace", timeout=10)
        except Exception:  # noqa: BLE001
            pass
        deadline = time.time() + 3.0
        while time.time() < deadline:
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                                 capture_output=True, encoding="utf-8", errors="replace", timeout=10).stdout
            if f'"{pid}"' not in out:
                return True
            time.sleep(0.2)
        return False

    # POSIX: try process group first (detached sessions), fall back to single PID
    def _send(sig):
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            return
        except PermissionError:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                return
        except OSError:
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                return

    _send(signal.SIGTERM)
    deadline = time.time() + grace
    while time.time() < deadline:
        alive, _, _ = _posix_proc_info(pid)
        if not alive:
            return True
        time.sleep(0.2)
    _send(signal.SIGKILL)
    deadline = time.time() + 3.0
    while time.time() < deadline:
        alive, _, _ = _posix_proc_info(pid)
        if not alive:
            return True
        time.sleep(0.1)
    return not _posix_proc_info(pid)[0]


def _api_key_file_path() -> Path:
    return CONFIG_PATH.with_name(".api-key")


def _write_api_key_file(key: str) -> Path:
    p = _api_key_file_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(key + "\n", encoding="utf-8")
    if not IS_WIN:
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
    os.replace(tmp, p)
    return p


def _listen_display() -> str:
    return f"http://{HOST}:{PORT}"


def _log_start_error(msg: str) -> None:
    """Record pre-launch failure in llama-server.log so silent/shortcut launchers always have a reason."""
    log_path = _server_log_path()
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(log_path, "ab") as fh:
            fh.write(f"=== llama-server start FAILED ({stamp}) ===\n{msg}\n".encode("utf-8"))
    except OSError:
        pass


def server_start(wait_timeout: float = 30.0) -> int:
    """Sync models and start the active llama-server in the background (SSH-friendly)."""
    running = find_running_servers()
    if running:
        pids = ", ".join(str(p["pid"]) for p in running)
        print(f"llama-server is already running (PID {pids}) on {_listen_display()}")
        return 0
    if LLAMA_SERVER == NO_SERVER or not LLAMA_SERVER.is_file():
        msg = SERVER_NOTE if LLAMA_SERVER == NO_SERVER else f"llama-server was not found: {LLAMA_SERVER}\n{SERVER_NOTE}"
        _log_start_error(msg)
        die(msg)
    flags = server_flags()
    if flags is not None and "--models-preset" not in flags:
        msg = (f"The selected build ({build_display(LLAMA_SERVER)}) does not support router mode "
               f"(--models-preset). Select a newer build/fork with:  llm-add --server use")
        _log_start_error(msg)
        die(msg)
    if _port_in_use(PORT):
        msg = f"Port {PORT} is already in use by another process. Stop it or change 'port' in {CONFIG_PATH}."
        _log_start_error(msg)
        die(msg)

    cmd_sync(quiet=True)

    log_path = _server_log_path()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(LLAMA_SERVER),
        "--models-preset", str(INI_PATH),
        "--models-max", "1",
        "--host", str(HOST),
        "--port", str(PORT),
    ]
    api_key = str(CFG.get("api_key") or "").strip()
    if api_key:
        if supported(flags, "api-key-file"):
            kf = _write_api_key_file(api_key)
            cmd += ["--api-key-file", str(kf)]
        elif supported(flags, "api-key"):
            cmd += ["--api-key", api_key]
    label = build_display(LLAMA_SERVER)
    popen_kw = {
        "cwd": str(LLAMA_SERVER.parent),
        "stdin": subprocess.DEVNULL,
        "close_fds": True,
    }
    if IS_WIN:
        flags = (
            getattr(subprocess, "DETACHED_PROCESS", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        )
        popen_kw["creationflags"] = flags
    else:
        popen_kw["start_new_session"] = True

    with open(log_path, "wb") as log_fh:
        header = f"=== llama-server start ({time.strftime('%Y-%m-%d %H:%M:%S')}) | {label} | {HOST}:{PORT} ===\n"
        log_fh.write(header.encode("utf-8"))
        log_fh.flush()
        try:
            proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, **popen_kw)
        except OSError as e:
            die(f"Could not start {LLAMA_SERVER}: {e}")

    _save_server_state({
        "pid": proc.pid,
        "exe": str(LLAMA_SERVER),
        "build": label,
        "host": HOST,
        "port": PORT,
        "log": str(log_path),
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })

    deadline = time.time() + wait_timeout
    ready = False
    while time.time() < deadline:
        rc = proc.poll()
        if rc is not None:
            _clear_server_state()
            tail = ""
            try:
                lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                tail = "\n".join(lines[-15:])
            except OSError:
                pass
            die(f"llama-server exited immediately with code {rc}.\nLog ({log_path}):\n{tail}")
        if server_http_ready(PORT, timeout=1.0):
            ready = True
            break
        time.sleep(0.25)

    print(f"Started llama-server (PID {proc.pid})" + ("" if ready else " [still starting]"))
    print(f"  build : {label}")
    print(f"  listen: {_listen_display()}")
    print(f"  log   : {log_path}")
    return 0


def server_stop(quiet_if_stopped: bool = False, strict: bool = False) -> int:
    """Stop this installation's llama-server process(es) and clear PID state.
    With strict=True, returns 3 when no server was running (used by stop-llama.vbs)."""
    running = find_running_servers()
    if not running:
        _clear_server_state()
        if not quiet_if_stopped:
            print("llama-server is not running.")
        return 3 if strict else 0
    failed = []
    stopped_pids = []
    for p in running:
        pid = p["pid"]
        if _terminate_pid(pid):
            stopped_pids.append(str(pid))
        else:
            failed.append(str(pid))
    if failed:
        die(f"Could not stop llama-server PID(s): {', '.join(failed)}")
    _clear_server_state()
    print(f"Stopped llama-server (PID {', '.join(stopped_pids)}).")
    return 0


def server_restart() -> int:
    if find_running_servers():
        server_stop(quiet_if_stopped=True)
        # Brief wait for OS socket cleanup before re-binding
        deadline = time.time() + 5.0
        while _port_in_use(PORT) and time.time() < deadline:
            time.sleep(0.2)
    return server_start()


def _server_status_data() -> dict:
    running = find_running_servers()
    has_exe = LLAMA_SERVER != NO_SERVER and LLAMA_SERVER.is_file()
    ver_ok, ver_label, ver_raw, ver_problem = probe_cached(LLAMA_SERVER) if has_exe else (False, None, "", "")
    http_ready = server_http_ready(PORT, timeout=1.0) if running else False
    st = running[0].get("state") if running else None
    running_exe = (st.get("exe") if st else running[0].get("exe")) if running else None
    needs_restart = bool(running and running_exe and has_exe and not same_path(running_exe, LLAMA_SERVER))
    return {
        "ok": True,
        "running": bool(running),
        "pids": [p["pid"] for p in running],
        "http_ready": http_ready,
        "host": HOST,
        "port": PORT,
        "url": f"http://{HOST}:{PORT}",
        "active_build": build_display(LLAMA_SERVER) if has_exe else None,
        "active_exe": str(LLAMA_SERVER) if has_exe else None,
        "active_tag": get_server_tag(LLAMA_SERVER) if has_exe else "",
        "active_note": SERVER_NOTE,
        "version_ok": ver_ok,
        "version_label": ver_label,
        "version": ver_raw,
        "version_problem": ver_problem,
        "started_at": st.get("started_at") if st else None,
        "running_exe": running_exe,
        "needs_restart": needs_restart,
        "log": str(_server_log_path()),
    }


def server_status(as_json: bool = False) -> int:
    data = _server_status_data()
    if as_json:
        emit_json(data)
        return 0
    active_str = data["active_build"] or f"NONE ({SERVER_NOTE.splitlines()[0]})"
    print(f"active build: {active_str}")
    if data["active_exe"]:
        print(f"version     : {data['version'] if data['version_ok'] else 'DOES NOT RUN: ' + data['version_problem']}")
    print(f"listen      : {_listen_display()}")
    if data["running"]:
        pids = ", ".join(str(pid) for pid in data["pids"])
        http_state = "listening" if data["http_ready"] else "starting / not responding"
        print(f"status      : RUNNING (PID {pids}, HTTP {http_state})")
        if data["started_at"]:
            print(f"started at  : {data['started_at']}")
        if data["needs_restart"]:
            print("note        : running binary differs from selected build -> run:  llm-add --server restart")
    else:
        print("status      : STOPPED")
    print(f"log         : {data['log']}")
    return 0


def server_remove(name):
    r = _choose_build(name, "Which build folder do you want to delete?")
    if same_path(r["exe"], LLAMA_SERVER):
        die("That is the active build. Select another first:  llm-add --server use")
    bd = build_dir(r["exe"])
    if bd is None:
        die("That llama-server has no dedicated build folder to delete.")
    if not UI.confirm(f"Delete the folder {bd}  ({human(dir_size(bd))}) and everything in it?"):
        print("Nothing was changed.")
        return
    _delete_dirs([bd])


def _server_list_data() -> dict:
    rows = _rows()
    builds = []
    for r in rows:
        bd = build_dir(r["exe"])
        builds.append({
            "exe": str(r["exe"]),
            "rel": rel_to(ROOT, r["exe"]),
            "folder": r["folder"],
            "tag": r["tag"],
            "display": build_display(r["exe"]),
            "ok": r["ok"],
            "label": r["label"],
            "version": r["raw"],
            "problem": r["problem"],
            "active": same_path(r["exe"], LLAMA_SERVER),
            "build_dir": str(bd) if bd else None,
            "size_bytes": dir_size(bd) if bd else None,
        })
    prev = CFG.get("prev_server")
    prev_exe = (ROOT / prev) if prev and (ROOT / prev).is_file() else None
    has_active = LLAMA_SERVER != NO_SERVER and LLAMA_SERVER.is_file()
    return {
        "ok": True,
        "root": str(ROOT),
        "builds": builds,
        "active": {
            "exe": str(LLAMA_SERVER) if has_active else None,
            "display": build_display(LLAMA_SERVER) if has_active else None,
            "tag": get_server_tag(LLAMA_SERVER) if has_active else "",
            "note": SERVER_NOTE,
        },
        "prev": {
            "exe": str(prev_exe) if prev_exe else None,
            "display": build_display(prev_exe) if prev_exe else None,
        } if prev_exe else None,
    }


def server_list(as_json: bool = False):
    if as_json:
        emit_json(_server_list_data())
        return
    print(f"main folder: {ROOT}\n")
    rows = _rows()
    if not rows:
        print("(no llama builds found)  ->  llm-add --server update")
        return
    for r in rows:
        print(_row_label(r, LLAMA_SERVER))
    active_info = (f"{build_display(LLAMA_SERVER)}  ({SERVER_NOTE})"
                   if LLAMA_SERVER.is_file() else f"none ({SERVER_NOTE.splitlines()[0]})")
    print(f"\nactive: {active_info}")
    prev = CFG.get("prev_server")
    if prev and (ROOT / prev).is_file():
        print(f"prev  : {build_display(ROOT / prev)}  (rollback: llm-add --server back)")


def cmd_server(args, clear=False, strict=False, as_json=False):
    action, rest = (args[0].lower(), args[1:]) if args else ("", [])
    if action == "start":
        sys.exit(server_start())
    elif action == "stop":
        sys.exit(server_stop(strict=strict))
    elif action == "restart":
        sys.exit(server_restart())
    elif action == "status":
        sys.exit(server_status(as_json=as_json))
    elif action == "is-running":
        sys.exit(0 if server_running() else 1)
    elif action == "update":
        server_update(rest)
    elif action == "use":
        server_use(" ".join(rest))
    elif action == "back":
        server_back()
    elif action == "tag":
        server_tag(rest, clear=clear)
    elif action == "untag":
        server_tag(rest, clear=True)
    elif action == "list":
        server_list(as_json=as_json)
    elif action == "remove":
        server_remove(" ".join(rest))
    elif action == "set":
        print(f"'--server set' is gone: put the llama folder inside\n  {ROOT / LLAMA_SUBDIR}\nor directly under\n  {ROOT}\nand it is found automatically.")
    else:
        print("Usage: llm-add --server start | stop | restart | status | update [ARCHIVE...] | "
              "use [NAME] | back | tag [NAME] [TAG] | untag [NAME] | list | remove [NAME]")
        sys.exit(2 if args else 0)


# --------------------------------------------------- settings / launcher support
def _show_config_data() -> dict:
    typed = {}
    for kind, d, _ in KINDS:
        p = type_dir(kind)
        exists = p.is_dir()
        count = len(list(p.glob("*.gguf"))) if exists else 0
        typed[kind] = {"dir": str(p), "exists": exists, "gguf_count": count}
    running = find_running_servers()
    has_exe = LLAMA_SERVER != NO_SERVER and LLAMA_SERVER.is_file()
    return {
        "ok": True,
        "config_file": str(CONFIG_PATH),
        "root": str(ROOT),
        "models_dir": str(MODELS_DIR),
        "ini_path": str(INI_PATH),
        "ini_exists": INI_PATH.is_file(),
        "dirs": typed,
        "loose_ggufs": [str(p) for p in loose_ggufs()],
        "llama_server": {
            "exe": None if LLAMA_SERVER == NO_SERVER else str(LLAMA_SERVER),
            "exists": has_exe,
            "tag": get_server_tag(LLAMA_SERVER) if has_exe else "",
            "display": build_display(LLAMA_SERVER) if has_exe else None,
            "note": SERVER_NOTE,
        },
        "host": HOST,
        "port": PORT,
        "api_key_set": bool(str(CFG.get("api_key") or "").strip()),
        "running": bool(running),
        "pids": [p["pid"] for p in running],
        "log": str(_server_log_path()),
    }


def cmd_show_config(as_json: bool = False):
    if as_json:
        emit_json(_show_config_data())
        return
    def src(env):
        return f"(from {env})" if os.environ.get(env) else "(derived)"
    if (SCRIPT_DIR / "install.ps1").is_file() and not MODELS_DIR.is_dir() and not INI_PATH.is_file():
        print("NOTE        : You appear to be running llm-add directly from the extracted installer folder.")
        print("              Run install.bat (or install.ps1) first to create your main folder layout.")
    print(f"config file : {CONFIG_PATH}")
    print(f"main folder : {ROOT}  {src('LLM_ADD_ROOT')}")
    print(f"models dir  : {MODELS_DIR}  {src('LLM_ADD_MODELS_DIR')}")
    print(f"INI         : {INI_PATH}  {src('LLM_ADD_INI')}")
    for kind, d, _ in KINDS[1:]:
        p = ROOT / d
        n = len(list(p.glob("*.gguf"))) if p.is_dir() else None
        print(f"{d + ' dir':<12}: {p}  " + ("(not created yet)" if n is None else f"({n} file(s))"))
    loose = loose_ggufs()
    if loose:
        print(f"NOTE        : {len(loose)} .gguf file(s) lie loose in the main folder -> run: llm-add --organize")
    if LLAMA_SERVER == NO_SERVER:
        print(f"llama-server: NONE  <-- {SERVER_NOTE.splitlines()[0]}")
    else:
        tag = get_server_tag(LLAMA_SERVER)
        tag_str = f"  [{tag}]" if tag else ""
        print(f"llama-server: {LLAMA_SERVER}{tag_str}  ({SERVER_NOTE})" + ("" if LLAMA_SERVER.is_file() else "   <-- NOT FOUND"))
    print(f"listen      : {_listen_display()}")
    if str(CFG.get("api_key") or "").strip():
        print("api key     : configured (set in config.json)")
    running = find_running_servers()
    if running:
        print(f"status      : RUNNING (PID {', '.join(str(p['pid']) for p in running)})")
    else:
        print("status      : STOPPED")


BATCH_UNSAFE_CHARS = '"\r\n%^&|<>!'


def cmd_print_env():
    """For the .bat files: `for /f` runs each printed line, so every value is validated."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # the .bat files switch the console to UTF-8 (chcp 65001)
    if LLAMA_SERVER == NO_SERVER:
        die(SERVER_NOTE)
    if not LLAMA_SERVER.is_file():
        die(f"llama-server was not found: {LLAMA_SERVER}\n{SERVER_NOTE}")
    flags = server_flags()
    if flags is not None and "--models-preset" not in flags:
        die(f"The selected build ({build_display(LLAMA_SERVER)}) does not support router mode "
            f"(--models-preset). Select a newer build/fork with:  llm-add --server use")
    if not re.fullmatch(r"[A-Za-z0-9._:\[\]-]+", str(HOST)):
        die(f"LLAMA_HOST contains invalid characters: {HOST!r}")
    build_lbl = build_display(LLAMA_SERVER)
    safe_build = "".join(c for c in build_lbl if c not in BATCH_UNSAFE_CHARS)
    env_pairs = [
        ("LLAMA_EXE", LLAMA_SERVER),
        ("LLAMA_INI", INI_PATH),
        ("LLAMA_HOST", HOST),
        ("LLAMA_PORT", PORT),
        ("LLAMA_BUILD", safe_build),
    ]
    api_key = str(CFG.get("api_key") or "").strip()
    if api_key and supported(flags, "api-key-file"):
        env_pairs.append(("LLAMA_API_KEY_FILE", _write_api_key_file(api_key)))
    for k, v in env_pairs:
        v = str(v)
        if any(c in v for c in BATCH_UNSAFE_CHARS):
            die(f"{k} contains a character that cannot be safely used in a .bat file: {v!r}")
        print(f'set "{k}={v}"')


# ------------------------------------------------------------------ INI
class Ini(configparser.ConfigParser):
    fresh_global = False  # True when [*] did not exist and was created in memory by load_ini()


def load_ini() -> Ini:
    # strict=False: duplicate sections/keys in a hand-edited file don't crash (last wins)
    # allow_no_value=True: a bare key (a flag with no value) is accepted
    cp = Ini(interpolation=None, delimiters=("=",), strict=False, allow_no_value=True)
    cp.optionxform = str  # keep keys as written
    if INI_PATH.exists():
        try:
            # strip leading/trailing spaces on every line, so indented keys and
            # indented [section] headers are understood too
            text = "\n".join(line.strip() for line in INI_PATH.read_text(encoding="utf-8-sig").splitlines())
            cp.read_string(text)
        except (configparser.Error, UnicodeDecodeError, OSError) as e:
            die(f"The INI file is corrupt or unreadable:\n{INI_PATH}\n{e}")
    if "*" not in cp:
        flags = server_flags()
        cp["*"] = {k: v for k, v in GLOBAL_DEFAULTS.items() if supported(flags, k)}
        if gpu_info()[0] >= 2 and supported(flags, "tensor-split"):
            cp["*"]["tensor-split"] = GLOBAL_SPLIT_2GPU
        cp.fresh_global = True
    return cp


def _rotate_ini_backups(target: Path, keep: int = 5) -> None:
    """Keep latest .bak next to INI plus up to `keep` timestamped backups under app/backups/."""
    try:
        shutil.copy2(target, target.with_name(target.name + ".bak"))
    except OSError:
        pass
    bdir = CONFIG_PATH.parent / "backups"
    try:
        bdir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        bfile = bdir / f"{target.name}.{stamp}.bak"
        i = 2
        while bfile.exists():
            bfile = bdir / f"{target.name}.{stamp}-{i}.bak"
            i += 1
        shutil.copy2(target, bfile)
        existing = sorted(bdir.glob(f"{target.name}.*.bak"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in existing[keep:]:
            old.unlink(missing_ok=True)
    except OSError:
        pass


def save_ini(cp: configparser.ConfigParser) -> None:
    """Back up the old file (rolling 5 backups + .bak), then replace it atomically."""
    buf = io.StringIO()
    buf.write("; generated by llm-add (hand edits are fine; comments are not preserved on rewrite)\n")
    cp.write(buf)
    target = INI_PATH.resolve()  # follow a symlinked INI instead of replacing the link
    tmp = target.with_name(target.name + ".tmp")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            _rotate_ini_backups(target, keep=5)
        tmp.write_text(buf.getvalue(), encoding="utf-8")
        if target.exists():
            shutil.copymode(target, tmp)
        os.replace(tmp, target)
    except OSError as e:
        tmp.unlink(missing_ok=True)
        die(f"Cannot write {target}: {e}")


def model_sections(cp):
    return [s for s in cp.sections() if s != "*"]


def model_path(cp, name):
    """Path from the section's 'model' key, or None (e.g. a section that uses hf-repo instead)."""
    m = cp[name].get("model")
    return Path(m).expanduser() if m else None


def same_file(a, b) -> bool:
    """Same file even when written differently (~, symlinked models dir, relative parts, Windows case)."""
    return (os.path.normcase(os.path.realpath(os.path.expanduser(str(a))))
            == os.path.normcase(os.path.realpath(os.path.expanduser(str(b)))))


def section_for(cp, path: Path):
    for s in model_sections(cp):
        m = cp[s].get("model")
        if m and same_file(m, path):
            return s
    return None


# Keys in llama-models.ini that reference local GGUF files -> search order of typed folders
INI_PATH_KEYS = {
    "model": ("model",),
    "mmproj": ("mmproj", "model"),
    "lora": ("lora", "model"),
    "lora-scaled": ("lora", "model"),
    "model-draft": ("mtp", "model"),
    "mtp": ("mtp", "model"),
}
_SCALE_SUFFIX_RE = re.compile(r"^(.*)(:-?(?:\d+(?:\.\d+)?|\.\d+))$")


def _path_basename(raw_path: str) -> str:
    """Extract filename across both Windows and POSIX separators (even when rebasing cross-OS)."""
    cleaned = (raw_path or "").strip().strip("\"'")
    if not cleaned:
        return ""
    parts = [p for p in re.split(r"[\\/]", cleaned) if p]
    return parts[-1] if parts else ""


def _find_rebased_file(raw_path: str, kinds: tuple):
    """If `raw_path` does not exist on disk, look for the same filename under current typed folders."""
    s = (raw_path or "").strip()
    if not s or re.match(r"^\w+://", s):
        return None
    if Path(s).expanduser().is_file():
        return None
    fname = _path_basename(s)
    if not fname or fname in (".", ".."):
        return None
    fname_low = fname.lower()
    seen_dirs = set()
    for kind in kinds:
        d = type_dir(kind)
        if not d.is_dir():
            continue
        d_key = os.path.normcase(os.path.realpath(str(d)))
        if d_key in seen_dirs:
            continue
        seen_dirs.add(d_key)
        # Direct hit inside the typed directory (case-insensitive fallback for cross-OS portability)
        direct = d / fname
        if direct.is_file():
            return direct
        direct_ci = [p for p in d.iterdir() if p.is_file() and p.name.lower() == fname_low]
        if len(direct_ci) == 1:
            return direct_ci[0]
        # One-level subfolder unique match (e.g. models/qwen/Qwen4.gguf)
        sub_hits = []
        for sub in d.iterdir():
            if sub.is_dir() and not sub.name.startswith("."):
                cand = sub / fname
                if cand.is_file():
                    sub_hits.append(cand)
                else:
                    sub_hits.extend(p for p in sub.iterdir() if p.is_file() and p.name.lower() == fname_low)
        if len(sub_hits) == 1:
            return sub_hits[0]
    return None


def _rebase_path_value(key: str, raw_val: str):
    """Rebase one INI path value (handles comma-separated lora lists and path:scale suffixes)."""
    kinds = INI_PATH_KEYS.get(key)
    if not kinds or not raw_val:
        return None
    if key in ("lora", "lora-scaled"):
        # Only split on commas when the whole value is not itself an existing single file
        if Path(raw_val).expanduser().is_file():
            return None
        items = [part.strip() for part in raw_val.split(",")]
        changed = False
        new_items = []
        for item in items:
            suffix = ""
            path_part = item
            if key == "lora-scaled":
                m = _SCALE_SUFFIX_RE.match(item)
                if m:
                    path_part, suffix = m.group(1), m.group(2)
            found = _find_rebased_file(path_part, kinds)
            if found is not None:
                new_items.append(ini_path(found) + suffix)
                changed = True
            else:
                new_items.append(item)
        return ",".join(new_items) if changed else None
    found = _find_rebased_file(raw_val, kinds)
    return ini_path(found) if found is not None else None


def rebase_ini_paths(cp, sections=None, quiet: bool = False) -> list:
    """Auto-rebase broken file paths in INI sections when the root folder moved to another drive/folder.
    Returns list of (section, key, old_val, new_val) updated."""
    updates = []
    targets = list(sections) if sections is not None else model_sections(cp)
    for s in targets:
        if s not in cp:
            continue
        for key in INI_PATH_KEYS:
            if key not in cp[s]:
                continue
            old_val = cp[s].get(key)
            if not old_val:
                continue
            new_val = _rebase_path_value(key, old_val)
            if new_val and new_val != old_val:
                cp[s][key] = new_val
                updates.append((s, key, old_val, new_val))
                if not quiet:
                    print(f"Rebased [{s}] {key}:")
                    print(f"   {old_val}  ->  {new_val}")
    return updates


def model_basename(path: Path) -> str:
    m = SHARD_RE.match(path.name)
    return m.group("base") if m else path.stem


def unique_name(cp, path: Path) -> str:
    """Section name for a new model; never collides with an existing section."""
    base = model_basename(path)
    taken = lambda n: n in cp or n == "DEFAULT"  # noqa: E731
    if not taken(base):
        return base
    name = f"{base}-{path.stat().st_size}"
    i = 2
    while taken(name):
        name = f"{base}-{path.stat().st_size}-{i}"
        i += 1
    return name


# ------------------------------------------------------------- metadata
def has_gguf_magic(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"GGUF"
    except OSError:
        return False


def shard_info(path: Path):
    """(index, total) for a split-model shard such as x-00002-of-00005.gguf, else None."""
    m = SHARD_RE.match(path.name)
    return (int(m.group("idx")), int(m.group("total"))) if m else None


def shard_paths(path: Path) -> list:
    """All files a model consists of (just itself when it is not split)."""
    m = SHARD_RE.match(path.name)
    if not m:
        return [path]
    total = int(m.group("total"))
    return [path.with_name(f"{m.group('base')}-{i:05d}-of-{total:05d}.gguf") for i in range(1, total + 1)]


def missing_shards(path: Path) -> list:
    return [p for p in shard_paths(path) if not p.exists()]


def empty_meta() -> dict:
    return {"arch": None, "blocks": None, "ctx_train": None, "experts": 0, "template": None,
            "sampling": {}, "size_gb": 0, "path": None}


def _read_gguf_kv_fast(path: Path):
    """Fast stdlib parser for GGUF v2/v3 little-endian metadata KV header.

    Returns a dict of only the scalar/string keys needed by read_meta(),
    fast-skipping all ARRAY values (including huge tokenizer tables) and
    stopping before tensor descriptors. Returns None for unsupported GGUF
    versions or big-endian files so the caller can fall back to GGUFReader.
    """
    import mmap
    import struct

    hdr_struct = struct.Struct("<4sIQQ")
    u32_struct = struct.Struct("<I")
    u64_struct = struct.Struct("<Q")
    arr_hdr_struct = struct.Struct("<IQ")

    scalar_structs = {
        0: (struct.Struct("<B"), 1),   # UINT8
        1: (struct.Struct("<b"), 1),   # INT8
        2: (struct.Struct("<H"), 2),   # UINT16
        3: (struct.Struct("<h"), 2),   # INT16
        4: (struct.Struct("<I"), 4),   # UINT32
        5: (struct.Struct("<i"), 4),   # INT32
        6: (struct.Struct("<f"), 4),   # FLOAT32
        7: (struct.Struct("<?"), 1),   # BOOL
        10: (struct.Struct("<Q"), 8),  # UINT64
        11: (struct.Struct("<q"), 8),  # INT64
        12: (struct.Struct("<d"), 8),  # FLOAT64
    }
    scalar_sizes = {k: sz for k, (_, sz) in scalar_structs.items()}

    wanted_exact = frozenset(
        k.encode("utf-8")
        for k in ("general.architecture", "tokenizer.chat_template", *SAMPLING_KEYS.values())
    )
    wanted_suffixes = (b".block_count", b".context_length", b".expert_count")
    max_key_len = 1024
    max_array_depth = 8

    def parse_mmap(mm):
        size = len(mm)
        if size < 24:
            raise ValueError("truncated GGUF header")
        magic, version, _tensor_count, kv_count = hdr_struct.unpack_from(mm, 0)
        if magic != b"GGUF":
            raise ValueError("invalid GGUF magic")
        if version not in (2, 3):
            return None
        if kv_count * 13 > size - 24:
            raise ValueError("truncated GGUF metadata")

        unpack_u32 = u32_struct.unpack_from
        unpack_u64 = u64_struct.unpack_from
        unpack_arr_hdr = arr_hdr_struct.unpack_from

        def skip_array(pos, depth=0):
            if depth >= max_array_depth:
                raise ValueError("GGUF array nesting too deep")
            if pos + 12 > size:
                raise ValueError("truncated GGUF array header")
            elem_type, count = unpack_arr_hdr(mm, pos)
            pos += 12
            esize = scalar_sizes.get(elem_type)
            if esize is not None:
                total = count * esize
                if total > size - pos:
                    raise ValueError("truncated GGUF scalar array")
                return pos + total
            if elem_type == 8:
                if count * 8 > size - pos:
                    raise ValueError("truncated GGUF string array")
                for _ in range(count):
                    if pos + 8 > size:
                        raise ValueError("truncated GGUF string array")
                    slen = unpack_u64(mm, pos)[0]
                    pos += 8
                    if slen > size - pos:
                        raise ValueError("truncated GGUF string array element")
                    pos += slen
                return pos
            if elem_type == 9:
                if count * 12 > size - pos:
                    raise ValueError("truncated GGUF nested array")
                for _ in range(count):
                    pos = skip_array(pos, depth + 1)
                return pos
            raise ValueError(f"unknown GGUF array element type {elem_type}")

        kv = {}
        pos = 24
        for _ in range(kv_count):
            if pos + 8 > size:
                raise ValueError("truncated GGUF key length")
            key_len = unpack_u64(mm, pos)[0]
            pos += 8
            if key_len > size - pos:
                raise ValueError("truncated GGUF key")
            if key_len <= max_key_len:
                key_bytes = mm[pos:pos + key_len]
                want_str = key_bytes in wanted_exact
                want_scalar = want_str or key_bytes.endswith(wanted_suffixes)
            else:
                key_bytes = None
                want_str = False
                want_scalar = False
            pos += key_len

            if pos + 4 > size:
                raise ValueError("truncated GGUF value type")
            vtype = unpack_u32(mm, pos)[0]
            pos += 4

            spec = scalar_structs.get(vtype)
            if spec is not None:
                st, sz = spec
                if sz > size - pos:
                    raise ValueError("truncated GGUF scalar value")
                if want_scalar:
                    kv[key_bytes.decode("utf-8", errors="replace")] = st.unpack_from(mm, pos)[0]
                pos += sz
            elif vtype == 8:
                if pos + 8 > size:
                    raise ValueError("truncated GGUF string length")
                slen = unpack_u64(mm, pos)[0]
                pos += 8
                if slen > size - pos:
                    raise ValueError("truncated GGUF string value")
                if want_str:
                    kv[key_bytes.decode("utf-8", errors="replace")] = mm[pos:pos + slen].decode(
                        "utf-8", errors="replace"
                    )
                pos += slen
            elif vtype == 9:
                pos = skip_array(pos, 0)
            else:
                raise ValueError(f"unknown GGUF value type {vtype}")
        return kv

    def parse_file(f, size):
        if size < 24:
            raise ValueError("truncated GGUF header")

        def read_exact(n):
            if n == 0:
                return b""
            data = f.read(n)
            if len(data) != n:
                raise ValueError("unexpected EOF in GGUF metadata")
            return data

        magic, version, _tensor_count, kv_count = hdr_struct.unpack(read_exact(24))
        if magic != b"GGUF":
            raise ValueError("invalid GGUF magic")
        if version not in (2, 3):
            return None
        if kv_count * 13 > size - 24:
            raise ValueError("truncated GGUF metadata")

        unpack_u32 = u32_struct.unpack
        unpack_u64 = u64_struct.unpack
        unpack_arr_hdr = arr_hdr_struct.unpack

        def skip_array(pos, depth=0):
            if depth >= max_array_depth:
                raise ValueError("GGUF array nesting too deep")
            if pos + 12 > size:
                raise ValueError("truncated GGUF array header")
            elem_type, count = unpack_arr_hdr(read_exact(12))
            pos += 12
            esize = scalar_sizes.get(elem_type)
            if esize is not None:
                total = count * esize
                if total > size - pos:
                    raise ValueError("truncated GGUF scalar array")
                if total:
                    f.seek(total, io.SEEK_CUR)
                return pos + total
            if elem_type == 8:
                if count * 8 > size - pos:
                    raise ValueError("truncated GGUF string array")
                for _ in range(count):
                    if pos + 8 > size:
                        raise ValueError("truncated GGUF string array")
                    slen = unpack_u64(read_exact(8))[0]
                    pos += 8
                    if slen > size - pos:
                        raise ValueError("truncated GGUF string array element")
                    if slen:
                        f.seek(slen, io.SEEK_CUR)
                    pos += slen
                return pos
            if elem_type == 9:
                if count * 12 > size - pos:
                    raise ValueError("truncated GGUF nested array")
                for _ in range(count):
                    pos = skip_array(pos, depth + 1)
                return pos
            raise ValueError(f"unknown GGUF array element type {elem_type}")

        kv = {}
        pos = 24
        for _ in range(kv_count):
            if pos + 8 > size:
                raise ValueError("truncated GGUF key length")
            key_len = unpack_u64(read_exact(8))[0]
            pos += 8
            if key_len > size - pos:
                raise ValueError("truncated GGUF key")
            if key_len <= max_key_len:
                key_bytes = read_exact(key_len)
                want_str = key_bytes in wanted_exact
                want_scalar = want_str or key_bytes.endswith(wanted_suffixes)
            else:
                f.seek(key_len, io.SEEK_CUR)
                key_bytes = None
                want_str = False
                want_scalar = False
            pos += key_len

            if pos + 4 > size:
                raise ValueError("truncated GGUF value type")
            vtype = unpack_u32(read_exact(4))[0]
            pos += 4

            spec = scalar_structs.get(vtype)
            if spec is not None:
                st, sz = spec
                if sz > size - pos:
                    raise ValueError("truncated GGUF scalar value")
                if want_scalar:
                    kv[key_bytes.decode("utf-8", errors="replace")] = st.unpack(read_exact(sz))[0]
                else:
                    f.seek(sz, io.SEEK_CUR)
                pos += sz
            elif vtype == 8:
                if pos + 8 > size:
                    raise ValueError("truncated GGUF string length")
                slen = unpack_u64(read_exact(8))[0]
                pos += 8
                if slen > size - pos:
                    raise ValueError("truncated GGUF string value")
                if want_str:
                    kv[key_bytes.decode("utf-8", errors="replace")] = read_exact(slen).decode(
                        "utf-8", errors="replace"
                    )
                elif slen:
                    f.seek(slen, io.SEEK_CUR)
                pos += slen
            elif vtype == 9:
                pos = skip_array(pos, 0)
            else:
                raise ValueError(f"unknown GGUF value type {vtype}")
        return kv

    with open(path, "rb", buffering=1024 * 1024) as f:
        size = os.fstat(f.fileno()).st_size
        if size < 24:
            raise ValueError("truncated GGUF header")
        mm = None
        try:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        except (OSError, ValueError, OverflowError):
            mm = None
        if mm is not None:
            try:
                return parse_mmap(mm)
            finally:
                mm.close()
        f.seek(0)
        return parse_file(f, size)


def read_meta(path: Path) -> dict:
    """Read only what affects the flags. Fails softly."""
    meta = empty_meta()
    # a split model is several files: count them all, or the VRAM estimate is wrong
    meta["size_gb"] = round(sum(p.stat().st_size for p in shard_paths(path) if p.exists()) / 1024**3, 2)
    try:
        kv = _read_gguf_kv_fast(path)
        if kv is not None:
            def get(key):
                return kv.get(key)
        else:
            from gguf import GGUFReader

            r = GGUFReader(str(path))

            def get(key):
                f = r.fields.get(key)
                if f is None:
                    return None
                try:
                    val = f.contents()
                    if hasattr(val, "__len__") and not isinstance(val, (str, bytes)) and len(val) == 1:
                        val = val[0]
                    return val
                except Exception:  # noqa: BLE001
                    return None

        def as_int(val, default=None):
            if val is None:
                return default
            try:
                return int(val)
            except (TypeError, ValueError):
                return default

        arch = get("general.architecture")
        if arch is not None:
            arch = str(arch)
        meta["arch"] = arch
        if arch:
            meta["blocks"] = as_int(get(f"{arch}.block_count"))
            meta["ctx_train"] = as_int(get(f"{arch}.context_length"))
            meta["experts"] = as_int(get(f"{arch}.expert_count"), 0) or 0
        tmpl = get("tokenizer.chat_template")
        meta["template"] = str(tmpl) if tmpl is not None else None
        # sampling defaults the model author embedded (not every GGUF has them)
        for flag, gk in SAMPLING_KEYS.items():
            v = get(gk)
            if v is not None:
                try:
                    meta["sampling"][flag] = str(int(v)) if flag == "top-k" else f"{float(v):.4g}"
                except (TypeError, ValueError):
                    pass
    except ImportError:
        print("warning: the 'gguf' package is not installed, so no metadata is available "
              "(pip install gguf)", file=sys.stderr)
    except Exception as e:  # noqa: BLE001
        print(f"warning: could not read metadata ({e})", file=sys.stderr)
    return meta

def gguf_defaults(meta: dict, flags=None) -> dict:
    """Starting values for a model, derived from its own GGUF.
    Only keys whose flag exists in your llama-server build are returned."""
    d = {}
    if meta.get("ctx_train") and supported(flags, "ctx-size"):
        d["ctx-size"] = str(min(int(meta["ctx_train"]), MAX_SAFE_CTX))
    if meta.get("template") and supported(flags, "jinja"):
        d["jinja"] = "true"
    for k, v in (meta.get("sampling") or {}).items():
        if supported(flags, k):
            d[k] = v
    return d


# ------------------------------------------------------ system capabilities
# These shell out (llama-server --help can take seconds: it initialises CUDA), and a single
# command asks for them several times, so every one is computed once per run.
@functools.lru_cache(maxsize=None)
def server_flags():
    """Flags that exist in YOUR llama-server build (cached in server-cache.json). None = could not check."""
    if not LLAMA_SERVER.is_file():
        print(f"warning: llama-server not found at {LLAMA_SERVER} (run: llm-add --server update); "
              "showing all settings", file=sys.stderr)
        return None
    cache, dirty = _load_server_cache()
    try:
        st = LLAMA_SERVER.stat()
        sig = [st.st_size, st.st_mtime_ns]
        key = _cache_key(LLAMA_SERVER)
        hit = cache.get(key)
        if isinstance(hit, dict) and hit.get("sig") == sig and isinstance(hit.get("flags"), list) and hit["flags"]:
            if dirty:
                _save_server_cache(cache)
            return frozenset(hit["flags"])
    except OSError:
        sig, key, hit = None, None, None
    try:
        p = subprocess.run([str(LLAMA_SERVER), "--help"], capture_output=True, encoding="utf-8",
                           errors="replace", timeout=30, cwd=str(LLAMA_SERVER.parent))
        found = frozenset(re.findall(r"--[a-z0-9][a-z0-9-]*", (p.stdout or "") + "\n" + (p.stderr or "")))
        if found and sig is not None and key is not None:
            entry = dict(hit) if isinstance(hit, dict) and hit.get("sig") == sig else {}
            entry.update({"sig": sig, "flags": sorted(found)})
            cache[key] = entry
            _save_server_cache(cache)
        elif dirty:
            _save_server_cache(cache)
        return found or None
    except Exception:  # noqa: BLE001
        return None


@functools.lru_cache(maxsize=None)
def fa_all_quants():
    """Was llama.cpp built with -DGGML_CUDA_FA_ALL_QUANTS=ON? True/False, or None if unknown.
    Checks optional `fa_all_quants` override in config.json first, then CMakeCache.txt up to 3 levels."""
    if isinstance(CFG.get("fa_all_quants"), bool):
        return CFG["fa_all_quants"]
    candidates = [
        LLAMA_SERVER.parent / "CMakeCache.txt",
        LLAMA_SERVER.parent.parent / "CMakeCache.txt",
        LLAMA_SERVER.parent.parent.parent / "CMakeCache.txt",
    ]
    cache = next((c for c in candidates if c.is_file()), None)
    if cache is None:
        return None
    try:
        for line in cache.read_text(errors="ignore").splitlines():
            if line.startswith("GGML_CUDA_FA_ALL_QUANTS"):
                return line.split("=", 1)[1].strip().upper() in ("ON", "1", "TRUE", "YES")
        return False  # variable absent = default OFF
    except OSError:
        return None


@functools.lru_cache(maxsize=None)
def cpu_info():
    """(physical cores, logical CPUs)."""
    logical = os.cpu_count() or 1
    if IS_WIN:
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum"],
                capture_output=True, text=True, timeout=20).stdout.strip()
            return (int(out) if out.isdigit() and int(out) > 0 else logical), logical
        except Exception:  # noqa: BLE001
            return logical, logical
    try:
        out = subprocess.run(["lscpu", "-p=CORE,SOCKET"], capture_output=True, text=True, timeout=10).stdout
        pairs = {tuple(line.split(",")) for line in out.splitlines() if line and not line.startswith("#")}
        phys = len(pairs) or logical
    except Exception:  # noqa: BLE001
        phys = logical
    return phys, logical


@functools.lru_cache(maxsize=None)
def gpu_info():
    """(number of GPUs, total VRAM in GB)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=15).stdout.split()
        mem = [int(x) for x in out]
        return len(mem), round(sum(mem) / 1024, 1)
    except Exception:  # noqa: BLE001
        return 0, 0.0


def kv_warnings(current: dict, base) -> list:
    """Problems with the chosen KV-cache settings, as readable messages.
    `base` = the values inherited from [*] ({} when editing [*] itself)."""

    def eff(k, d):
        return current.get(k) or base.get(k) or d

    k, v, fa = eff("cache-type-k", "f16"), eff("cache-type-v", "f16"), eff("flash-attn", "auto")
    out = []
    if v not in ("f16", "f32", "bf16") and fa == "off":
        out.append("a quantized V cache needs flash-attn = on")
    kv_in_ram = eff("kv-offload", "true") == "false"
    if not kv_in_ram and fa != "off" and (k, v) not in SAFE_KV_PAIRS:
        state = fa_all_quants()
        if state is not True:
            out.append(f"K={k} / V={v} is a mixed or uncommon pair. Without a CUDA build made with "
                       "-DGGML_CUDA_FA_ALL_QUANTS=ON, flash attention silently falls back to the CPU "
                       "(extremely slow). " + ("Your build was compiled WITHOUT it."
                                               if state is False else "Could not verify your build."))
    return out


# ---------------------------------------- values: normalize and validate
def _normalize_path_item(raw: str, keep_scale: bool = False) -> str:
    t = (raw or "").strip().strip("\"'")
    if not t:
        return ""
    suffix = ""
    if keep_scale:
        m = _SCALE_SUFFIX_RE.match(t)
        if m:
            t, suffix = m.group(1).strip().strip("\"'"), m.group(2)
    if IS_WIN:
        t = t.replace("\\", "/")
    return t + suffix


def normalize(key, text) -> str:
    """Forgiving input: '35:30', '35 30', '35, 30' -> '35,30'; '0,7' -> '0.7'; quoted Windows paths."""
    t = (text or "").strip()
    if key == "tensor-split":
        t = re.sub(r"[\s:;/|]+", ",", t)
        t = re.sub(r",+", ",", t).strip(",")
    elif key in FLOAT_KEYS or key in SIGNED_FLOAT_KEYS:
        t = t.replace(",", ".")
    elif key in PATH_KEYS:
        if key in ("lora", "lora-scaled"):
            unquoted = t.strip("\"'")
            if unquoted and Path(unquoted).expanduser().is_file():
                t = _normalize_path_item(unquoted, keep_scale=(key == "lora-scaled"))
            else:
                parts = [_normalize_path_item(p, keep_scale=(key == "lora-scaled")) for p in t.split(",")]
                t = ",".join(p for p in parts if p)
        else:
            t = _normalize_path_item(t, keep_scale=False)
    return t


def check(key, text):
    """True if OK, otherwise an error message (as questionary's validate expects)."""
    t = normalize(key, text)
    if t == "":
        return True
    if key in INT_KEYS:  # [0-9], not str.isdigit(): that also accepts things like '²' or Arabic digits
        return re.fullmatch(r"[0-9]+", t) is not None or "whole number only"
    if key in SIGNED_INT_KEYS:
        return re.fullmatch(r"-?[0-9]+", t) is not None or "whole number only (may be negative, e.g. -1)"
    if key in FLOAT_KEYS:
        return re.fullmatch(r"[0-9]+(\.[0-9]+)?|\.[0-9]+", t) is not None or "number only, e.g. 0.7"
    if key in SIGNED_FLOAT_KEYS:
        return re.fullmatch(r"-?([0-9]+(\.[0-9]+)?|\.[0-9]+)", t) is not None or "number only, e.g. 0.5 or -0.5"
    if key == "tensor-split":
        return re.fullmatch(r"[0-9]+(\.[0-9]+)?(,[0-9]+(\.[0-9]+)?)+", t) is not None or "e.g. 35,30"
    if key == "chat-template-kwargs":
        try:
            return isinstance(json.loads(t), dict) or "must be a JSON object"
        except ValueError:
            return 'invalid JSON, e.g. {"enable_thinking":false}'
    return True


def normalize_flag_name(text: str) -> str:
    """Clean a user-entered custom flag name (strips leading dashes and whitespace)."""
    return (text or "").strip().lstrip("-").strip()


def check_flag_name(text: str):
    k = normalize_flag_name(text)
    if not k:
        return True
    if k in ("model", "DEFAULT"):
        return f"'{k}' cannot be edited as a custom flag"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", k):
        return "flag name only (letters, digits, '-', '_', '.'; no spaces or '=')"
    return True


# ------------------------------------------ settings available per model
def _list_typed_ggufs(kind: str) -> list:
    """Return sorted .gguf files inside the folder for `kind` (e.g. mmproj/, lora/, mtp/)."""
    d = type_dir(kind)
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() == ".gguf")


CATEGORY_ORDER = (
    "Core & Context",
    "GPU, VRAM & MoE",
    "Memory, Loading & CPU",
    "Attachments & Vision",
    "Reasoning & Templates",
    "Sampling & Penalties",
    "Context & RoPE / YaRN",
    "Speculative & Embeddings",
    "Device & Low-Level",
    "Custom & Build Flags",
)

FLAG_CATEGORY = {
    # Core & Context
    "ctx-size": "Core & Context",
    "parallel": "Core & Context",
    "sleep-idle-seconds": "Core & Context",
    "n-predict": "Core & Context",
    # GPU, VRAM & MoE
    "n-gpu-layers": "GPU, VRAM & MoE",
    "tensor-split": "GPU, VRAM & MoE",
    "split-mode": "GPU, VRAM & MoE",
    "flash-attn": "GPU, VRAM & MoE",
    "cache-type-k": "GPU, VRAM & MoE",
    "cache-type-v": "GPU, VRAM & MoE",
    "kv-offload": "GPU, VRAM & MoE",
    "kv-unified": "GPU, VRAM & MoE",
    "n-cpu-moe": "GPU, VRAM & MoE",
    "override-tensor": "GPU, VRAM & MoE",
    "op-offload": "GPU, VRAM & MoE",
    "swa-full": "GPU, VRAM & MoE",
    "cache-reuse": "GPU, VRAM & MoE",
    "fit": "GPU, VRAM & MoE",
    "fit-ctx": "GPU, VRAM & MoE",
    "fit-target": "GPU, VRAM & MoE",
    # Memory, Loading & CPU
    "batch-size": "Memory, Loading & CPU",
    "ubatch-size": "Memory, Loading & CPU",
    "load-mode": "Memory, Loading & CPU",
    "lazy-mode": "Memory, Loading & CPU",
    "mmap": "Memory, Loading & CPU",
    "mlock": "Memory, Loading & CPU",
    "direct-io": "Memory, Loading & CPU",
    "cache-ram": "Memory, Loading & CPU",
    "warmup": "Memory, Loading & CPU",
    "threads": "Memory, Loading & CPU",
    "threads-batch": "Memory, Loading & CPU",
    # Attachments & Vision
    "mmproj": "Attachments & Vision",
    "mmproj-offload": "Attachments & Vision",
    "image-min-tokens": "Attachments & Vision",
    "image-max-tokens": "Attachments & Vision",
    "lora": "Attachments & Vision",
    "lora-scaled": "Attachments & Vision",
    "model-draft": "Attachments & Vision",
    "mtp": "Attachments & Vision",
    # Reasoning & Templates
    "jinja": "Reasoning & Templates",
    "chat-template-kwargs": "Reasoning & Templates",
    "reasoning": "Reasoning & Templates",
    "reasoning-format": "Reasoning & Templates",
    "reasoning-budget": "Reasoning & Templates",
    "chat-template": "Reasoning & Templates",
    "chat-template-file": "Reasoning & Templates",
    # Sampling & Penalties
    "temp": "Sampling & Penalties",
    "top-p": "Sampling & Penalties",
    "top-k": "Sampling & Penalties",
    "min-p": "Sampling & Penalties",
    "dry-multiplier": "Sampling & Penalties",
    "dry-base": "Sampling & Penalties",
    "dry-allowed-length": "Sampling & Penalties",
    "dry-penalty-last-n": "Sampling & Penalties",
    "dry-sequence-breaker": "Sampling & Penalties",
    "repeat-penalty": "Sampling & Penalties",
    "repeat-last-n": "Sampling & Penalties",
    "presence-penalty": "Sampling & Penalties",
    "frequency-penalty": "Sampling & Penalties",
    "xtc-probability": "Sampling & Penalties",
    "xtc-threshold": "Sampling & Penalties",
    "typical": "Sampling & Penalties",
    "top-nsigma": "Sampling & Penalties",
    "dynatemp-range": "Sampling & Penalties",
    "dynatemp-exp": "Sampling & Penalties",
    "mirostat": "Sampling & Penalties",
    "mirostat-lr": "Sampling & Penalties",
    "mirostat-ent": "Sampling & Penalties",
    "samplers": "Sampling & Penalties",
    "seed": "Sampling & Penalties",
    # Context & RoPE / YaRN
    "rope-scaling": "Context & RoPE / YaRN",
    "rope-scale": "Context & RoPE / YaRN",
    "yarn-orig-ctx": "Context & RoPE / YaRN",
    "rope-freq-base": "Context & RoPE / YaRN",
    "rope-freq-scale": "Context & RoPE / YaRN",
    "yarn-ext-factor": "Context & RoPE / YaRN",
    "yarn-attn-factor": "Context & RoPE / YaRN",
    "yarn-beta-fast": "Context & RoPE / YaRN",
    "yarn-beta-slow": "Context & RoPE / YaRN",
    # Speculative & Embeddings
    "draft-max": "Speculative & Embeddings",
    "draft-min": "Speculative & Embeddings",
    "draft-p-min": "Speculative & Embeddings",
    "n-gpu-layers-draft": "Speculative & Embeddings",
    "device-draft": "Speculative & Embeddings",
    "embeddings": "Speculative & Embeddings",
    "reranking": "Speculative & Embeddings",
    "pooling": "Speculative & Embeddings",
    # Device & Low-Level
    "device": "Device & Low-Level",
    "main-gpu": "Device & Low-Level",
    "repack": "Device & Low-Level",
    "numa": "Device & Low-Level",
    "prio": "Device & Low-Level",
    "poll": "Device & Low-Level",
    "override-kv": "Device & Low-Level",
    "check-tensors": "Device & Low-Level",
}

BOOL_NO_FLAGS = frozenset({
    "kv-offload", "kv-unified", "mmap", "op-offload", "direct-io",
    "warmup", "repack", "mmproj-offload", "swa-full",
})


def flag_supported(flags, key: str) -> bool:
    """True if build supports --KEY (or --no-KEY for negated boolean flags); None flags = assume yes."""
    if supported(flags, key):
        return True
    if key in BOOL_NO_FLAGS and supported(flags, f"no-{key}"):
        return True
    return False


def setting_category(key: str) -> str:
    return FLAG_CATEGORY.get(key, "Custom & Build Flags")


def build_tiered_settings(meta: dict, flags, n_gpu: int, current=None, is_global: bool = False) -> dict:
    """Build the 3-tier settings schema (Basic -> Advanced -> Expert) for THIS model and build.
    Each setting tuple is: (key, label, kind, choices, hint).
    Returns {'basic': [...], 'advanced': [...], 'expert': [...], 'all_help': [...]}.
    - basic   : core daily-driver settings (minimal clutter on model setup).
    - advanced: secondary build-supported flags (attachments, GPU/MoE, memory/CPU, RoPE, reasoning, sampling).
    - expert  : deep hardware/testing flags + ALL settings hidden by GGUF/GPU/build heuristics + any existing
                custom keys in `current`, plus `all_help` listing every remaining flag from `llama-server --help`."""
    cur = current or {}

    def has(key):
        return flag_supported(flags, key)

    ctx_max = meta.get("ctx_train") or 262144
    ctx_choices = [str(c) for c in CTX_STEPS if c <= ctx_max]
    if str(ctx_max) not in ctx_choices:
        ctx_choices.append(str(ctx_max))
    ctx_label = f"context window (max {ctx_max})" if meta.get("ctx_train") else "context window"

    blocks = meta.get("blocks")
    note = f"{blocks} layers" if blocks else "layers unknown"
    ngl = ["999"]
    for d in (2, 4, 8):
        if blocks and blocks - d > 0 and str(blocks - d) not in ngl:
            ngl.append(str(blocks - d))
    ngl.append("0")

    kvt_basic = list(KV_TYPES) + (["q5_0", "iq4_nl"] if fa_all_quants() is True else [])
    phys, logical = cpu_info()
    cpu_note = f"{phys}c/{logical}t"
    tpl = meta.get("template") or ""
    experts = meta.get("experts") or 0
    ctx_train = meta.get("ctx_train")

    # Reusable setting definitions (used in Basic/Advanced when applicable, or surfaced in Expert otherwise)
    s_ctx = ("ctx-size", ctx_label, "choice", ctx_choices,
             "KV cache grows with this; the main VRAM cost after the weights")
    s_ngl = ("n-gpu-layers", f"GPU layers ({note})", "choice", ngl,
             "999 = everything on GPU (safe for 100+ layer models too). Every layer left on the CPU "
             "slows generation (MoE models: prefer n-cpu-moe)")
    s_tsplit = ("tensor-split", f"split across {max(n_gpu, 2)} GPUs", "text", None,
                "e.g. 35,30 (also accepts 35:30 or 35 30): balance VRAM between cards")
    s_smode = ("split-mode", "GPU split mode (-sm)", "choice", ["layer", "row", "none"],
               "layer = default (whole layers per GPU); row = split each matrix (usually slower "
               "without NVLink); none = a single GPU")
    s_fa = ("flash-attn", "flash attention", "choice", ["on", "off", "auto"],
            "required for a quantized V cache")
    s_kvk = ("cache-type-k", "KV cache type (K)", "choice", kvt_basic,
             "q8_0 halves K cache memory. Pairs other than f16/f16, q8_0/q8_0, q4_0/q4_0 need a "
             "CUDA build with FA_ALL_QUANTS")
    s_kvv = ("cache-type-v", "KV cache type (V)", "choice", kvt_basic,
             "needs flash-attn on; q4_0 hurts quality more; keep K and V the same type unless "
             "your build has FA_ALL_QUANTS")
    s_kvo = ("kv-offload", "KV cache on GPU (false = RAM)", "choice",
             ["true", "false"],
             "false frees VRAM for a huge context, but attention then runs on the CPU "
             "and slows down as the context fills")
    s_moe = ("n-cpu-moe", f"MoE layers on CPU (0-{blocks or '?'})", "text", None,
             (f"MoE model ({experts} experts): exact number of MoE layers whose experts stay on CPU"
              if experts else "exact number of MoE layers whose experts stay on CPU (fine-grained VRAM control)"))
    s_par = ("parallel", "parallel slots", "choice", ["1", "2", "4"],
             "context is split between slots; 1 for a single user")
    s_jinja = ("jinja", "use model jinja chat template", "choice", ["true", "false"],
               "needed for tool calling and reasoning templates")
    s_ctk = ("chat-template-kwargs", "template kwargs (thinking/effort)", "choice",
             list(CHAT_TEMPLATE_KWARGS_CHOICES),
             "Select reasoning effort or thinking mode for the model template")
    s_idle = ("sleep-idle-seconds", "unload after idle seconds", "choice",
              ["0", "300", "600", "900", "1800"], "0 = never unload")

    # ---------------- Tier 1: BASIC ----------------
    basic = []
    expert = []

    basic.append(s_ctx)
    basic.append(s_ngl)
    if has("tensor-split"):
        (basic if n_gpu >= 2 else expert).append(s_tsplit)
    else:
        expert.append(s_tsplit)
    if has("split-mode"):
        (basic if n_gpu >= 2 else expert).append(s_smode)
    else:
        expert.append(s_smode)
    if has("flash-attn"):
        basic.append(s_fa)
    else:
        expert.append(s_fa)
    if has("cache-type-k"):
        basic.append(s_kvk)
    else:
        expert.append(s_kvk)
    if has("cache-type-v"):
        basic.append(s_kvv)
    else:
        expert.append(s_kvv)
    if has("kv-offload"):
        basic.append(s_kvo)
    else:
        expert.append(s_kvo)
    moe_in_basic = has("n-cpu-moe") and bool(experts or "n-cpu-moe" in cur)
    if moe_in_basic:
        basic.append(s_moe)
    if has("parallel"):
        basic.append(s_par)
    else:
        expert.append(s_par)
    if has("jinja"):
        (basic if (tpl or "jinja" in cur) else expert).append(s_jinja)
    else:
        expert.append(s_jinja)
    if has("chat-template-kwargs"):
        basic.append(s_ctk)
    else:
        expert.append(s_ctk)
    for key, label in (("temp", "temperature"), ("top-p", "top-p"), ("top-k", "top-k"), ("min-p", "min-p")):
        item = (key, label, "text", None, "leave empty to use the server default")
        (basic if has(key) else expert).append(item)
    if has("sleep-idle-seconds"):
        basic.append(s_idle)
    else:
        expert.append(s_idle)

    # ---------------- Tier 2: ADVANCED ----------------
    advanced = []

    def add_adv(item, cond=True):
        """Place `item` in Advanced if supported by build & `cond` holds, otherwise expose in Expert."""
        key = item[0]
        if cond and (has(key) or key in cur):
            advanced.append(item)
        else:
            expert.append(item)

    # Attachments & Vision (mmproj, lora, draft/mtp)
    add_adv(("mmproj", "mmproj file (vision/audio)", "path", "mmproj",
             "Pick from mmproj/ or paste full path to a .gguf projector (quotes are stripped automatically)"),
            cond=not is_global)
    add_adv(("mmproj-offload", "offload mmproj to GPU", "choice", ["true", "false"],
             "false keeps mmproj on CPU (frees significant VRAM on 8GB-16GB GPUs with F16 projectors)"))
    add_adv(("image-min-tokens", "vision image min tokens", "choice", ["256", "512", "1024", "2048"],
             "minimum token budget per image for multimodal models (e.g. Qwen VL / Gemma 4)"))
    add_adv(("image-max-tokens", "vision image max tokens", "choice", ["1024", "2048", "4096", "8192"],
             "maximum token budget per image for multimodal models (controls vision VRAM & detail)"))
    add_adv(("lora", "LoRA adapter path(s)", "path", "lora",
             "Pick from lora/ or paste full path (comma-separated for multiple LoRAs)"),
            cond=not is_global)
    add_adv(("lora-scaled", "LoRA with scale (path:scale)", "path", "lora",
             "Pick from lora/ or paste full path:scale, e.g. D:/local-ai/lora/style.gguf:0.8"),
            cond=not is_global)
    add_adv(("model-draft", "draft / speculative model path", "path", "mtp",
             "Pick from mtp/ or paste full path to a draft .gguf model"),
            cond=not is_global)
    add_adv(("mtp", "MTP file path", "path", "mtp",
             "Pick from mtp/ or paste full path to an MTP .gguf file"),
            cond=not is_global)

    # GPU, VRAM & MoE
    if not moe_in_basic:
        add_adv(s_moe)
    add_adv(("override-tensor", "override tensor device (-ot)", "text", None,
             "regex=device, e.g. \\.ffn_.*_exps\\.=CPU (comma-separated for multiple rules)"))
    add_adv(("op-offload", "offload host tensor ops to GPU", "choice", ["true", "false"],
             "controls offloading host tensor operations to GPU; worth testing on hybrid CPU/GPU MoE setups"))
    add_adv(("cache-reuse", "KV cache reuse min chunk", "text", None,
             "min chunk size to reuse KV cache via shifting (0 = disabled)"))
    add_adv(("swa-full", "full-size SWA cache", "choice", ["true", "false"],
             "use full-size sliding-window attention cache (uses more VRAM, improves prompt reuse)"))
    add_adv(("kv-unified", "unified KV buffer across slots", "choice", ["true", "false"],
             "share a single unified KV buffer across parallel slots"))
    add_adv(("fit", "auto-fit model & ctx to VRAM", "choice", ["on", "off"],
             "automatically adjust parameters to fit available device memory"))
    add_adv(("fit-ctx", "auto-fit minimum context size", "choice", ["4096", "8192", "16384", "32768"],
             "minimum context size target when --fit is enabled"))
    add_adv(("fit-target", "auto-fit VRAM headroom (MiB)", "choice", ["512", "1024", "2048"],
             "target free memory margin per device in MiB when --fit is enabled"))

    # Memory, Loading & CPU
    add_adv(("batch-size", "logical batch size (-b)", "choice", ["256", "512", "1024", "2048"],
             "max tokens submitted at once while reading the prompt (default 2048)"))
    add_adv(("ubatch-size", "physical micro-batch (-ub)", "choice", ["64", "128", "256", "512"],
             "mainly sets the GPU compute buffer: smaller frees VRAM, slows prompt processing (default 512)"))
    add_adv(("load-mode", "model load mode (-lm)", "choice",
             ["auto", "none", "mmap", "mlock", "mmap+mlock", "dio"],
             "none = best with CPU/MoE offload; mmap = default; mlock = keep in RAM without swap"))
    add_adv(("lazy-mode", "lazy loading mode", "choice",
             ["true", "false", "on", "off", "auto"],
             "defer tensor loading until needed (build/fork-dependent; choose custom... for other values)"))
    add_adv(("mmap", "memory-map model file", "choice", ["true", "false"],
             "false (--no-mmap) reads whole file into RAM first: slower start, avoids page-cache stalls; true maps lazily"))
    add_adv(("mlock", "lock model in RAM", "choice", ["true", "false"],
             "forces system to keep model in RAM rather than swapping to disk"))
    add_adv(("direct-io", "direct disk I/O (bypass cache)", "choice", ["true", "false"],
             "use direct I/O when loading weights, bypassing OS page cache"))
    add_adv(("cache-ram", "prompt cache RAM limit (MiB)", "choice", ["-1", "0", "2048", "4096", "8192", "16384"],
             "-1 = unlimited, 0 = disabled, N = max RAM in MiB for prompt/KV caching"))
    add_adv(("warmup", "run warmup pass on load", "choice", ["true", "false"],
             "false (--no-warmup) speeds up model switching in router mode"))
    add_adv(("threads", f"CPU gen threads ({cpu_note})", "choice",
             [str(o) for o in sorted({max(1, phys - 1), phys, logical})],
             "matters only for work done on the CPU (n-cpu-moe, or partial GPU offload); usually = physical cores"))
    add_adv(("threads-batch", f"CPU prompt threads ({cpu_note})", "choice",
             [str(o) for o in sorted({phys, logical})],
             "used while reading the prompt; little effect when everything runs on the GPU"))

    # Reasoning & Chat Templates
    add_adv(("reasoning", "enable reasoning/thinking", "choice", ["on", "off", "auto"],
             "direct switch for reasoning/thinking output in newer llama.cpp builds"))
    add_adv(("reasoning-format", "reasoning parser format", "choice", ["auto", "deepseek", "none"],
             "extracts thinking/reasoning blocks into separate API field (deepseek / auto / none)"))
    add_adv(("reasoning-budget", "reasoning token budget", "choice", ["-1", "0", "1024", "4096", "8192"],
             "-1 = unlimited thinking, 0 = disable thinking, N = max reasoning tokens"))
    add_adv(("chat-template", "built-in chat template name", "text", None,
             "force a built-in template name (e.g. chatml, llama3) instead of the GGUF template"))
    add_adv(("chat-template-file", "external .jinja template file", "text", None,
             "full path to a custom .jinja chat template file for testing templates without modifying the GGUF"))

    # Context & RoPE / YaRN (in Advanced when stretching ctx is plausible; always in Expert)
    stretch_ok = bool(ctx_train and ctx_train < 262144)
    add_adv(("rope-scaling", "RoPE scaling mode", "choice", ["yarn", "linear", "none"],
             "use yarn together with rope-scale and yarn-orig-ctx"),
            cond=(stretch_ok or "rope-scaling" in cur))
    add_adv(("rope-scale", "RoPE scale factor", "choice", ["2", "4", "8"],
             "e.g. 32K trained -> 128K needs 4"),
            cond=(stretch_ok or "rope-scale" in cur))
    add_adv(("yarn-orig-ctx", "YaRN original trained ctx", "choice",
             ([str(ctx_train)] if ctx_train else ["32768", "65536", "131072"]),
             "set to the context length the model was trained on"),
            cond=(stretch_ok or "yarn-orig-ctx" in cur))

    # Sampling & Penalties
    add_adv(("dry-multiplier", "DRY penalty multiplier", "text", None,
             "0.0 = disabled; try 0.8 to reduce repetitive loops without hurting coherence"))
    add_adv(("dry-base", "DRY exponential base", "text", None,
             "default 1.75; penalty grows as multiplier * base^(length - allowed_length)"))
    add_adv(("dry-allowed-length", "DRY allowed repeat length", "text", None,
             "default 2; sequences up to this length are not penalized by DRY"))
    add_adv(("dry-penalty-last-n", "DRY lookback tokens", "text", None,
             "how many recent tokens DRY scans (-1 = full context, 0 = disabled)"))
    add_adv(("dry-sequence-breaker", "DRY sequence breaker", "text", None,
             'token/string that breaks DRY repeat matching (e.g. "\\n" or "none")'))
    add_adv(("repeat-penalty", "repeat penalty", "text", None,
             "1.0 = disabled; typical 1.05 - 1.15"))
    add_adv(("repeat-last-n", "repeat lookback tokens", "text", None,
             "default 64; 0 = disabled, -1 = full context"))
    add_adv(("presence-penalty", "presence penalty", "text", None,
             "0.0 = disabled; positive discourages repeating already-seen tokens"))
    add_adv(("frequency-penalty", "frequency penalty", "text", None,
             "0.0 = disabled; scales penalty by how often a token appeared"))
    add_adv(("xtc-probability", "XTC sampler probability", "text", None,
             "0.0 = disabled; e.g. 0.1 - 0.5 for more creative/less cliched text"))
    add_adv(("xtc-threshold", "XTC sampler threshold", "text", None,
             "default 0.1; tokens above this probability are eligible for XTC removal"))
    add_adv(("typical", "locally typical (typical-p)", "text", None,
             "1.0 = disabled; e.g. 0.95"))
    add_adv(("top-nsigma", "top-n-sigma sampling", "text", None,
             "0.0 or negative = disabled; e.g. 1.0 - 2.0"))
    add_adv(("dynatemp-range", "dynamic temp range", "text", None,
             "0.0 = disabled; varies temp around base temp based on entropy"))
    add_adv(("dynatemp-exp", "dynamic temp exponent", "text", None,
             "default 1.0; controls dynamic temperature curve"))
    add_adv(("mirostat", "Mirostat mode (0/1/2)", "choice", ["0", "1", "2"],
             "0 = disabled, 1 = Mirostat, 2 = Mirostat 2.0"))
    add_adv(("mirostat-lr", "Mirostat learning rate (eta)", "text", None, "default 0.1"))
    add_adv(("mirostat-ent", "Mirostat target entropy (tau)", "text", None, "default 5.0"))
    add_adv(("samplers", "sampler chain order", "text", None,
             "semicolon-separated sampler order, e.g. top_k;typ_p;top_p;min_p;temperature"))
    add_adv(("n-predict", "default max output tokens (-n)", "choice", ["-1", "512", "1024", "2048", "4096", "8192"],
             "-1 = unlimited; caps generation length per request if client does not specify one"))
    add_adv(("seed", "RNG seed (-1 = random)", "text", None, "fixed integer for reproducible output, -1 = random"))

    # ---------------- Tier 3: EXPERT ----------------
    # Deep device/hardware, model diagnostics, low-level YaRN, speculative tuning & embeddings/rerank.
    expert_only = [
        # Device & Low-Level
        ("device", "compute device(s) (-dev)", "text", None,
         "comma-separated devices (run llama-server --list-devices; e.g. CUDA0 / CUDA0,CUDA1 / none)"),
        ("main-gpu", "primary GPU index (-mg)", "choice", ["0", "1", "2", "3"],
         "GPU index used for scratch/small tensors and single-GPU mode"),
        ("repack", "CPU weight repacking", "choice", ["true", "false"],
         "enable/disable online CPU weight repacking for faster SIMD matmul"),
        ("numa", "NUMA memory strategy", "choice", ["distribute", "isolate", "numactl"],
         "multi-socket CPU memory optimization (leave unset on single-socket desktops)"),
        ("prio", "process/thread priority", "choice", ["-1", "0", "1", "2", "3"],
         "-1 = low, 0 = normal, 1 = medium, 2 = high, 3 = realtime"),
        ("poll", "CPU busy-wait polling (0-100)", "choice", ["0", "50", "100"],
         "0 = low CPU idle usage, 50 = default, 100 = lowest latency"),
        ("override-kv", "override GGUF metadata (-kv)", "text", None,
         "key=type:value (e.g. llama.context_length=int:65536) to test metadata tweaks without repacking"),
        ("check-tensors", "verify tensor data on load", "choice", ["true", "false"],
         "validate GGUF tensor integrity at load time (helpful to catch corrupt/bad quants)"),
        # Low-Level RoPE / YaRN
        ("rope-freq-base", "RoPE base frequency", "text", None,
         "override RoPE theta base frequency (0 = from model GGUF)"),
        ("rope-freq-scale", "RoPE frequency scale", "text", None,
         "reciprocal of context extension factor (alternative to rope-scale)"),
        ("yarn-ext-factor", "YaRN extrapolation factor", "text", None,
         "YaRN extrapolation mix factor (-1.0 = default/auto)"),
        ("yarn-attn-factor", "YaRN attention factor", "text", None,
         "YaRN attention magnitude scaling factor (default 1.0)"),
        ("yarn-beta-fast", "YaRN beta fast", "text", None,
         "YaRN low-correction dimension (default 32.0)"),
        ("yarn-beta-slow", "YaRN beta slow", "text", None,
         "YaRN high-correction dimension (default 1.0)"),
        # Speculative Decoding Tuning
        ("draft-max", "speculative max draft tokens", "choice", ["4", "8", "16", "32"],
         "max tokens drafted per step when model-draft is set (default 16)"),
        ("draft-min", "speculative min draft tokens", "choice", ["0", "1", "2", "4"],
         "minimum draft tokens per speculative step"),
        ("draft-p-min", "speculative min probability", "text", None,
         "minimum draft token probability threshold (e.g. 0.75)"),
        ("n-gpu-layers-draft", "draft model GPU layers", "choice", ["999", "0"],
         "number of layers of the draft model to offload to GPU"),
        ("device-draft", "draft model compute device(s)", "text", None,
         "device(s) for the draft model (e.g. CUDA0 / CUDA1 / none)"),
        # Embeddings & Reranking
        ("embeddings", "enable embeddings mode", "choice", ["true", "false"],
         "serve this model for /v1/embeddings requests"),
        ("reranking", "enable reranking mode", "choice", ["true", "false"],
         "serve this model for /v1/rerank requests (e.g. BGE/Qwen rerankers)"),
        ("pooling", "embeddings pooling type", "choice", ["none", "mean", "cls", "last", "rank"],
         "pooling strategy for embedding/reranking models"),
    ]
    existing_exp_keys = {item[0] for item in expert}
    expert = [it for it in expert_only if it[0] not in existing_exp_keys] + expert

    # Include any extra keys already present in `current` so they can always be edited or unset in Expert.
    curated_keys = {item[0] for item in basic} | {item[0] for item in advanced} | {item[0] for item in expert}
    for k in sorted(cur):
        if k != "model" and k not in curated_keys:
            expert.append((k, f"--{k} (custom/build)", "expert_raw", None,
                           "Existing INI key (leave empty to unset; use true/false for boolean flags)"))
            curated_keys.add(k)

    # All remaining flags advertised by `llama-server --help` (excluding router/HTTP-daemon-only flags)
    all_help = []
    if flags:
        for fl in sorted(flags):
            k = fl[2:] if fl.startswith("--") else fl
            if not k or k in curated_keys or k in ROUTER_ONLY_FLAGS:
                continue
            all_help.append(k)

    return {"basic": basic, "advanced": advanced, "expert": expert, "all_help": all_help}

def build_settings(meta: dict, flags, n_gpu: int):
    """Compatibility wrapper returning Basic + Advanced settings list."""
    tiers = build_tiered_settings(meta, flags, n_gpu)
    return tiers["basic"] + tiers["advanced"]


# ------------------------------------------------------------------ TUI
def _prompt_path_setting(q, key: str, label: str, kind_name: str, current_val):
    """Interactive picker/paster for mmproj / lora / lora-scaled / mtp file paths."""
    files = _list_typed_ggufs(kind_name)
    val = None
    if files:
        opts = [q.Choice(f"{f.name}   ({type_dir(kind_name).name}/)", value=ini_path(f)) for f in files]
        opts += [
            q.Separator(),
            q.Choice(PASTE_PATH, value="__paste"),
            q.Choice(UNSET, value=UNSET),
        ]
        pick = q.select(label, choices=opts).ask()
        if pick is None:
            return None
        if pick == UNSET:
            return UNSET
        if pick == "__paste":
            val = q.text(f"{label} - paste full path (empty = unset):",
                         default=current_val or "").ask()
        elif key == "lora-scaled":
            scale = q.text("LoRA scale (e.g. 1.0 or 0.8):", default="1.0",
                           validate=lambda t: re.fullmatch(r"-?([0-9]+(\.[0-9]+)?|\.[0-9]+)", (t or "").strip().replace(",", ".")) is not None or "number only, e.g. 0.8").ask()
            if scale is None:
                return None
            val = f"{pick}:{scale.strip().replace(',', '.')}"
        else:
            val = pick
    else:
        val = q.text(f"{label} - paste full path (empty = unset):",
                     default=current_val or "").ask()
    if val is None:
        return None
    normed = normalize(key, val)
    if normed and normed != UNSET:
        # Soft check: warn if pasted file is missing, without blocking user
        check_parts = normed.split(",") if key in ("lora", "lora-scaled") else [normed]
        for part in check_parts:
            p_str = part.strip()
            if key == "lora-scaled":
                m = _SCALE_SUFFIX_RE.match(p_str)
                if m:
                    p_str = m.group(1)
            if p_str and not Path(p_str).expanduser().is_file():
                print(f"  note: file not found at {p_str} (saved anyway)")
    return normed


def _prompt_raw_flag_value(q, key: str, current_present: bool, current_val):
    """Prompt for any Expert/custom flag value. Boolean flags are written as true/false (llama.cpp INI format)."""
    default_txt = "true" if (current_present and current_val is None) else (current_val or "")
    val = q.text(
        f"--{key} value (empty = unset; use 'true'/'false' for boolean flags):",
        default=default_txt,
        validate=lambda t, k=key: True if (t or "").strip() == BARE_FLAG else check(k, t),
    ).ask()
    if val is None:
        return "__cancel", None
    stripped = val.strip()
    if stripped == "":
        return "unset", None
    if stripped == BARE_FLAG:
        return "set", "true"
    return "set", normalize(key, stripped)


def _prompt_setting_edit(q, item, current: dict, meta: dict, base: dict):
    """Edit one setting item in-place inside `current`."""
    key, label, kind, spec, hint = item
    print(f"  {hint}")
    if kind == "path":
        val = _prompt_path_setting(q, key, label, spec, current.get(key))
        if val is None:
            return
        if val in ("", UNSET):
            current.pop(key, None)
        else:
            current[key] = val
        return
    if kind == "expert_raw":
        action, new_val = _prompt_raw_flag_value(q, key, key in current, current.get(key))
        if action == "unset":
            current.pop(key, None)
        elif action == "set":
            current[key] = new_val
        return
    if kind == "choice":
        opts = list(spec) + ([CUSTOM] if key in CUSTOM_OK else []) + [UNSET]
        val = q.select(label, choices=opts).ask()
        if val is None:
            return
        if val == CUSTOM:
            val = q.text(f"{label} - value:", default=current.get(key) or "",
                         validate=lambda t, k=key: check(k, t)).ask()
    else:
        val = q.text(f"{label} (empty = unset):", default=current.get(key) or "",
                     validate=lambda t, k=key: check(k, t)).ask()
    if val is None:
        return

    val = normalize(key, val)
    if val in ("", UNSET):
        current.pop(key, None)
    else:
        if key == "ctx-size" and val.isdigit() and meta.get("ctx_train") and int(val) > meta["ctx_train"]:
            factor = -(-int(val) // int(meta["ctx_train"]))
            print(f"  note: {val} is above the model's trained context ({meta['ctx_train']}). Quality drops "
                  f"beyond it unless the model supports YaRN and you also set rope-scaling=yarn, "
                  f"rope-scale={factor}, yarn-orig-ctx={meta['ctx_train']}")
        current[key] = val
    if key in ("cache-type-k", "cache-type-v", "flash-attn", "kv-offload"):
        for w in kv_warnings(current, base):
            print(f"  ! {w}")


def _tui_style(q):
    """Build a prompt_toolkit Style for questionary menus:
    - Green bold separators to clearly separate sections
    - Orange bold headers/questions/actions to isolate them from regular flag rows
    - Cyan highlight/pointer for active cursor tracking"""
    if os.environ.get("NO_COLOR") or not getattr(sys.stdout, "isatty", lambda: False)():
        return None
    style_cls = getattr(q, "Style", None)
    if style_cls is None:
        try:
            from prompt_toolkit.styles import Style as style_cls
        except ImportError:
            return None
    try:
        return style_cls([
            ("qmark", "fg:#4ade80 bold"),
            ("question", "fg:#ff9f1c bold"),
            ("answer", "fg:#ff9f1c bold"),
            ("pointer", "fg:#38bdf8 bold"),
            ("highlighted", "fg:#38bdf8 bold"),
            ("selected", "fg:#4ade80 bold"),
            ("separator", "fg:#4ade80 bold"),
            ("instruction", "fg:ansibrightblack"),
            ("action", "fg:#ff9f1c bold"),
        ])
    except Exception:  # noqa: BLE001
        return None


def _action_choice(q, label: str, value: str, use_color: bool):
    """Create an action menu Choice styled in orange so it stands out from regular flag text."""
    if use_color:
        return q.Choice(title=[("class:action", label)], value=value)
    return q.Choice(label, value=value)


def _tui_print(q, text: str, style_str: str = "") -> None:
    """Print colored text via questionary.print when on a TTY, falling back safely to plain print."""
    if style_str and getattr(sys.stdout, "isatty", lambda: False)() and not os.environ.get("NO_COLOR") and hasattr(q, "print"):
        try:
            q.print(text, style=style_str)
            return
        except Exception:  # noqa: BLE001
            pass
    print(text)


def _browse_help_flags(q, all_help: list, current: dict, style=None):
    """Let the user filter and pick any flag reported by `llama-server --help`."""
    pool = list(all_help)
    if len(pool) > 25:
        flt = q.text(f"Filter {len(pool)} build flags (e.g. dry, rope, moe, cache; empty = show all):").ask()
        if flt is None:
            return None
        flt = flt.strip().lower().lstrip("-")
        if flt:
            pool = [k for k in pool if flt in k.lower()]
            if not pool:
                print(f"  No build flag matches '{flt}'.")
                return None
    use_color = style is not None
    sel_kw = {"style": style} if use_color else {}
    opts = [q.Choice(f"--{k}", value=k) for k in pool] + [
        q.Separator("--- Navigation ---"),
        _action_choice(q, "<< Back", "__back", use_color),
    ]
    picked = q.select(f"Select a build flag ({len(pool)}):", choices=opts, **sel_kw).ask()
    if picked in (None, "__back"):
        return None
    action, new_val = _prompt_raw_flag_value(q, picked, picked in current, current.get(picked))
    if action == "unset":
        current.pop(picked, None)
    elif action == "set":
        current[picked] = new_val
    return picked


def _term_width() -> int:
    try:
        return max(76, shutil.get_terminal_size((100, 24)).columns)
    except Exception:  # noqa: BLE001
        return 100


def _trunc(text: str, width: int) -> str:
    if width <= 3:
        return text[:max(0, width)]
    return text if len(text) <= width else text[:width - 3] + "..."


def _format_setting_row(key: str, label: str, val_str: str, is_supported: bool = True, show_flag_col: bool = True) -> str:
    """Format a setting choice into clean aligned visual columns adapted to terminal width."""
    tw = _term_width()
    badge = "" if is_supported else "  [not in --help]"
    if not show_flag_col:
        lbl_w = max(32, min(50, tw - 28))
        return f"{_trunc(label, lbl_w):<{lbl_w}}  {val_str}{badge}"
    key_w = 22
    lbl_w = max(22, min(36, tw - key_w - 30))
    return f"{_trunc(key, key_w):<{key_w}}  {_trunc(label, lbl_w):<{lbl_w}}  {val_str}{badge}"


def _print_two_col_summary(q, current: dict, base: dict, is_global: bool) -> None:
    """Print a compact 2-column summary of all currently configured (non-default) settings."""
    entries = [(k, fmt(v)) for k, v in current.items() if k != "model"]
    if not entries:
        return
    tw = _term_width()
    col_w = max(34, min(52, (tw - 6) // 2))
    _tui_print(q, f"  --- Active overrides ({len(entries)}) ---", "fg:#4ade80 bold")
    if tw < 80 or len(entries) == 1:
        for k, v in entries:
            _tui_print(q, f"    {k:<22} = {_trunc(v, tw - 30)}", "fg:#ff9f1c")
    else:
        mid = (len(entries) + 1) // 2
        left = entries[:mid]
        right = entries[mid:]
        for i in range(mid):
            lk, lv = left[i]
            l_cell = _trunc(f"{lk} = {lv}", col_w)
            if i < len(right):
                rk, rv = right[i]
                r_cell = _trunc(f"{rk} = {rv}", col_w)
                _tui_print(q, f"    {l_cell:<{col_w}} | {r_cell}", "fg:#ff9f1c")
            else:
                _tui_print(q, f"    {l_cell}", "fg:#ff9f1c")
    if not is_global and base:
        inh = [f"{k}={fmt(v)}" for k, v in base.items() if k not in current]
        if inh:
            _tui_print(q, "  Inherited from [*]: " + _trunc("  ".join(inh), max(40, tw - 24)), "fg:ansibrightblack")
    print()


def _group_items_by_category(items: list) -> list:
    """Group setting tuples by CATEGORY_ORDER -> [(category_name, [items...]), ...]."""
    buckets = {cat: [] for cat in CATEGORY_ORDER}
    for item in items:
        cat = setting_category(item[0])
        buckets.setdefault(cat, []).append(item)
    return [(cat, lst) for cat, lst in buckets.items() if lst]


def _filter_all_flags(q, all_items: list, current: dict, meta: dict, base: dict, show_fn, flags, style=None):
    """Filter across ALL flags (Basic + Advanced + Expert + --help) and edit the chosen one."""
    flt = q.text(f"Filter {len(all_items)} flags (e.g. load, lazy, tensor, device, moe, dry):").ask()
    if flt is None:
        return None
    flt = flt.strip().lower().lstrip("-")
    matches = [
        item for item in all_items
        if not flt
        or flt in item[0].lower()
        or flt in item[1].lower()
        or flt in setting_category(item[0]).lower()
    ]
    if not matches:
        print(f"  No flag matches '{flt}'.")
        return None
    use_color = style is not None
    sel_kw = {"style": style} if use_color else {}
    opts = [
        q.Choice(
            _format_setting_row(key, label, show_fn(key), is_supported=flag_supported(flags, key)),
            value=key,
        )
        for key, label, *_ in matches
    ]
    opts += [
        q.Separator("--- Navigation ---"),
        _action_choice(q, "<< Back", "__back", use_color),
    ]
    picked = q.select(f"Matching flags ({len(matches)}):", choices=opts, **sel_kw).ask()
    if picked in (None, "__back"):
        return None
    item = next(x for x in matches if x[0] == picked)
    _prompt_setting_edit(q, item, current, meta, base)
    return picked


def _edit_only_set_flags(q, all_items: list, current: dict, meta: dict, base: dict, show_fn, flags, style=None):
    """Quick view showing only flags currently set on this section (easy review/unset)."""
    set_items = [it for it in all_items if it[0] in current]
    if not set_items:
        print("  No custom flags are currently set on this section.")
        return None
    use_color = style is not None
    sel_kw = {"style": style} if use_color else {}
    opts = [
        q.Choice(
            _format_setting_row(key, label, show_fn(key), is_supported=flag_supported(flags, key)),
            value=key,
        )
        for key, label, *_ in set_items
    ]
    opts += [
        q.Separator("--- Navigation ---"),
        _action_choice(q, "<< Back", "__back", use_color),
    ]
    picked = q.select(f"Currently set flags ({len(set_items)}):", choices=opts, **sel_kw).ask()
    if picked in (None, "__back"):
        return None
    item = next(x for x in set_items if x[0] == picked)
    _prompt_setting_edit(q, item, current, meta, base)
    return picked


def _add_custom_flag(q, current: dict):
    """Allow adding any arbitrary INI flag (including fork-specific flags not in --help)."""
    raw_k = q.text("Flag name (without --, empty = cancel):", validate=check_flag_name).ask()
    if raw_k is None:
        return None
    key = normalize_flag_name(raw_k)
    if not key:
        return None
    action, new_val = _prompt_raw_flag_value(q, key, key in current, current.get(key))
    if action == "unset":
        current.pop(key, None)
    elif action == "set":
        current[key] = new_val
    return key


def edit_section(cp, name: str, meta: dict) -> bool:
    """Interactive 3-tier editor (Basic -> Advanced -> Expert).
    - Basic   : clean daily-driver list.
    - Advanced: grouped by category with aligned flag/description/value columns + quick filter.
    - Expert  : ALL flags open (switchable between Category Hub and Flat All-Flags view) + [not in --help] badges.
    - Visuals : green section separators, orange model summary & action items for instant scanability.
    True = the section in `cp` was changed (caller saves the INI)."""
    q = require_questionary()
    style = _tui_style(q)
    use_color = style is not None
    sel_kw = {"style": style} if use_color else {}

    flags = server_flags()
    n_gpu, vram = gpu_info()
    is_global = name == "*"
    base = {} if is_global else cp["*"]  # what the model inherits when it sets nothing itself
    if name in cp:
        original = dict(cp[name])
    else:
        original = {"model": ini_path(meta["path"]), **meta.get("gguf_defaults", {})}
    current = dict(original)

    print()
    if is_global:
        _tui_print(q, "  --- [*] Global Hardware Defaults ---", "fg:#4ade80 bold")
        _tui_print(q, "  Applies to every model that does not override a setting itself.", "fg:#ff9f1c")
        _tui_print(q, "  tip: keep ctx-size and sampling OUT of here; they come per model from its GGUF", "fg:#ff9f1c")
        if "ctx-size" in current:
            _tui_print(q, f"  ! ctx-size = {current['ctx-size']} here is forced on every model without its own value", "fg:ansiyellow bold")
    else:
        _tui_print(q, f"  === {name} ===", "fg:#ff9f1c bold")
        _tui_print(
            q,
            f"  arch={meta['arch']}  size={meta['size_gb']} GB  layers={meta['blocks']}  "
            f"experts={meta['experts'] or '-'}  max ctx={meta['ctx_train']}",
            "fg:#ff9f1c",
        )
        if meta.get("gguf_defaults"):
            _tui_print(q, "  from GGUF: " + "  ".join(f"{k}={v}" for k, v in meta["gguf_defaults"].items()), "fg:#ff9f1c")
    if vram:
        _tui_print(q, f"  VRAM total: {vram} GB across {n_gpu} GPU(s)", "fg:#ff9f1c")
        if not is_global:
            left = max(0.0, round(vram - meta["size_gb"] - 0.8, 1))
            _tui_print(
                q,
                f"  rough VRAM left for KV cache + buffers: ~{left} GB (weights + ~0.8 GB runtime overhead; "
                "check with nvidia-smi)",
                "fg:#ff9f1c",
            )
        if not is_global and meta["size_gb"] > vram * 0.85:
            _tui_print(q, "  ! weights are close to or above VRAM: expect to need CPU offload (n-gpu-layers / n-cpu-moe)", "fg:ansiyellow bold")
    if not is_global and meta.get("blocks") and int(meta["blocks"]) >= 99:
        eff_ngl = current.get("n-gpu-layers") or base.get("n-gpu-layers")
        if eff_ngl == "99":
            _tui_print(
                q,
                f"  ! n-gpu-layers is 99, which is below this model's {meta['blocks']} layers "
                "(some layers stay on CPU; use 999 for all layers)",
                "fg:ansiyellow bold",
            )
    if flags is None:
        _tui_print(q, "  ! could not read llama-server --help: showing all settings", "fg:ansiyellow bold")
    print()
    _print_two_col_summary(q, current, base, is_global)

    def show(key):
        if key in current:
            return fmt(current[key])
        return f"(default: {fmt(base[key])})" if key in base else "(default)"

    target = "the global section" if is_global else "this model"
    tier = "basic"              # "basic" | "advanced" | "expert"
    expert_view = "categories"  # "categories" (recommended hub) | "flat" (all flags open together)
    active_cat = None           # when inside a category from Expert Hub
    last_by_tier = {"basic": None, "advanced": None, "expert": None}

    while True:
        tiers = build_tiered_settings(meta, flags, n_gpu, current=current, is_global=is_global)
        help_items = [
            (k, f"build flag (--{k})", "expert_raw", None,
             "Build flag from llama-server --help (leave empty to unset; use true/false for boolean flags)")
            for k in tiers["all_help"]
        ]
        # Unified Expert pool: Basic + Advanced + Expert overrides + ALL --help flags
        all_expert_items = []
        seen_keys = set()
        for grp in (tiers["basic"], tiers["advanced"], tiers["expert"], help_items):
            for it in grp:
                if it[0] not in seen_keys:
                    seen_keys.add(it[0])
                    all_expert_items.append(it)

        adv_set = sum(1 for item in tiers["advanced"] if item[0] in current)
        total_set = sum(1 for k in current if k != "model")

        if tier == "basic":
            items = tiers["basic"]
            choices = [q.Separator(f"--- Basic ({len(items)}) ---")]
            choices += [
                q.Choice(_format_setting_row(key, label, show(key), show_flag_col=True), value=key)
                for key, label, *_ in items
            ]
            choices.append(q.Separator("--- Actions ---"))
            choices.append(_action_choice(q, "SAVE and exit", "__save", use_color))
            adv_note = f"  ({adv_set} set)" if adv_set else ""
            choices.append(_action_choice(q, f"Advanced >>{adv_note}", "__to_advanced", use_color))
            choices.append(_action_choice(
                q, f"Expert (All {len(all_expert_items)} flags) >>  ({total_set} set)", "__to_expert", use_color
            ))
            choices.append(_action_choice(q, "cancel (discard changes)", "__cancel", use_color))
            prompt_title = f"[Basic] Settings for {target} ({len(items)}):"

        elif tier == "advanced":
            items = tiers["advanced"]
            choices = [
                q.Separator("--- Actions ---"),
                _action_choice(q, "SAVE and exit", "__save", use_color),
                _action_choice(q, f"Filter / search ({len(items)} Advanced flags)...", "__filter_adv", use_color),
                _action_choice(q, f"Show only set flags ({total_set} set)", "__only_set", use_color),
                _action_choice(q, f"Expert (All {len(all_expert_items)} flags) >>", "__to_expert", use_color),
                _action_choice(q, "<< Back to Basic", "__to_basic", use_color),
                _action_choice(q, "cancel (discard changes)", "__cancel", use_color),
            ]
            for cat_name, cat_items in _group_items_by_category(items):
                cat_set = sum(1 for it in cat_items if it[0] in current)
                cat_note = f", {cat_set} set" if cat_set else ""
                choices.append(q.Separator(f"--- {cat_name} ({len(cat_items)}{cat_note}) ---"))
                for key, label, *_ in cat_items:
                    choices.append(q.Choice(
                        _format_setting_row(key, label, show(key), is_supported=flag_supported(flags, key)),
                        value=key,
                    ))
            prompt_title = f"[Advanced] Settings for {target} ({len(items)}):"

        else:  # tier == "expert"
            grouped_all = _group_items_by_category(all_expert_items)
            if expert_view == "categories" and active_cat is None:
                items = all_expert_items
                choices = [
                    q.Separator("--- Actions ---"),
                    _action_choice(q, "SAVE and exit", "__save", use_color),
                    _action_choice(q, f"Filter / search ALL {len(all_expert_items)} flags...", "__filter_all", use_color),
                    _action_choice(q, f"Show only set flags ({total_set} set)  [2-col summary]", "__only_set", use_color),
                    _action_choice(q, f"Open ALL {len(all_expert_items)} flags in one flat list >>", "__exp_flat", use_color),
                    _action_choice(q, "+ Add custom flag (key = value)...", "__add_custom", use_color),
                    _action_choice(q, "<< Back to Basic", "__to_basic", use_color),
                    _action_choice(q, "<< Back to Advanced", "__to_advanced", use_color),
                    _action_choice(q, "cancel (discard changes)", "__cancel", use_color),
                    q.Separator("--- Expert Categories (pick a group) ---"),
                ]
                for cat_name, cat_items in grouped_all:
                    cat_set = sum(1 for it in cat_items if it[0] in current)
                    unsup = sum(1 for it in cat_items if not flag_supported(flags, it[0]))
                    set_s = f"{cat_set} set / " if cat_set else ""
                    unsup_s = f"  ({unsup} not in --help)" if unsup else ""
                    choices.append(q.Choice(
                        f"{cat_name:<28}  [{set_s}{len(cat_items)} flags]{unsup_s}",
                        value=f"__cat:{cat_name}",
                    ))
                prompt_title = f"[Expert - Categories] All {len(all_expert_items)} flags for {target}:"

            elif expert_view == "categories" and active_cat is not None:
                cat_map = dict(grouped_all)
                items = cat_map.get(active_cat, [])
                choices = [
                    q.Separator("--- Actions ---"),
                    _action_choice(q, "<< Back to Expert Categories", "__exp_hub", use_color),
                    _action_choice(q, "SAVE and exit", "__save", use_color),
                    _action_choice(q, f"Filter / search ALL {len(all_expert_items)} flags...", "__filter_all", use_color),
                    _action_choice(q, "+ Add custom flag (key = value)...", "__add_custom", use_color),
                    q.Separator(f"--- {active_cat} ({len(items)}) ---"),
                ]
                for key, label, *_ in items:
                    choices.append(q.Choice(
                        _format_setting_row(key, label, show(key), is_supported=flag_supported(flags, key)),
                        value=key,
                    ))
                prompt_title = f"[Expert > {active_cat}] Settings for {target} ({len(items)}):"

            else:  # expert_view == "flat"
                items = all_expert_items
                choices = [
                    q.Separator("--- Actions ---"),
                    _action_choice(q, "SAVE and exit", "__save", use_color),
                    _action_choice(q, f"Filter / search ALL {len(items)} flags...", "__filter_all", use_color),
                    _action_choice(q, f"Show only set flags ({total_set} set)", "__only_set", use_color),
                    _action_choice(q, "Switch to Category view (easier browsing)", "__exp_hub", use_color),
                    _action_choice(q, "+ Add custom flag (key = value)...", "__add_custom", use_color),
                    _action_choice(q, "<< Back to Basic", "__to_basic", use_color),
                    _action_choice(q, "<< Back to Advanced", "__to_advanced", use_color),
                    _action_choice(q, "cancel (discard changes)", "__cancel", use_color),
                ]
                for cat_name, cat_items in grouped_all:
                    cat_set = sum(1 for it in cat_items if it[0] in current)
                    cat_note = f", {cat_set} set" if cat_set else ""
                    choices.append(q.Separator(f"--- {cat_name} ({len(cat_items)}{cat_note}) ---"))
                    for key, label, *_ in cat_items:
                        choices.append(q.Choice(
                            _format_setting_row(key, label, show(key), is_supported=flag_supported(flags, key)),
                            value=key,
                        ))
                prompt_title = f"[Expert - ALL Flags] Settings for {target} ({len(items)}):"

        valid_values = {
            c.value for c in choices
            if hasattr(c, "value") and not isinstance(c, q.Separator)
        }
        default_pick = last_by_tier[tier] if last_by_tier[tier] in valid_values else None
        pick = q.select(prompt_title, choices=choices, default=default_pick, **sel_kw).ask()

        if pick in (None, "__cancel"):  # None = Ctrl+C
            if current != original and q.confirm("Discard your changes?", default=False).ask() is False:
                continue  # None (a second Ctrl+C) counts as "yes, discard"
            return False
        if pick == "__save":
            if current == original:
                print("  No changes.")
                return False
            warns = kv_warnings(current, base)
            if warns:
                for w in warns:
                    print(f"  ! {w}")
                if not q.confirm("Save anyway?", default=False).ask():
                    continue
            break
        if pick == "__to_basic":
            tier = "basic"
            active_cat = None
            continue
        if pick == "__to_advanced":
            tier = "advanced"
            active_cat = None
            continue
        if pick == "__to_expert":
            tier = "expert"
            active_cat = None
            continue
        if pick == "__exp_hub":
            tier = "expert"
            expert_view = "categories"
            active_cat = None
            continue
        if pick == "__exp_flat":
            tier = "expert"
            expert_view = "flat"
            active_cat = None
            continue
        if isinstance(pick, str) and pick.startswith("__cat:"):
            active_cat = pick[len("__cat:"):]
            last_by_tier["expert"] = None
            continue
        if pick == "__filter_adv":
            added_k = _filter_all_flags(q, tiers["advanced"], current, meta, base, show, flags, style=style)
            if added_k:
                last_by_tier["advanced"] = added_k
            continue
        if pick == "__filter_all":
            added_k = _filter_all_flags(q, all_expert_items, current, meta, base, show, flags, style=style)
            if added_k:
                last_by_tier["expert"] = added_k
            continue
        if pick == "__only_set":
            _print_two_col_summary(q, current, base, is_global)
            added_k = _edit_only_set_flags(q, all_expert_items, current, meta, base, show, flags, style=style)
            if added_k:
                last_by_tier[tier] = added_k
            continue
        if pick == "__browse_help":
            added_k = _browse_help_flags(q, tiers["all_help"], current, style=style)
            if added_k:
                last_by_tier["expert"] = added_k
            continue
        if pick == "__add_custom":
            added_k = _add_custom_flag(q, current)
            if added_k:
                last_by_tier["expert"] = added_k
            continue

        last_by_tier[tier] = pick
        item = next(x for x in items if x[0] == pick)
        _prompt_setting_edit(q, item, current, meta, base)

    if name not in cp:
        cp.add_section(name)
    cp[name].clear()
    if "model" in current:  # never invent a 'model' key (hf-repo sections and [*] have none)
        cp[name]["model"] = current["model"]
    for k, v in current.items():
        if k != "model":
            cp[name][k] = v
    return True

# ------------------------------------------------------------- download
def normalize_url(u: str) -> str:
    """Forgiving links: quotes, missing https://, and the /blob/ page link -> /resolve/ file link."""
    u = u.strip().strip("\"'")
    if re.match(r"^(hf\.co|huggingface\.co)/", u):
        u = "https://" + u
    return re.sub(r"^(https?://(?:www\.)?(?:huggingface\.co|hf\.co)/[^/]+/[^/]+)/blob/", r"\1/resolve/", u)


def _hf_auth_args(url: str) -> list:
    """Add Hugging Face Authorization header when HF_TOKEN is set and URL points to HF."""
    host = (urlparse(url).hostname or "").lower()
    if host not in ("huggingface.co", "www.huggingface.co", "hf.co", "www.hf.co"):
        return []
    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    return ["-H", f"Authorization: Bearer {tok}"] if tok else []


def remote_size(url: str):
    """Size in bytes of the final file behind `url` (after redirects), or None if the server won't say."""
    try:
        p = subprocess.run(["curl", "-sIL", "--max-time", "30", *_hf_auth_args(url), url],
                           capture_output=True, text=True, timeout=45)
    except (OSError, subprocess.SubprocessError):
        return None
    blocks = [b for b in re.split(r"\r?\n\r?\n", p.stdout.strip()) if b.strip()]
    if not blocks:
        return None
    last = blocks[-1]  # the response of the last hop in the redirect chain
    if not re.match(r"HTTP/\S+\s+200\b", last):
        return None
    m = re.search(r"(?im)^content-length:\s*(\d+)\s*$", last)
    return int(m.group(1)) if m else None


def url_filename(url: str) -> str:
    """The .gguf file name a link points to (anything else is refused)."""
    if not re.match(r"^https?://", url):
        die(f"Not an existing file and not a http(s) link: {url}")
    name = Path(unquote(urlparse(url).path)).name
    if not name.lower().endswith(".gguf"):
        die("The link does not point to a .gguf file.\n"
            "On the Hugging Face model page open Files, click the file and copy its link.")
    return name


# ---------------------------------------------------- what kind of .gguf is it?
# Extension and header are identical for all of them (an MTP file looks exactly like a model),
# so the user says what it is; the file name only suggests the default answer.
def guess_kind(name: str) -> str:
    n = name.lower()
    if "mmproj" in n:
        return "mmproj"
    if re.search(r"(^|[^a-z0-9])mtp([^a-z0-9]|$)", n):
        return "mtp"
    if re.search(r"(^|[^a-z0-9])lora([^a-z0-9]|$)", n):
        return "lora"
    return "model"


def type_dir(kind: str) -> Path:
    return MODELS_DIR if kind == "model" else ROOT / TYPE_DIRS[kind]


def folder_kind(path: Path):
    """The kind of the typed folder (models/, mmproj/, ...) this file already sits in, else None."""
    parent = Path(os.path.realpath(path)).parent
    for kind in TYPE_DIRS:
        if same_file(parent, type_dir(kind)):
            return kind
    return None


def ask_kind(name: str, allow_skip=False):
    """Ask what a file is. -> kind, "skip" (only with allow_skip) or None when cancelled."""
    labels = {f"{label}   ->  {d}/": kind for kind, d, label in KINDS}
    skip = "skip (leave it where it is)"
    if allow_skip:
        labels[skip] = "skip"
    default = next(lbl for lbl, k in labels.items() if k == guess_kind(name))
    sel = UI.select(f"What is  {name}  ?", list(labels), default=default)
    return labels[sel] if sel else None


def kind_or_ask(name: str, forced=None) -> str:
    if forced:
        return forced
    if not UI.interactive():
        die(f"Cannot ask what {name} is without a terminal. Say it: --type model|mmproj|mtp|lora")
    kind = ask_kind(name)
    if kind is None:
        sys.exit(0)
    return kind


def loose_ggufs():
    """.gguf files lying directly in the main folder (the old flat layout)."""
    if not ROOT.is_dir():
        return []
    return sorted(p for p in ROOT.iterdir() if p.is_file() and p.suffix.lower() == ".gguf")


def move_into(path: Path, kind: str) -> Path:
    """Move a file into the folder of its kind. Raises OSError on failure."""
    d = type_dir(kind)
    d.mkdir(parents=True, exist_ok=True)
    dest = d / path.name
    if dest.exists():
        raise FileExistsError(f"{dest} already exists")
    shutil.move(str(path), str(dest))
    return dest


def download(url: str, dest_dir: Path) -> Path:
    """Download to name.gguf.part and rename only when complete and valid,
    so the server never sees a half-downloaded file."""
    name = url_filename(url)
    if shutil.which("curl") is None:
        die("curl is required for downloads but was not found in PATH.")
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / name
    part = dest.with_name(dest.name + ".part")

    if dest.exists():
        act = UI.select(f"{name} already exists:", ["use existing file (skip download)",
                                                    "delete and download again"])
        if act is None or act.startswith("use"):
            return dest
        dest.unlink()

    total = remote_size(url)  # None = the server did not tell us
    have = part.stat().st_size if part.exists() else 0
    if total and have > total:
        print("The partial file is larger than the remote file; starting over.")
        part.unlink()
        have = 0

    if total and have == total:
        print("The partial file is already complete; skipping the transfer.")
    else:
        if total:
            needed = max(0, total - have) + 100 * 1024 * 1024  # +100 MB safety margin
            try:
                free_bytes = shutil.disk_usage(dest_dir).free
                if free_bytes < needed:
                    die(f"Not enough free disk space in {dest_dir}: need ~{human(total - have)} "
                        f"(+100 MB margin), only {human(free_bytes)} free.")
            except OSError:
                pass
        print("Downloading. If it is interrupted, run the same command again and it resumes.")
        print(part)
        curl_cmd = [
            "curl", "-L", "-C", "-", "--fail", "--retry", "3", "--retry-delay", "5",
            "--progress-bar", *_hf_auth_args(url), "-o", str(part), url,
        ]
        r = subprocess.run(curl_cmd)
        # code 33 = "cannot resume". With a known size it is a real failure (the server refused the
        # range request); without one we cannot tell, so it is accepted and checked below.
        if r.returncode != 0 and not (r.returncode == 33 and total is None):
            hint = (f"\nThe server does not support resuming: delete {part} and run again."
                    if r.returncode == 33 else "\nThe partial file was kept; run the same command to resume.")
            if r.returncode == 22 and not _hf_auth_args(url):
                hint += "\nIf this is a gated Hugging Face model, set the HF_TOKEN environment variable."
            die(f"Download failed (curl code {r.returncode}).{hint}")

    size = part.stat().st_size if part.exists() else 0
    if total and size != total:
        die(f"Download incomplete: {size} of {total} bytes. The partial file was kept; "
            "run the same command to resume.")
    if not has_gguf_magic(part):
        part.unlink(missing_ok=True)
        die("The downloaded file is not a valid GGUF (probably a wrong link or an error page). It was deleted.")
    if total is None:
        print("Note: the remote size is unknown, so completeness could not be verified.")
    part.rename(dest)
    print("\nDownload finished. For a full integrity check run:")
    if IS_WIN:
        print(f'certutil -hashfile "{dest}" SHA256')
    else:
        print(f'sha256sum "{dest}"')
    return dest


# -------------------------------------------------------------- commands
def warn_missing_shards(path: Path) -> None:
    missing = missing_shards(path)
    if missing:
        print(f"warning: {path.name} is a split model and {len(missing)} shard(s) are missing "
              f"(the server will not load it until they are all in {path.parent}):")
        for p in missing:
            print(f"  {p.name}")


def cmd_sync(quiet=False) -> int:
    cp = load_ini()
    rebased = rebase_ini_paths(cp, quiet=quiet)
    added = 0
    flags = None
    flags_loaded = False
    if not MODELS_DIR.is_dir():
        if not quiet:
            print(f"Models directory not found yet: {MODELS_DIR}  (created by the first model you add)")
    else:
        for f in sorted(p for p in MODELS_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".gguf"):
            kind = guess_kind(f.name)
            if kind != "model":
                if not quiet:
                    print(f"Skipping {f.name} (looks like {kind}, belongs in {TYPE_DIRS[kind]}/)")
                continue
            if not has_gguf_magic(f):
                if not quiet:
                    print(f"Skipping a file that is not a valid GGUF: {f.name}")
                continue
            info = shard_info(f)
            if info and info[0] != 1:
                continue  # part of a split model: only the first shard is registered
            if section_for(cp, f) is None:
                if not flags_loaded:
                    flags = server_flags()
                    flags_loaded = True
                name = unique_name(cp, f)
                defaults = gguf_defaults(read_meta(f), flags)
                cp[name] = {"model": ini_path(f), **defaults}
                added += 1
                if not quiet:
                    print(f"Added: {name}")
                    if defaults:
                        print("   " + "  ".join(f"{k}={v}" for k, v in defaults.items()))
                    warn_missing_shards(f)
    if not quiet:
        loose = loose_ggufs()
        if loose:
            print(f"{len(loose)} .gguf file(s) lie loose in {ROOT} and are ignored here (only {MODELS_DIR.name}/ "
                  "is scanned).\nSort them into their folders with:  llm-add --organize")
        for s in model_sections(cp):
            p = model_path(cp, s)
            if p is not None and not p.exists():
                print(f"The file of [{s}] was not found:")
                print(f"  {p}")
    if added or rebased or cp.fresh_global:  # no pointless rewrite (it would strip your comments)
        save_ini(cp)
    if not quiet:
        extra = f", {len(rebased)} path(s) rebased" if rebased else ""
        print(f"Done: {added} model(s) added{extra}.")
    return added


def _move_local_into_kind(path: Path, kind: str, forced: bool) -> Path:
    """Offer to move a local file (and any sibling shards for split models) into its typed folder."""
    dest_dir = type_dir(kind)
    dest_file = dest_dir / path.name
    siblings = [p for p in shard_paths(path) if p.exists()] if kind == "model" else [path]
    desc = f"{path.name} (+{len(siblings) - 1} shard(s))" if len(siblings) > 1 else path.name

    if dest_file.exists():
        if not UI.interactive():
            die(f"{dest_file} already exists.")
        act = UI.select(
            f"{path.name} already exists in {dest_dir.name}/:",
            [f"use existing file in {dest_dir.name}/", "keep and use external path as-is", "cancel"],
        )
        if act is None or act == "cancel":
            print("Cancelled.")
            sys.exit(0)
        return dest_file if act.startswith("use existing") else path

    should_move = False
    if UI.interactive():
        # Always confirm for models (portable default = Yes); for --type mmproj/mtp/lora move directly if forced
        should_move = (forced and kind != "model") or UI.confirm(f"Move {desc} into {dest_dir} ?", default=True)
    elif forced:
        should_move = True

    if not should_move:
        return path

    moved_target = path
    for f in siblings:
        try:
            new_p = move_into(f, kind)
        except OSError as e:
            die(f"Could not move {f.name} into {dest_dir}: {e}")
        if same_file(f, path):
            moved_target = new_p
    if len(siblings) > 1:
        print(f"Moved {len(siblings)} shard file(s) into {dest_dir}")
    else:
        print(f"Moved into {dest_dir}")
    return moved_target


def cmd_add(arg: str, kind=None):
    arg = arg.strip()
    is_url = bool(re.match(r"^\w+://", arg) or re.match(r"^(hf\.co|huggingface\.co)/", arg))
    if is_url:
        url = normalize_url(arg)
        kind = kind_or_ask(url_filename(url), kind)  # the question comes first: it decides the folder
        path = download(url, type_dir(kind))
        if not has_gguf_magic(path):
            die(f"Not a valid GGUF file: {path}")
    else:
        # a local file (full/relative path, or a bare name inside the models dir) -> no download
        local = Path(arg).expanduser()
        if local.is_file():
            path = Path(os.path.abspath(local))  # absolute, but symlinks kept as the user wrote them
        elif (MODELS_DIR / arg).is_file():
            path = MODELS_DIR / arg
        else:
            die(f"Not an existing file and not a link: {arg}")
        if not has_gguf_magic(path):
            die(f"Not a valid GGUF file: {path}")
        inside, forced = folder_kind(path), kind is not None
        if kind is None and inside is None and guess_kind(path.name) != "model":
            kind = kind_or_ask(path.name)   # the name says it is probably not a model
        kind = kind or inside or "model"
        if inside != kind:
            path = _move_local_into_kind(path, kind, forced=forced)
    if kind != "model":
        label = next(lbl for k, _, lbl in KINDS if k == kind)
        print(f"\nSaved as {label}:\n  {path}\nTo attach it to a model:  llm-add --edit  ->  Advanced >>")
        return

    info = shard_info(path)
    if info and info[0] != 1:
        print(f"{path.name} is shard {info[0]} of {info[1]} of a split model. Only the first shard "
              "(-00001-of-...) is registered:")
        print("download/place all shards, then run  llm-add --sync  (or llm-add on the 00001 file).")
        return
    warn_missing_shards(path)

    cp = load_ini()
    rebased = rebase_ini_paths(cp, quiet=False)
    meta = read_meta(path)
    meta["path"] = path
    meta["gguf_defaults"] = gguf_defaults(meta, server_flags())
    existing = section_for(cp, path)
    name = existing or unique_name(cp, path)
    if edit_section(cp, name, meta):
        save_ini(cp)
        print("Saved:")
        print(f"  [{name}]  ->  {INI_PATH}")
    elif existing is None:
        cp[name] = {"model": ini_path(path), **meta["gguf_defaults"]}
        save_ini(cp)
        print(f"Registered [{name}] with the GGUF defaults (no custom settings saved).")
    else:
        if rebased:
            save_ini(cp)
        print("No changes made.")
        return
    restart_hint()


def resolve_name(cp, name: str):
    """Forgiving lookup: accepts '.gguf', any letter case, or part of the name.
    No name, no match, or several matches -> pick from a list."""
    names = model_sections(cp)
    if not names:
        die("There are no models in the INI. Run first:  llm-add --sync")
    key = re.sub(r"\.gguf$", "", (name or "").strip(), flags=re.I).lower()
    if key:
        exact = [n for n in names if n.lower() == key]
        if exact:
            return exact[0]
        near = [n for n in names if key in n.lower()]
        if len(near) == 1:
            return near[0]
        if near:
            names = near
        else:
            print(f"No model matches '{name}'. Pick from the list:")
    if not sys.stdin.isatty():
        die("A model name is required (see --list)")
    return require_questionary().select("Choose a model:", choices=names).ask()


def cmd_edit(name: str = ""):
    cp = load_ini()
    name = resolve_name(cp, name)
    if not name:
        return
    rebased = rebase_ini_paths(cp, sections=[name], quiet=False)
    path = model_path(cp, name)
    if path is None:  # e.g. an hf-repo section: editable, but there is no local GGUF to read
        print(f"[{name}] has no 'model' key, so no GGUF metadata is available.")
        meta = empty_meta()
    elif not path.exists():
        die(f"The model file was not found:\n{path}")
    else:
        meta = read_meta(path)
    meta["path"] = path
    if edit_section(cp, name, meta):
        save_ini(cp)
        print("Saved.")
        restart_hint()
    elif rebased:
        save_ini(cp)
        print("Saved rebased path(s).")
        restart_hint()


def cmd_fill(name: str = ""):
    """Fill MISSING keys of existing sections from their GGUF. Never overwrites a value."""
    cp = load_ini()
    flags = server_flags()
    names = model_sections(cp)
    if name:
        one = resolve_name(cp, name)
        if not one:
            return
        names = [one]
    rebased = rebase_ini_paths(cp, sections=names, quiet=False)
    changed = 0
    for n in names:
        p = model_path(cp, n)
        if p is None:
            print(f"Skipping [{n}]: it has no 'model' key")
            continue
        if not p.exists():
            print(f"Skipping [{n}]: the file was not found")
            continue
        add = {k: v for k, v in gguf_defaults(read_meta(p), flags).items() if k not in cp[n]}
        if add:
            for k, v in add.items():
                cp[n][k] = v
            changed += 1
            print(f"[{n}]\n   + " + "  ".join(f"{k}={v}" for k, v in add.items()))
    if changed or rebased or cp.fresh_global:  # no pointless rewrite (it would strip your comments)
        save_ini(cp)
    extra = f", {len(rebased)} path(s) rebased" if rebased else ""
    print(f"Done: {changed} model(s) updated{extra}. No existing value was overwritten.")
    if changed or rebased:
        restart_hint()


def cmd_organize():
    """One-time cleanup of the old flat layout: loose .gguf files -> models/ mmproj/ mtp/ lora/,
    and the INI follows the moved models."""
    loose = loose_ggufs()
    if not loose:
        print(f"Nothing to organize: no .gguf files lie directly in {ROOT}")
        return
    if not UI.interactive():
        die("--organize asks about every file and needs a terminal.")
    groups = {}  # split models move together
    for p in loose:
        m = SHARD_RE.match(p.name)
        groups.setdefault(m.group("base") if m else p.name, []).append(p)
    plan = []
    for files in groups.values():
        name = files[0].name + (f"  (+{len(files) - 1} more shard file(s))" if len(files) > 1 else "")
        kind = ask_kind(name, allow_skip=True)
        if kind is None:
            print("Cancelled. Nothing was moved.")
            return
        if kind != "skip":
            plan += [(f, kind) for f in files]
    if not plan:
        print("Nothing to move.")
        return
    print()
    for f, kind in plan:
        print(f"  {f.name}  ->  {TYPE_DIRS[kind]}/")
    if not UI.confirm(f"Move {len(plan)} file(s)?", default=True):
        print("Nothing was moved.")
        return

    norm = lambda p: os.path.normcase(os.path.realpath(os.path.expanduser(str(p))))  # noqa: E731
    moved = {}
    for f, kind in plan:
        old = norm(f)
        try:
            moved[old] = move_into(f, kind)
        except OSError as e:
            print(f"Not moved: {f.name} ({e})  (if llama-server is running, use Stop Llama first)")
    updated = []
    if moved and INI_PATH.exists():
        cp = load_ini()
        for s in model_sections(cp):
            m = cp[s].get("model")
            if m and norm(m) in moved:
                cp[s]["model"] = ini_path(moved[norm(m)])
                updated.append(s)
        if updated:
            save_ini(cp)
    print(f"\nMoved {len(moved)} file(s); {len(updated)} INI entr{'y' if len(updated) == 1 else 'ies'} updated.")
    if updated:
        restart_hint()


def cmd_global():
    cp = load_ini()
    if edit_section(cp, "*", empty_meta()):
        save_ini(cp)
        print("Saved.")
        restart_hint()


def _list_data(cp) -> dict:
    models = []
    for s in model_sections(cp):
        p = model_path(cp, s)
        exists = bool(p is not None and p.exists())
        movable = bool(p is not None and not exists and _find_rebased_file(cp[s].get("model", ""), ("model",)) is not None)
        settings = {k: v for k, v in cp[s].items() if k != "model"}
        models.append({
            "name": s,
            "model": cp[s].get("model"),
            "exists": exists,
            "moved": movable,
            "settings": settings,
        })
    return {
        "ok": True,
        "ini_path": str(INI_PATH),
        "global": dict(cp["*"]),
        "models": models,
    }


def cmd_list(as_json: bool = False):
    cp = load_ini()
    if as_json:
        emit_json(_list_data(cp))
        return
    print("[*]")
    for k, v in cp["*"].items():
        print(f"    {k} = {fmt(v)}")
    for s in model_sections(cp):
        p = model_path(cp, s)
        gone = ""
        if p is not None and not p.exists():
            if _find_rebased_file(cp[s].get("model", ""), ("model",)) is not None:
                gone = "   (MOVED -> run: llm-add --sync)"
            else:
                gone = "   (FILE NOT FOUND)"
        extra = {k: v for k, v in cp[s].items() if k != "model"}
        print(f"\n[{s}]{gone}\n    {cp[s].get('model') or '(no model key)'}")
        print("    " + ("  ".join(f"{k}={fmt(v)}" for k, v in extra.items()) if extra else "(defaults)"))


def _resolve_section_target(cp, target: str) -> str:
    """Resolve '*' (or 'global') or a model section name cleanly (supports non-interactive JSON)."""
    t = (target or "").strip()
    if t in ("*", "global"):
        return "*"
    if not t:
        return "*" if not UI.interactive() else (resolve_name(cp, "") or sys.exit(0))
    names = model_sections(cp)
    if not names:
        die("There are no models in the INI. Run first:  llm-add --sync")
    key = re.sub(r"\.gguf$", "", t, flags=re.I).lower()
    exact = [n for n in names if n.lower() == key]
    if exact:
        return exact[0]
    near = [n for n in names if key in n.lower()]
    if len(near) == 1:
        return near[0]
    if near:
        if not UI.interactive() or JSON_MODE:
            die(f"Ambiguous model '{target}': matches {', '.join(near)}")
        return require_questionary().select("Choose a model:", choices=near).ask() or sys.exit(0)
    die(f"No model matches '{target}'. Run --list to see available models.")


def _serialize_tier_items(items: list, current: dict, base: dict, flags=None) -> list:
    out = []
    for key, label, kind, spec, hint in items:
        present = key in current
        val = current.get(key) if present else None
        inh_present = key in base
        inh_val = base.get(key) if inh_present else None
        out.append({
            "key": key,
            "label": label,
            "category": setting_category(key),
            "supported": flag_supported(flags, key),
            "kind": kind,
            "choices": list(spec) if isinstance(spec, (list, tuple)) else None,
            "path_kind": spec if kind == "path" else None,
            "custom_ok": key in CUSTOM_OK,
            "hint": hint,
            "present": present,
            "value": val,
            "inherited_present": inh_present,
            "inherited_value": inh_val,
            "effective": val if present else (inh_val if inh_present else None),
        })
    return out


def cmd_inspect(name: str = "*", as_json: bool = False):
    """Inspect a model section (or '*') with full Basic/Advanced/Expert schema (WinForms GUI backend)."""
    cp = load_ini()
    sec = _resolve_section_target(cp, name or "*")
    is_global = sec == "*"
    if not is_global:
        rebase_ini_paths(cp, sections=[sec], quiet=as_json)
    path = None if is_global else model_path(cp, sec)
    meta = read_meta(path) if (path is not None and path.exists()) else empty_meta()
    meta_out = {
        "arch": meta["arch"],
        "blocks": int(meta["blocks"]) if meta["blocks"] is not None else None,
        "ctx_train": int(meta["ctx_train"]) if meta["ctx_train"] is not None else None,
        "experts": int(meta["experts"] or 0),
        "has_template": bool(meta["template"]),
        "sampling": dict(meta["sampling"] or {}),
        "size_gb": meta["size_gb"],
        "path": str(path) if path is not None else None,
        "exists": bool(path is not None and path.exists()),
    }
    flags = server_flags()
    n_gpu, vram = gpu_info()
    phys, logical = cpu_info()
    base = {} if is_global else dict(cp["*"])
    current = dict(cp[sec])
    tiers = build_tiered_settings(meta, flags, n_gpu, current=current, is_global=is_global)
    typed_files = {
        k: [{"name": f.name, "path": ini_path(f)} for f in _list_typed_ggufs(k)]
        for k in ("mmproj", "lora", "mtp")
    }
    data = {
        "ok": True,
        "section": sec,
        "is_global": is_global,
        "meta": meta_out,
        "hardware": {
            "n_gpu": n_gpu,
            "vram_gb": vram,
            "cpu_physical": phys,
            "cpu_logical": logical,
            "fa_all_quants": fa_all_quants(),
        },
        "current": current,
        "inherited": base,
        "tiers": {
            "basic": _serialize_tier_items(tiers["basic"], current, base, flags=flags),
            "advanced": _serialize_tier_items(tiers["advanced"], current, base, flags=flags),
            "expert": _serialize_tier_items(tiers["expert"], current, base, flags=flags),
            "all_help": tiers["all_help"],
        },
        "warnings": kv_warnings(current, base),
        "typed_files": typed_files,
    }
    if as_json:
        emit_json(data)
        return
    print(f"[{sec}]" + (" (global hardware defaults)" if is_global else f"  ({meta_out['path'] or 'no model key'})"))
    if not is_global:
        print(f"  arch={meta_out['arch']}  size={meta_out['size_gb']} GB  layers={meta_out['blocks']}  "
              f"experts={meta_out['experts'] or '-'}  max ctx={meta_out['ctx_train']}")
    print(f"  hardware: {n_gpu} GPU(s) ({vram} GB VRAM), {phys}c/{logical}t CPU")
    for tname in ("basic", "advanced", "expert"):
        tlist = data["tiers"][tname]
        set_cnt = sum(1 for item in tlist if item["present"])
        print(f"\n  --- {tname.upper()} ({len(tlist)} flags, {set_cnt} set) ---")
        for item in tlist:
            if item["present"]:
                val_s = fmt(item["value"])
            elif item["inherited_present"]:
                val_s = f"(default: {fmt(item['inherited_value'])})"
            else:
                val_s = "(default)"
            print(f"    {item['key']:<24} {val_s}")
    if data["tiers"]["all_help"]:
        print(f"\n  (+{len(data['tiers']['all_help'])} additional build flags from --help)")
    for w in data["warnings"]:
        print(f"  ! {w}")


def cmd_set(args: list, as_json: bool = False):
    """Non-interactive setter: `llm-add --set MODEL|* key=value [key2=value2 ...] [--json]`."""
    if len(args) < 2:
        die("Usage: llm-add --set MODEL|* key=value [key2=value2 ...] [--json]")
    cp = load_ini()
    sec = _resolve_section_target(cp, args[0])
    is_global = sec == "*"
    base = {} if is_global else dict(cp["*"])
    proposed = dict(cp[sec])
    updated, unset_keys, errors = {}, [], []

    for pair in args[1:]:
        if "=" not in pair:
            errors.append(f"Expected key=value, got: {pair!r}")
            continue
        raw_k, raw_v = pair.split("=", 1)
        key = normalize_flag_name(raw_k)
        if not key:
            errors.append(f"Empty flag name in: {pair!r}")
            continue
        k_err = check_flag_name(key)
        if k_err is not True:
            errors.append(f"{key}: {k_err}")
            continue
        val_stripped = raw_v.strip()
        if val_stripped == "":
            proposed.pop(key, None)
            unset_keys.append(key)
        elif val_stripped == BARE_FLAG:
            proposed[key] = "true"
            updated[key] = "true"
        else:
            v_err = check(key, val_stripped)
            if v_err is not True:
                errors.append(f"{key}: {v_err}")
                continue
            norm_v = normalize(key, val_stripped)
            proposed[key] = norm_v
            updated[key] = norm_v

    if errors:
        if as_json:
            emit_json({"ok": False, "section": sec, "errors": errors})
            sys.exit(1)
        die("Validation failed:\n  " + "\n  ".join(errors))

    warns = kv_warnings(proposed, base)
    cp[sec].clear()
    if "model" in proposed:
        cp[sec]["model"] = proposed["model"]
    for k, v in proposed.items():
        if k != "model":
            cp[sec][k] = v
    save_ini(cp)

    res = {
        "ok": True,
        "section": sec,
        "updated": updated,
        "unset": unset_keys,
        "warnings": warns,
        "current": dict(cp[sec]),
    }
    if as_json:
        emit_json(res)
        return
    print(f"Updated [{sec}]:")
    for k, v in updated.items():
        print(f"  {k} = {fmt(v)}")
    for k in unset_keys:
        print(f"  - {k} (unset)")
    for w in warns:
        print(f"  ! {w}")
    restart_hint()


def cmd_unset(args: list, as_json: bool = False):
    """Non-interactive unsetter: `llm-add --unset MODEL|* key [key2 ...] [--json]`."""
    if len(args) < 2:
        die("Usage: llm-add --unset MODEL|* key [key2 ...] [--json]")
    cp = load_ini()
    sec = _resolve_section_target(cp, args[0])
    is_global = sec == "*"
    base = {} if is_global else dict(cp["*"])
    removed, not_found, errors = [], [], []

    for raw_k in args[1:]:
        key = normalize_flag_name(raw_k)
        k_err = check_flag_name(key)
        if not key or k_err is not True:
            errors.append(f"{raw_k}: {k_err if k_err is not True else 'empty flag name'}")
            continue
        if key in cp[sec]:
            del cp[sec][key]
            removed.append(key)
        else:
            not_found.append(key)

    if errors:
        if as_json:
            emit_json({"ok": False, "section": sec, "errors": errors})
            sys.exit(1)
        die("Validation failed:\n  " + "\n  ".join(errors))

    if removed:
        save_ini(cp)
    warns = kv_warnings(dict(cp[sec]), base)
    res = {
        "ok": True,
        "section": sec,
        "removed": removed,
        "not_found": not_found,
        "warnings": warns,
        "current": dict(cp[sec]),
    }
    if as_json:
        emit_json(res)
        return
    if removed:
        print(f"Removed from [{sec}]: {', '.join(removed)}")
        restart_hint()
    else:
        print(f"No matching keys found in [{sec}].")
    if not_found:
        print(f"  (not set: {', '.join(not_found)})")


def _run_diag_cmd(cmd: list, timeout: int = 15) -> dict:
    try:
        r = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=timeout)
        return {
            "ok": r.returncode == 0,
            "rc": r.returncode,
            "stdout": (r.stdout or "").strip(),
            "stderr": (r.stderr or "").strip(),
        }
    except FileNotFoundError:
        return {"ok": False, "rc": None, "stdout": "", "stderr": "not found"}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "rc": None, "stdout": "", "stderr": str(e)}


def _tree_snapshot(base_dir: Path, max_depth: int = 2) -> list:
    """List filenames and sizes (no contents) under `base_dir` for troubleshooting."""
    if not base_dir.is_dir():
        return []
    out = []
    base_parts = len(base_dir.parts)
    for dirpath, dirnames, filenames in os.walk(base_dir):
        depth = len(Path(dirpath).parts) - base_parts
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        if depth >= max_depth:
            dirnames[:] = []
        rel_dir = Path(dirpath).relative_to(base_dir).as_posix()
        for f in sorted(filenames):
            p = Path(dirpath) / f
            try:
                sz = p.stat().st_size
            except OSError:
                sz = None
            out.append({"path": f if rel_dir == "." else f"{rel_dir}/{f}", "size": sz})
    return out


def _mask_key(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 8:
        return "*" * len(key)
    return key[:4] + "..." + key[-4:]


def cmd_api_key(args: list, as_json: bool = False):
    """Manage optional API key in config.json: generate | set KEY | show | clear."""
    action = args[0].lower() if args else ""
    rest = args[1:] if args else []

    if not action:
        if as_json or not UI.interactive():
            action = "show"
        else:
            cur = str(CFG.get("api_key") or "").strip()
            status_lbl = f"currently set ({_mask_key(cur)})" if cur else "not set"
            pick = UI.select(
                f"API key for remote LAN / Tailscale access ({status_lbl}):",
                ["generate a new random key", "enter a custom key", "show current key", "clear (disable key)", "cancel"],
            )
            if not pick or pick == "cancel":
                print("Cancelled.")
                return
            if pick.startswith("generate"):
                action = "generate"
            elif pick.startswith("enter"):
                q = require_questionary()
                entered = q.text("API key (empty = cancel):").ask()
                if not entered or not entered.strip():
                    print("Cancelled.")
                    return
                action, rest = "set", [entered.strip()]
            elif pick.startswith("show"):
                action = "show"
            else:
                action = "clear"

    if action == "show":
        cur = str(CFG.get("api_key") or "").strip()
        if as_json:
            emit_json({"ok": True, "configured": bool(cur), "api_key": cur or None, "masked": _mask_key(cur)})
            return
        if cur:
            print(f"API key : {cur}")
            print(f"key file: {_api_key_file_path()}")
        else:
            print("API key is not set (server accepts requests without an API key).")
            print("To enable:  llm-add --api-key generate")
        return

    if action == "generate":
        new_key = "sk-llama-" + secrets.token_urlsafe(24)
        CFG["api_key"] = new_key
        save_config(CFG)
        kf = _write_api_key_file(new_key)
        if as_json:
            emit_json({"ok": True, "action": "generate", "api_key": new_key, "key_file": str(kf)})
            return
        print(f"Generated and saved new API key:\n  {new_key}")
        print(f"Key file updated: {kf}")
        restart_hint()
        return

    if action == "set":
        key_val = " ".join(rest).strip()
        if not key_val:
            die("Usage: llm-add --api-key set YOUR_SECRET_KEY")
        if any(c in key_val for c in "\r\n"):
            die("API key cannot contain newline characters.")
        CFG["api_key"] = key_val
        save_config(CFG)
        kf = _write_api_key_file(key_val)
        if as_json:
            emit_json({"ok": True, "action": "set", "masked": _mask_key(key_val), "key_file": str(kf)})
            return
        print(f"Saved API key ({_mask_key(key_val)}).")
        print(f"Key file updated: {kf}")
        restart_hint()
        return

    if action == "clear":
        had = bool(CFG.pop("api_key", None))
        if had:
            save_config(CFG)
        try:
            _api_key_file_path().unlink(missing_ok=True)
        except OSError:
            pass
        if as_json:
            emit_json({"ok": True, "action": "clear", "cleared": had})
            return
        if had:
            print("API key cleared (authentication disabled).")
            restart_hint()
        else:
            print("API key was already unset.")
        return

    die("Usage: llm-add --api-key [generate | set KEY | show | clear]", code=2)


def cmd_diag(out_target: str = "", as_json: bool = False):
    """Collect logs, config, INI, build probes & system diagnostics into a single shareable .zip."""

    # --- Secret redaction helper (nested, closes over CFG) --------------------------------
    # Every text payload written into the diagnostics zip is passed through this helper so
    # that neither the currently configured api_key nor any previously generated sk-llama-*
    # token (still present in install.log / llama-server.log from earlier runs) can leak.
    def _redact_secrets(text):
        if not isinstance(text, str) or not text:
            return text if isinstance(text, str) else ""
        # 1. Exact literal match of the currently configured key (handles arbitrary custom keys).
        current_key = str(CFG.get("api_key") or "").strip()
        if current_key:
            text = text.replace(current_key, "***REDACTED***")
        # 2. Previously generated keys still sitting in logs (even after rotation/clear).
        text = re.sub(r"sk-llama-[A-Za-z0-9_-]{8,}", "***REDACTED***", text)
        # 3. JSON "api_key" fields (for malformed-config fallback or embedded JSON in logs).
        text = re.sub(
            r'("api_key"\s*:\s*)"[^"]*"',
            r'\1"***REDACTED***"',
            text,
        )
        # 4. CLI --api-key=... form.
        text = re.sub(
            r"(--api-key\s*=\s*)(\S+)",
            r"\1***REDACTED***",
            text,
            flags=re.IGNORECASE,
        )
        # 5. CLI --api-key <value> form, but NEVER --api-key-file (negative lookahead).
        text = re.sub(
            r"(--api-key(?!-file)[ \t]+)(\S+)",
            r"\1***REDACTED***",
            text,
            flags=re.IGNORECASE,
        )
        return text
    # --------------------------------------------------------------------------------------

    stamp = time.strftime("%Y%m%d-%H%M%S")
    if out_target:
        target = Path(out_target).expanduser()
        if target.is_dir() or out_target.endswith(("/", "\\")):
            out_zip = target / f"llama-diag-{stamp}.zip"
        else:
            out_zip = target if target.suffix.lower() == ".zip" else target.with_suffix(".zip")
    else:
        out_zip = ROOT / "diagnostics" / f"llama-diag-{stamp}.zip"
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    # Gather packages & external tools
    pkg_info = {}
    for pkg in ("questionary", "gguf"):
        try:
            import importlib.metadata as im
            pkg_info[pkg] = im.version(pkg)
        except Exception:  # noqa: BLE001
            pkg_info[pkg] = None

    tools = {
        "python": sys.version,
        "python_exe": sys.executable,
        "curl_path": shutil.which("curl"),
        "curl_version": _run_diag_cmd(["curl", "--version"], timeout=10)["stdout"].splitlines()[:2]
                        if shutil.which("curl") else [],
        "7z_path": shutil.which("7z") or shutil.which("7za"),
        "nvidia_smi": _run_diag_cmd(
            ["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,memory.free,compute_cap",
             "--format=csv"], timeout=15),
    }
    env_vars = {k: v for k, v in sorted(os.environ.items()) if k.startswith("LLM_ADD_")}
    phys, logical = cpu_info()
    n_gpu, vram = gpu_info()
    flags = server_flags()

    ini_summary = {"exists": INI_PATH.is_file(), "error": None, "models": [], "kv_warnings": {}}
    if INI_PATH.is_file():
        try:
            cp = Ini(interpolation=None, delimiters=("=",), strict=False, allow_no_value=True)
            cp.optionxform = str
            text = "\n".join(line.strip() for line in INI_PATH.read_text(encoding="utf-8-sig").splitlines())
            cp.read_string(text)
            base = dict(cp["*"]) if "*" in cp else {}
            ini_summary["global"] = base
            for s in model_sections(cp):
                p = model_path(cp, s)
                exists = bool(p is not None and p.exists())
                moved = bool(p is not None and not exists and _find_rebased_file(cp[s].get("model", ""), ("model",)) is not None)
                ini_summary["models"].append({"name": s, "model": cp[s].get("model"), "exists": exists, "moved": moved})
                w = kv_warnings(dict(cp[s]), base)
                if w:
                    ini_summary["kv_warnings"][s] = w
        except Exception as e:  # noqa: BLE001
            ini_summary["error"] = str(e)

    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "is_win": IS_WIN,
            "is_ssh": bool(os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY")),
        },
        "packages": pkg_info,
        "tools": tools,
        "env": env_vars,
        "hardware": {"cpu_physical": phys, "cpu_logical": logical, "n_gpu": n_gpu, "vram_gb": vram},
        "config": _show_config_data(),
        "server_status": _server_status_data(),
        "builds": _server_list_data(),
        "active_flags_count": len(flags) if flags is not None else None,
        "port_in_use": _port_in_use(PORT),
        "ini_summary": ini_summary,
        "files": {
            "app": _tree_snapshot(SCRIPT_DIR, max_depth=1),
            "llama": _tree_snapshot(ROOT / LLAMA_SUBDIR, max_depth=2),
            "models": _tree_snapshot(MODELS_DIR, max_depth=2),
            "mmproj": _tree_snapshot(ROOT / TYPE_DIRS["mmproj"], max_depth=2),
            "mtp": _tree_snapshot(ROOT / TYPE_DIRS["mtp"], max_depth=2),
            "lora": _tree_snapshot(ROOT / TYPE_DIRS["lora"], max_depth=2),
            "loose_root": [p.name for p in loose_ggufs()],
        },
    }

    txt_lines = [
        f"=== llm-add Diagnostic Report ({report['generated_at']}) ===",
        f"OS          : {platform.platform()} (SSH={report['platform']['is_ssh']})",
        f"Python      : {sys.version.splitlines()[0]} ({sys.executable})",
        f"Packages    : questionary={pkg_info['questionary']}  gguf={pkg_info['gguf']}",
        f"Root        : {ROOT}",
        f"App dir     : {SCRIPT_DIR}",
        f"Listen      : {HOST}:{PORT}  (port_in_use={report['port_in_use']})",
        f"Status      : {'RUNNING' if report['server_status']['running'] else 'STOPPED'}  "
        f"PIDs={report['server_status']['pids']}  HTTP={report['server_status']['http_ready']}",
        f"Active build: {report['server_status']['active_build']}  ({report['server_status']['version']})",
        f"Flags count : {report['active_flags_count']}",
        f"Hardware    : {n_gpu} GPU(s) ({vram} GB VRAM), {phys}c/{logical}t CPU",
        "",
        "--- nvidia-smi ---",
        tools["nvidia_smi"]["stdout"] or tools["nvidia_smi"]["stderr"],
        "",
        "--- Discovered Builds ---",
    ]
    for b in report["builds"]["builds"]:
        mark = "*" if b["active"] else " "
        st_s = b["version"] if b["ok"] else f"ERROR: {b['problem']}"
        txt_lines.append(f"  {mark} {b['display']}  ->  {st_s}")
    txt_lines.append("")
    txt_lines.append("--- INI Models ---")
    if ini_summary["error"]:
        txt_lines.append(f"  INI ERROR: {ini_summary['error']}")
    for m in ini_summary["models"]:
        state = "OK" if m["exists"] else ("MOVED" if m["moved"] else "MISSING")
        txt_lines.append(f"  [{m['name']}] ({state}) -> {m['model']}")
    for sec_w, wlist in ini_summary["kv_warnings"].items():
        for w in wlist:
            txt_lines.append(f"  ! [{sec_w}] {w}")

    included = ["diag-report.json", "diag-report.txt"]
    log_max_full = 5 * 1024 * 1024
    log_tail_keep = 2 * 1024 * 1024

    candidate_files = [
        ("config.json", CONFIG_PATH),
        ("llama-models.ini", INI_PATH),
        ("llama-models.ini.bak", INI_PATH.with_name(INI_PATH.name + ".bak")),
        ("server-state.json", _server_state_path()),
        ("server-cache.json", _server_cache_path()),
        ("llama-server.log", _server_log_path()),
        ("install.log", SCRIPT_DIR / "install.log"),
    ]

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("diag-report.json", json.dumps(report, indent=2, ensure_ascii=False))
        zf.writestr("diag-report.txt", "\n".join(txt_lines) + "\n")
        for arc_name, fpath in candidate_files:
            if not fpath.is_file():
                continue
            try:
                sz = fpath.stat().st_size
                if arc_name == "config.json":
                    # Read once with errors="replace" so malformed UTF-8 in a hand-edited
                    # config.json does not crash the archive build.
                    try:
                        cfg_text = fpath.read_text(encoding="utf-8-sig", errors="replace")
                        cfg_copy = json.loads(cfg_text)
                    except ValueError:
                        # Malformed JSON: redact as plain text and write that instead of the
                        # raw bytes, so the api_key inside the broken file still never ships.
                        zf.writestr(arc_name, _redact_secrets(cfg_text))
                    else:
                        if isinstance(cfg_copy, dict) and "api_key" in cfg_copy:
                            cfg_copy["api_key"] = "***REDACTED***"
                        zf.writestr(arc_name, json.dumps(cfg_copy, indent=2, ensure_ascii=False) + "\n")
                    # Any OSError from read_text propagates to the outer except below,
                    # which records config.json.read-error.txt instead of shipping raw bytes.
                elif arc_name.endswith(".log"):
                    if sz > log_max_full:
                        with open(fpath, "rb") as fh:
                            fh.seek(sz - log_tail_keep)
                            tail_bytes = fh.read()
                        note = f"--- TRUNCATED: showing last {human(log_tail_keep)} of {human(sz)} ---\n"
                        tail_text = tail_bytes.decode("utf-8", errors="replace")
                        zf.writestr(arc_name, note + _redact_secrets(tail_text))
                    else:
                        log_text = fpath.read_text(encoding="utf-8", errors="replace")
                        zf.writestr(arc_name, _redact_secrets(log_text))
                else:
                    zf.write(fpath, arcname=arc_name)
                included.append(arc_name)
            except OSError as e:
                zf.writestr(f"{arc_name}.read-error.txt", str(e))

    res = {
        "ok": True,
        "archive": str(out_zip),
        "size_bytes": out_zip.stat().st_size,
        "included": included,
    }
    if as_json:
        emit_json(res)
        return
    print(f"Diagnostics bundle created:\n  {out_zip}  ({human(res['size_bytes'])})")
    print("Included: " + ", ".join(included))


def main():
    global JSON_MODE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", nargs="?", help="download URL or path of a .gguf file")
    ap.add_argument("--sync", action="store_true")
    ap.add_argument("--quiet", action="store_true", help="with --sync: no output (for systemd)")
    ap.add_argument("--edit", metavar="NAME", nargs="?", const="", help="edit a model (no NAME: pick from a list)")
    ap.add_argument("--fill", metavar="NAME", nargs="?", const="",
                    help="fill missing keys from the GGUF (no NAME: all models)")
    ap.add_argument("--global", dest="glob", action="store_true", help="edit the [*] hardware defaults")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--inspect", metavar="NAME", nargs="?", const="*",
                    help="inspect tiered settings schema for a model or '*' (use with --json for GUI)")
    ap.add_argument("--set", dest="set_args", nargs="+", metavar="ARG",
                    help="non-interactive set: MODEL|* key=value [key2=value2 ...]")
    ap.add_argument("--unset", dest="unset_args", nargs="+", metavar="ARG",
                    help="non-interactive unset: MODEL|* key [key2 ...]")
    ap.add_argument("--api-key", dest="api_key_args", nargs="*", metavar="ACTION",
                    help="manage optional API key: generate | set KEY | show | clear")
    ap.add_argument("--diag", metavar="OUT", nargs="?", const="",
                    help="collect logs, config & system diagnostics into a .zip bundle")
    ap.add_argument("--json", dest="as_json", action="store_true",
                    help="machine-readable JSON output (for WinForms GUI / scripts)")
    ap.add_argument("--type", choices=[k for k, _, _ in KINDS],
                    help="with a URL or file: what it is, so nothing is asked (model | mmproj | mtp | lora)")
    ap.add_argument("--organize", action="store_true",
                    help="sort .gguf files lying loose in the main folder into models/ mmproj/ mtp/ lora/")
    ap.add_argument("--server", nargs="*", metavar="ACTION",
                    help="manage llama-server: start | stop | restart | status | update | use | back | tag | untag | list | remove")
    ap.add_argument("--clear", action="store_true", help="with --server tag: remove the build tag")
    ap.add_argument("--strict", action="store_true", help="with --server stop: exit 3 if not running")
    ap.add_argument("--show-config", action="store_true", help="show the settings in effect")
    ap.add_argument("--print-env", action="store_true", help="(for the .bat files) print settings as `set` lines")
    ap.add_argument("--wait-open", action="store_true", help="(for start-llama.vbs) wait for the server, open the UI")
    a = ap.parse_args()

    JSON_MODE = bool(a.as_json)

    modes = [a.sync, a.list, a.fill is not None, a.glob, a.edit is not None, a.server is not None,
             a.show_config, a.print_env, a.wait_open, a.organize, a.inspect is not None,
             a.set_args is not None, a.unset_args is not None, a.api_key_args is not None, a.diag is not None]
    if sum(modes) > 1:
        ap.error("use only one primary action at a time")
    if a.type and not a.target:
        ap.error("--type goes together with a URL or a file")
    if a.quiet and not a.sync:
        ap.error("--quiet only works with --sync")
    if a.clear and not (a.server and a.server[0].lower() == "tag"):
        ap.error("--clear only works with --server tag")
    if a.strict and not (a.server and a.server[0].lower() == "stop"):
        ap.error("--strict only works with --server stop")
    if a.as_json:
        json_ok = (
            a.show_config or a.list or a.inspect is not None or a.set_args is not None
            or a.unset_args is not None or a.api_key_args is not None or a.diag is not None
            or (a.server and a.server[0].lower() in ("list", "status"))
        )
        if not json_ok:
            ap.error("--json is supported with --show-config, --list, --inspect, --set, --unset, "
                     "--diag, --server list, and --server status")

    if a.target is not None or any(modes):
        apply_settings(load_config())

    if a.server is not None:
        cmd_server(a.server, clear=a.clear, strict=a.strict, as_json=a.as_json)
    elif a.show_config:
        cmd_show_config(as_json=a.as_json)
    elif a.print_env:
        cmd_print_env()
    elif a.wait_open:
        sys.exit(cmd_wait_open())
    elif a.organize:
        cmd_organize()
    elif a.sync:
        cmd_sync(quiet=a.quiet)
    elif a.list:
        cmd_list(as_json=a.as_json)
    elif a.inspect is not None:
        cmd_inspect(a.inspect, as_json=a.as_json)
    elif a.set_args is not None:
        cmd_set(a.set_args, as_json=a.as_json)
    elif a.unset_args is not None:
        cmd_unset(a.unset_args, as_json=a.as_json)
    elif a.api_key_args is not None:
        cmd_api_key(a.api_key_args, as_json=a.as_json)
    elif a.diag is not None:
        cmd_diag(a.diag, as_json=a.as_json)
    elif a.fill is not None:
        cmd_fill(a.fill)
    elif a.glob:
        cmd_global()
    elif a.edit is not None:
        cmd_edit(a.edit)
    elif a.target:
        if not sys.stdin.isatty() and a.type in (None, "model"):
            die("The menu needs an interactive terminal (a mmproj / mtp / lora download does not: use --type)")
        cmd_add(a.target, a.type)
    else:
        ap.print_help()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
