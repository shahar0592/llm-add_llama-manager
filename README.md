# llama-manager (`llm-add`)

**A portable Windows manager for `llama-server` (router mode) — full `llama.cpp` control without Ollama's black box or raw batch-file fatigue.**

If you love the raw performance, day-one model support, and custom forks of `llama.cpp`, but you are tired of either:
- **Ollama** hiding your GGUF files in opaque blobs, lagging behind upstream releases, or blocking fine-grained flags, **or**
- **Raw `llama.cpp`** forcing you to maintain dozens of handwritten `.bat` files, manually edit paths in INI files, and juggle DLLs across builds,

`llama-manager` sits right in the middle: **transparent files, zero lock-in, full flag access, and just enough automation to make daily use effortless.**

---

## Why Use `llama-manager`? (Ollama vs. Raw `llama.cpp` vs. `llm-add`)

| Capability | Ollama | Raw `llama.cpp` | `llama-manager` (`llm-add`) |
| :--- | :--- | :--- | :--- |
| **Model Storage** | Opaque SHA-256 blobs in a managed store | Plain `.gguf` files anywhere | Clean, plain `.gguf` folders (`models/`, `mmproj/`, `mtp/`, `lora/`) — zero duplication |
| **Day-One Models & Forks** | Wait for Ollama wrapper/engine updates | Full access (official builds, `pascallama`, custom builds) | Drop **any** `llama.cpp` build or fork into `llama/`, tag it, switch or roll back in one command |
| **Granular Flags & Sampling** | Limited `Modelfile` subset | Full CLI flags, manual editing | **3-tier editor (`Basic` → `Advanced` → `Expert`)** auto-filtered to your build's `--help` + custom fork flags |
| **GGUF Auto-Configuration** | Opinionated hidden defaults | Manual lookup of ctx/sampling | Fast native GGUF header reader auto-fills safe `ctx-size`, `jinja`, and author sampling defaults |
| **Hardware Guardrails** | Hidden heuristics | None (trial and error) | VRAM budget estimates, multi-GPU notes, `FA_ALL_QUANTS` KV-cache fallback warnings |
| **Portability** | Installed system service | Breaks when drive letters change | **100% portable** (any drive or USB) — relative config + automatic INI path rebasing |
| **Server Lifecycle** | Background daemon | Manual terminal windows | Desktop shortcuts (`Start Llama` / `Stop Llama`), foreground console, or headless SSH (`start`/`stop`/`restart`/`status`) |
| **GUI & Automation Ready** | REST API only | CLI flags only | Structured `--json` schema (`--inspect`, `--set`, `--unset`, `--list`, `--server status`) ready for WinForms or custom GUIs |

---

## Key Features

### 1. Zero-Lock-In Portable Layout
Nothing is hardcoded to `C:\` or the Windows Registry (except an optional User `PATH` entry). The tool derives its main folder directly from where `app/` lives. Move the entire folder to another drive, another PC, or a USB SSD — on the next `--sync` or `--edit`, `llm-add` automatically detects moved GGUF files and rebases their paths in `llama-models.ini`.

```text
<Root>\                         (e.g., D:\local-ai)
├── models\                     Language models (.gguf)
├── mmproj\                     Vision / audio projectors (.gguf)
├── mtp\                        MTP / draft models (.gguf)
├── lora\                       LoRA adapters (.gguf)
├── llama\                      Drop any llama.cpp build or fork folder here
│   ├── llama-bXXXX\            Official CUDA / Vulkan / CPU builds
│   └── pascallama\             Custom forks (any folder containing llama-server.exe)
├── app\                        Tool files, wrappers, config.json, logs, rolling INI backups
├── diagnostics\                Shareable diagnostic bundles (.zip)
└── llama-models.ini            Human-readable llama-server router preset file
```

### 2. Smart GGUF Downloads & Model Management
- **Resumable downloads via `curl`:** Paste any direct `.gguf` URL or Hugging Face `/blob/` link (automatically converted to `/resolve/`). Downloads write to `.part` first, check free disk space (+100 MB margin), verify the `GGUF` magic header, and support `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` for gated models.
- **Split-model (shard) aware:** Detects `-00001-of-0000N.gguf` shards, calculates total VRAM footprint across all shards, registers only shard `00001`, and warns if any shard is missing.
- **Typed organization:** Automatically classifies or asks whether a `.gguf` is a `model`, `mmproj`, `mtp`, or `lora`, and includes `--organize` to clean up legacy flat folders.
- **Fast native GGUF reader:** Reads GGUF v2/v3 headers directly using Python's standard library (`mmap` + `struct`), skipping huge tokenizer arrays (e.g., 262k-token Gemma 4 vocabularies) so `--edit`, `--sync`, and `--inspect` open in milliseconds even on low-power CPU-only VMs.

### 3. 3-Tier Interactive Settings Editor (`Basic` → `Advanced` → `Expert`)
Every model gets its own section in `llama-models.ini`, inheriting hardware defaults from `[*]`:
- **Basic:** Context window (bounded to model max, safely capped at `32768` by default), GPU layers, flash attention, KV cache quantization (`K`/`V`), KV offload, MoE CPU offload (`n-cpu-moe`), parallel slots, `jinja`, `chat-template-kwargs` (thinking/reasoning presets), core sampling (`temp`, `top-p`, `top-k`, `min-p`), and idle unload timeout.
- **Advanced:** File pickers for `mmproj`, `lora`, `lora-scaled`, `model-draft`/`mtp`; batch/micro-batch tuning, `load-mode`/`mmap`/`mlock`, CPU threads, `--fit` VRAM auto-fit, RoPE/YaRN context extension, reasoning format/budget, DRY, XTC, Mirostat, and repetition penalties.
- **Expert:** Overrides hidden by heuristics, a searchable browser for **every remaining flag** exposed by your active `llama-server --help`, plus `+ Add custom flag` for fork-specific options.
- **Safety nets:** Rolling backups of `llama-models.ini` (`.bak` + 5 timestamped backups under `app/backups/`) and warnings if you choose mixed KV cache types without `-DGGML_CUDA_FA_ALL_QUANTS=ON`.

### 4. Multi-Build & Fork Management (`--server`)
Test new `llama.cpp` releases or forks without breaking your working setup:
- **Auto-discovery:** Any subfolder under `<Root>\llama\` (or `<Root>\`) containing `llama-server.exe` is detected automatically.
- **Archive installer (`--server update`):** Extracts `.zip`, `.tar*`, `.7z`, and `.rar` archives, merges companion archives (such as separate CUDA `cudart` DLL zips) into the executable folder, probes `--version` before switching, and handles antivirus locks with retries.
- **Pinned builds, tags & instant rollback:** The active build is pinned in `config.json`. Label builds with `--server tag`, switch with `--server use`, and roll back anytime with `--server back`.
- **Instance-isolated process control:** `start`, `stop`, `restart`, and `status` track only **this** installation's `llama-server.exe` (via PID state, executable path under `<Root>`, and INI path), so multiple portable installations never kill each other.

### 5. Desktop Shortcuts, Foreground Console, SSH & LAN/Tailscale
- **Desktop shortcuts (`Start Llama` / `Stop Llama`):** Silent background startup via `start-llama.vbs` → waits for HTTP readiness → automatically opens the `llama-server` Web UI in your browser.
- **Console mode (`start-llama.bat`):** Foreground terminal window with live server output.
- **SSH & remote ready:** Listens on `0.0.0.0:9931` by default for LAN / Tailscale access (configurable in `config.json`), with optional API key protection (`llm-add --api-key generate`).
- **One-click diagnostics (`collect-logs.bat` / `llm-add --diag`):** Packs `config.json` (with API keys automatically redacted), `llama-models.ini`, logs (also redacted and size-capped), GPU info, and discovered builds into a single troubleshooting `.zip`.

### 6. Built as a Clean Backend for GUIs & Scripts (`--json`)
Every core inspection and mutation command supports `--json`, making it straightforward to script workflows in PowerShell or build a desktop frontend (e.g., WinForms / WPF / Electron / Tauri) directly on top of `llm-add.py` without duplicating INI or GGUF logic.

---

## Requirements

- **OS:** Windows 10 / 11 *(core `llm-add.py` also includes POSIX process handling, though the installer and launchers target Windows)*
- **Python:** 3.8+ — `install.bat` detects real Python installations (skipping Microsoft Store stubs) and can install Python 3.12 automatically via `winget` or `python.org`
- **Python packages:** `questionary>=2.0` and `gguf` (installed automatically by `install.bat`)
- **Tools:** `curl.exe` (built into Windows 10/11) for downloads; optional [7-Zip](https://www.7-zip.org/) if you install builds from `.7z` or `.rar` archives
- **`llama-server` build:** Any modern `llama.cpp` build or fork that supports router mode (`--models-preset`)

---

## Quick Start

### 1. Run the Installer
Extract the package files to a temporary folder and double-click **`install.bat`** (or run `install.ps1` from PowerShell).

The installer will:
1. Verify or install Python 3.8+.
2. Ask where to create your portable root folder (default: `D:\local-ai` if `D:` exists, else `C:\local-ai`).
3. Copy the tool scripts into `<Root>\app\`, pin your Python executable in `python-exe.txt`, create `llm-add.cmd`, and initialize `config.json`.
4. Optionally generate an API key (safely omitted from `install.log`), install `questionary` & `gguf`, add `<Root>\app\` to your User `PATH`, and create Desktop shortcuts (automatically skipped over SSH).

> **Tip:** Reopen PowerShell, Command Prompt, or your SSH session after installation so the `llm-add` command is available globally.

### 2. Add a `llama-server` Build
Either install directly from release archives (for CUDA builds, select both the main `.zip` and the `cudart` `.zip` together):
```powershell
llm-add --server update
```
Or simply extract any `llama.cpp` / fork folder (containing `llama-server.exe` and its DLLs) into `<Root>\llama\<build-name>\` and run:
```powershell
llm-add --server list
llm-add --server use
```

### 3. Add Your Models
Download a model directly from Hugging Face (or register a local `.gguf` file):
```powershell
llm-add "https://huggingface.co/.../resolve/main/model-Q4_K_M.gguf"
```
Or drop `.gguf` files directly into `<Root>\models\` and auto-register them all from their embedded GGUF metadata:
```powershell
llm-add --sync
```
Fine-tune any model or global hardware defaults anytime:
```powershell
llm-add --edit
llm-add --global
```

### 4. Start the Server & Connect
- **Desktop:** Double-click **Start Llama** on your Desktop (starts silently in the background and opens `http://127.0.0.1:9931/`). Use **Stop Llama** to shut it down and free VRAM.
- **Terminal / SSH:**
  ```powershell
  llm-add --server start
  llm-add --server status
  llm-add --server restart
  llm-add --server stop
  ```
- **Connect clients (Open WebUI, Continue, Cline, SillyTavern, etc.):**
  Point any OpenAI-compatible client to `http://<your-ip>:9931/v1` (with your API key if configured). Router mode automatically loads and swaps models on demand based on `llama-models.ini`.

---

## Command Reference

### Models & Presets
```text
llm-add <URL|PATH> [--type model|mmproj|mtp|lora]   Download (resumable) or register a local .gguf
llm-add --sync [--quiet]                            Register all new .gguf models in models/ & rebase moved paths
llm-add --edit [NAME]                               Open 3-tier interactive editor for a model
llm-add --global                                    Edit the [*] global hardware defaults section
llm-add --fill [NAME]                               Fill missing keys from GGUF metadata without overwriting existing values
llm-add --organize                                  Sort loose .gguf files from <Root> into typed subfolders
llm-add --list [--json]                             Show global defaults and all registered models
```

### Server & Build Management
```text
llm-add --server start                              Sync models and launch active llama-server in the background
llm-add --server stop [--strict]                    Stop this installation's llama-server (and child processes)
llm-add --server restart                            Stop and restart the active llama-server
llm-add --server status [--json]                    Show active build, PID, HTTP readiness, listen URL, and log path
llm-add --server update [ARCHIVE...]                Install a new build from .zip/.7z/.rar/.tar* (opens dialog if omitted)
llm-add --server list [--json]                      List discovered builds, tags, versions, and active marker (*)
llm-add --server use [NAME]                         Switch active build (matches tag, folder name, or version)
llm-add --server back                               Roll back to the previously active build
llm-add --server tag [NAME] [TAG]                   Attach a friendly label to a build
llm-add --server untag [NAME]                       Remove a build's label (or use --server tag NAME --clear)
llm-add --server remove [NAME]                      Delete a non-active build folder
```

### Automation, Security & Diagnostics
```text
llm-add --show-config [--json]                      Display resolved paths, active build, listen address, and status
llm-add --inspect [NAME|*] [--json]                 Export Basic/Advanced/Expert schema, hardware info & effective values
llm-add --set <MODEL|*> k=v [k2=v2 ...] [--json]    Set flags non-interactively (k= to unset, k=true/false for booleans)
llm-add --unset <MODEL|*> k [k2 ...] [--json]       Remove flags non-interactively
llm-add --api-key [generate|set KEY|show|clear] [--json]   Manage optional API key for LAN / Tailscale protection
llm-add --diag [OUT.zip] [--json]                   Bundle redacted config, logs, INI & system info into a .zip
```

### Optional Environment Overrides
| Variable | Purpose |
| :--- | :--- |
| `LLM_ADD_ROOT` | Override derived main folder |
| `LLM_ADD_MODELS_DIR` | Override `<Root>\models` directory |
| `LLM_ADD_INI` | Override `llama-models.ini` path |
| `LLM_ADD_CONFIG` | Override `config.json` path |
| `LLM_ADD_SERVER` | Force a specific `llama-server` executable path |
| `LLM_ADD_RESTART_CMD` | Custom restart command shown in CLI hints |
| `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` | Bearer token used automatically for gated Hugging Face downloads |

---

## Architecture & Included Files

| File | Role |
| :--- | :--- |
| `llm-add.py` | Core CLI, TUI, fast GGUF reader, INI manager, downloader, build manager, JSON backend, diagnostics |
| `install.bat` / `install.ps1` | Portable Windows installer (Python detection/auto-install, folder setup, pip deps, PATH, shortcuts) |
| `create-shortcuts.ps1` | Creates `Start Llama` and `Stop Llama` Desktop shortcuts (supports OneDrive Desktop) |
| `start-llama.vbs` / `stop-llama.vbs` | Silent background Desktop launchers with UTF-8 `python-exe.txt` resolution and Windows Store stub filtering |
| `start-llama-silent.bat` | Background wrapper invoked by `start-llama.vbs` (delegates to `llm-add --server start`) |
| `start-llama.bat` / `llm-env.bat` | Foreground console launcher with environment loading via `llm-add --print-env` |
| `collect-logs.bat` | Double-click wrapper for `llm-add --diag` |

---

## Practical Notes & Troubleshooting

- **Keep privilege levels consistent:** Start and stop `llama-server` under the same Windows user privilege level. If you launch the server from an elevated Administrator terminal, a standard-user `Stop Llama` shortcut cannot terminate it (`Access is denied` / exit code 1). Launch normally via `Start Llama` or a regular terminal.
- **Exposing over LAN / Tailscale:** By default `config.json` binds to `0.0.0.0:9931`. On shared or untrusted networks, enable authentication with `llm-add --api-key generate` (or bind `host` to `127.0.0.1` / your Tailscale IP in `app\config.json`).
- **Router mode required:** `llama-manager` launches `llama-server` with `--models-preset` and `--models-max 1`. Make sure your `llama.cpp` build or fork supports router mode.
- **Need help or reporting a bug?** Double-click `app\collect-logs.bat` (or run `llm-add --diag`) and attach the generated `.zip` from `<Root>\diagnostics\` — your API key is automatically scrubbed from both `config.json` and log files.

---

## AI-Assisted Development & Community Contributions

**Full transparency:** This tool was designed, built, and iteratively refined with the help of AI, then tested on real Windows environments (including constrained CPU-only VMs) and security-checked for everyday use.

It is intentionally modular and exposes a `--json` backend so the community can easily build on top of it — whether that's a WinForms/desktop GUI, deeper Linux/macOS launcher support, additional safeguards, or quality-of-life improvements. **Pull requests, bug reports, and feature ideas are very welcome!**

---

## Support the Project

If `llama-manager` saved you time or finally let you move cleanly from Ollama to `llama.cpp`, tips are always appreciated (never required):

👉 **Send a tip via PayPal:** [https://paypal.me/ShaDahpt](https://paypal.me/ShaDahpt)
