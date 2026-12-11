"""Host-side queue for isolated, two-image VLM requests. Requires macOS and Codex Desktop.

Publish prompt.txt, fixed.png and wrist.png, then touch ready in OUT/.requests/<token>.
An atomic response.txt is the success signal. An error model_call.json is terminal.
Each request starts a fresh official CLI process and an ephemeral thread.
"""

import argparse
import asyncio
import base64
import contextlib
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import struct
import sys
import tempfile
import time


MODEL = "gpt-6.2-astra"
EFFORT = "max"
REQUIRE_CHATGPT = False
BASE = "You are a visual observer. Answer the user's request directly. Do not call any tools."
DEVELOPER = "Use only the text and images in the one user message."
DESKTOP_CLI = Path("/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex")
DISABLED_FEATURES = (
    "apps browser_use browser_use_external browser_use_full_cdp_access code_mode code_mode_host "
    "computer_use goals hooks image_generation in_app_browser memories multi_agent multi_agent_v2 "
    "plugins remote_plugin shell_snapshot shell_tool unified_exec skill_search "
    "skill_mcp_dependency_install tool_suggest workspace_dependencies chronicle "
    "request_permissions_tool sleep_tool view_image unbounded_connection_retries"
).split()


class BridgeError(RuntimeError):
    pass


class IsolationError(BridgeError):
    pass


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")


def write_json(path, value):
    pending = path.with_name("." + path.name + ".tmp")
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pending.replace(path)


def error_text(value):
    """Keep the service diagnosis without incidental paths, signed URLs or request bodies."""
    text = str(value)
    text = re.sub(r"data:image/[^\s\"']+", "[image]", text)
    text = re.sub(r"https?://\S+", "[endpoint]", text)
    text = re.sub(r"(?:/Users/|/private/|/var/|/tmp/)[^\s\"']+", "[path]", text)
    text = re.sub(r"(?i)(?:Bearer\s+|sk-)[A-Za-z0-9._-]+", "[redacted]", text)
    return text[:900]


def request_inputs(directory):
    prompt = (directory / "prompt.txt").read_text(encoding="utf-8")
    project = str(Path(__file__).resolve().parents[2])
    if not prompt.strip() or any(s in prompt for s in (project, str(Path.home()) + "/", "/.requests/")):
        raise IsolationError("Empty prompt or private filesystem path in operator input")
    inputs = [{"type": "text", "text": prompt, "text_elements": []}]
    dimensions = []
    for camera in ("fixed", "wrist"):
        original = (directory / (camera + ".png")).read_bytes()
        if original[:8] != b"\x89PNG\r\n\x1a\n" or original[12:16] != b"IHDR":
            raise BridgeError("Invalid " + camera + " PNG")
        dimensions.append(list(struct.unpack(">II", original[16:24])))
        # Preserve pixel data, transparency and color transfer. Strip text, filenames and EXIF.
        chunks = bytearray(original[:8])
        offset = 8
        kind = b""
        while offset + 12 <= len(original):
            size = int.from_bytes(original[offset:offset + 4], "big")
            kind = original[offset + 4:offset + 8]
            end = offset + size + 12
            if end > len(original):
                raise BridgeError("Truncated " + camera + " PNG")
            if kind in (b"IHDR", b"PLTE", b"tRNS", b"cHRM", b"gAMA", b"sRGB", b"sBIT", b"IDAT", b"IEND"):
                chunks.extend(original[offset:end])
            offset = end
            if kind == b"IEND":
                break
        if kind != b"IEND":
            raise BridgeError("Incomplete " + camera + " PNG")
        encoded = base64.b64encode(chunks).decode("ascii")
        inputs.append({"type": "image", "detail": "original", "url": "data:image/png;base64," + encoded})
    return prompt, inputs, dimensions


def build_command(settings_dir, cli):
    """Only the official CLI handles the active account. Its catalog is public model metadata."""
    account_dir = Path.home() / ".codex"
    cache = json.loads((account_dir / "models_cache.json").read_text())
    model = next((m for m in cache["models"] if m["slug"] == MODEL), None)
    if model is None or "image" not in model.get("input_modalities", []):
        raise BridgeError("Desktop model catalog does not contain the requested vision model")
    if EFFORT not in [entry["effort"] for entry in model["supported_reasoning_levels"]]:
        raise BridgeError("Requested reasoning effort is absent from the model catalog")
    # Override ONLY the local harness's default tool declarations and instructions.
    # The upstream model ID, provider and reasoning effort are explicitly set on the RPCs.
    model.update(tool_mode="direct", shell_type="disabled", multi_agent_version=None,
                 multi_agent_reasoning_effort=None, experimental_supported_tools=[],
                 apply_patch_tool_type=None, supports_search_tool=False, node_repl_disabled=True,
                 model_messages=None, base_instructions=BASE)
    catalog = settings_dir / "model.json"
    write_json(catalog, {"models": [model]})

    hidden = [account_dir / s for s in (
        "config.toml", "AGENTS.md", "AGENTS.override.md", "plugins", "skills", "memories",
        "sessions", "archived_sessions",
    )]
    hidden += [Path.home() / ".agents", Path.home() / "Desktop", Path(__file__).resolve().parents[2]]
    areas = " ".join("(subpath " + json.dumps(str(p)) + ")" for p in hidden)
    profile = "(version 1) (allow default) (deny file-read* (with errno 2) " + areas + ")"
    config = {
        "model": MODEL, "model_reasoning_effort": EFFORT, "model_catalog_json": str(catalog),
        "web_search": "disabled", "project_doc_max_bytes": 0,
        "skills.include_instructions": False, "skills.bundled.enabled": False,
        "features.skip_host_skill_discovery": True, "include_environment_context": False,
        "include_permissions_instructions": False, "include_collaboration_mode_instructions": False,
        "include_apps_instructions": False, "shell_environment_policy.inherit": "none",
        "tools.experimental_request_user_input.enabled": False, "tools.update_plan.enabled": False,
        "agents.max_threads": 1, "agents.max_depth": 0, "notify": [],
        "sandbox_mode": "read-only", "approval_policy": "never",
    }
    config.update({"features." + key: False for key in DISABLED_FEATURES})
    cmd = ["/usr/bin/sandbox-exec", "-p", profile, str(cli), "app-server", "--stdio"]
    for key, value in config.items():
        cmd.extend(["-c", key + "=" + json.dumps(value)])
    return cmd


async def model_turn(cmd, prompt, inputs, cwd, attempt, progress):
    env = {k: os.environ[k] for k in ("HOME", "LANG", "TMPDIR") if k in os.environ}
    env["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin"
    proc = await asyncio.create_subprocess_exec(
        *cmd, cwd=cwd, env=env, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL, limit=64 * 1024 * 1024, start_new_session=True,
    )
    progress("process_started")

    async def send(method, params=None, request_id=None):
        message = {"method": method}
        if params is not None:
            message["params"] = params
        if request_id is not None:
            message["id"] = request_id
        wire = (json.dumps(message) + "\n").encode()
        progress("rpc_write", method=method, bytes=len(wire))
        proc.stdin.write(wire)
        await proc.stdin.drain()
        progress("rpc_sent", method=method)

    def reject(reason):
        attempt["isolation_violation"] = reason
        raise IsolationError(reason)

    final_message = None
    developer_messages = []
    user_messages = 0
    try:
        await send("initialize", {"clientInfo": {"name": "vision_bridge", "title": "Vision", "version": "1"},
                                  "capabilities": {"experimentalApi": True, "requestAttestation": False}}, 1)
        while True:
            line = await proc.stdout.readline()
            if not line:
                raise BridgeError("Codex app-server closed before turn completion")
            event = json.loads(line)
            method = event.get("method", "")
            params = event.get("params") or {}
            if "id" in event:
                if method:
                    attempt["tool_calls"].append(method)
                    reject("Unsolicited server request: " + method)
                if "error" in event:
                    raise BridgeError(error_text(event["error"].get("message", "RPC error")))
                progress("rpc_ack", id=event["id"])
                if event["id"] == 1:
                    await send("initialized")
                    if REQUIRE_CHATGPT:
                        await send("account/read", {"refreshToken": False}, 4)
                        continue
                if event["id"] == 4:
                    account = event["result"].get("account") or {}
                    if account.get("type") != "chatgpt":
                        reject("Active credential must be a ChatGPT subscription login")
                    attempt["auth_mode"] = "chatgpt"
                    attempt["plan_type"] = account.get("planType")
                if event["id"] in (1, 4):
                    await send("thread/start", {
                        "model": MODEL, "modelProvider": "openai", "allowProviderModelFallback": False,
                        "sandbox": "read-only", "approvalPolicy": "never", "cwd": cwd,
                        "runtimeWorkspaceRoots": [], "environments": [], "selectedCapabilityRoots": [],
                        "dynamicTools": [], "ephemeral": True, "baseInstructions": BASE,
                        "developerInstructions": DEVELOPER, "experimentalRawEvents": True,
                    }, 2)
                elif event["id"] == 2:
                    info = event["result"]
                    thread = info["thread"]
                    if (info.get("model") != MODEL or info.get("modelProvider") != "openai"
                        or info.get("reasoningEffort") != EFFORT or info.get("cwd") != cwd
                        or info.get("instructionSources") != [] or info.get("runtimeWorkspaceRoots") != []
                        or info.get("approvalPolicy") != "never" or info.get("sandbox", {}).get("networkAccess") is not False
                        or info.get("sandbox", {}).get("type") != "readOnly" or not thread.get("ephemeral")
                        or thread.get("forkedFromId") or thread.get("parentThreadId") or thread.get("turns")):
                        reject("Thread did not confirm the requested model and isolated context")
                    attempt.update(confirmed_model=info["model"], confirmed_effort=info["reasoningEffort"],
                                   model_provider=info["modelProvider"], thread_id=thread["id"],
                                   ephemeral=True, workspace_roots=[], instruction_sources=[])
                    await send("turn/start", {"threadId": thread["id"], "environments": [], "effort": EFFORT,
                                               "model": MODEL, "input": inputs}, 3)
                elif event["id"] == 3:
                    attempt["turn_id"] = event["result"]["turn"]["id"]
                continue
            if method == "rawResponseItem/completed":
                item = params["item"]
                kind = item["type"]
                role = item.get("role")
                if kind == "additional_tools":
                    names = [t.get("name", t.get("type", "unknown")) for t in item["tools"]]
                    attempt["declared_tools"].extend(names)
                    if names:
                        reject("Operator received tool declarations")
                elif kind == "message" and role == "developer":
                    content = item["content"]
                    if len(content) != 1 or content[0].get("text") not in (BASE, DEVELOPER):
                        reject("Unexpected developer context")
                    developer_messages.append(content[0]["text"])
                elif kind == "message" and role == "user":
                    content = item["content"]
                    types = [p["type"] for p in content]
                    if types != ["input_text", "input_image", "input_image"] or content[0].get("text") != prompt:
                        reject("Unexpected model-visible user context")
                    user_messages += 1
                    attempt["visible_input"] = types
                    progress("model_input_confirmed", images=2)
                elif kind == "reasoning" or (kind == "message" and role == "assistant"):
                    pass
                else:
                    attempt["tool_calls"].append(kind)
                    reject("Unexpected raw response item: " + kind)
            elif method in ("item/started", "item/completed"):
                item = params["item"]
                kind = item["type"]
                if kind not in ("userMessage", "reasoning", "agentMessage"):
                    attempt["tool_calls"].append(kind)
                    reject("Unexpected conversation item: " + kind)
                if kind == "agentMessage" and item.get("memoryCitation"):
                    reject("Operator received a memory citation")
                if kind == "agentMessage" and method == "item/completed" and item.get("phase") == "final_answer":
                    final_message = item["text"]
            elif method == "thread/tokenUsage/updated":
                attempt["usage"] = params["tokenUsage"]["total"]
            elif method == "rawResponse/completed":
                attempt["responses"].append({"id": params.get("responseId"), "usage": params.get("usage")})
                progress("upstream_completion")
            elif method == "turn/started":
                progress("turn_started")
            elif method in ("model/rerouted", "thread/modelRerouted") or "modelrerout" in method.lower():
                reject("Model rerouting requested")
            elif method.startswith("mcpServer/startup") or method.startswith("hook/"):
                reject("Unexpected MCP server or hook")
            elif method == "error":
                diagnosis = error_text(params.get("error", {}).get("message", "Unknown upstream error"))
                attempt["service_errors"].append({"will_retry": params.get("willRetry"), "message": diagnosis})
            elif method == "turn/completed":
                turn = params["turn"]
                progress("turn_completed", status=turn.get("status"))
                attempt["server_duration_ms"] = turn.get("durationMs")
                if turn.get("status") != "completed":
                    raise BridgeError(error_text((turn.get("error") or {}).get("message", turn.get("status"))))
                if developer_messages != [BASE, DEVELOPER] or user_messages != 1:
                    reject("Raw input did not confirm exactly the permitted context")
                if len(attempt["responses"]) != 1:
                    reject("Expected a single upstream model completion")
                if REQUIRE_CHATGPT:
                    usage = attempt.get("usage") or {}
                    required = ("inputTokens", "cachedInputTokens", "outputTokens", "reasoningOutputTokens", "totalTokens")
                    if not all(type(usage.get(k)) is int for k in required) or not usage["totalTokens"]:
                        reject("Subscription turn did not provide all token usage fields")
                if not isinstance(final_message, str) or not final_message.strip():
                    raise BridgeError("Model completed without a final answer")
                attempt["developer_messages"] = developer_messages
                return final_message
    finally:
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
        try:
            await asyncio.wait_for(proc.wait(), 2)
        except asyncio.TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            await proc.wait()


async def process_request(directory, cmd, timeout, version, assist=False):
    # flock releases on worker death and excludes other bridge processes sharing this queue.
    with (directory / ".bridge.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        ready = directory / "ready"
        assisted = directory / ".ready.assisted"
        if assist and ready.is_file():
            ready.replace(assisted)
        result = directory / "model_call.json"
        response = directory / "response.txt"
        staged = directory / ".response.pending"
        journal = directory / ".model_call.started.json"
        if response.exists():
            return
        if result.exists():
            if staged.exists() and json.loads(result.read_text()).get("status") == "ok":
                staged.replace(response)
            return
        if journal.exists():
            previous = json.loads(journal.read_text())
            previous.update(status="error", error="Bridge interrupted; upstream completion is unknown", finished_at=now())
            write_json(result, previous)
            return
        started = time.monotonic()
        attempt = {"started_at": now(), "declared_tools": [], "tool_calls": [], "service_errors": [],
                   "responses": [], "usage": None}
        record = {"status": "started", "model": MODEL, "requested_model": MODEL, "reasoning_effort": EFFORT,
                  "transport": "Codex Desktop app-server over stdio", "cli_version": version,
                  "started_at": now(), "camera_order": ["fixed", "wrist"], "attempts": [attempt]}
        try:
            prompt, inputs, sizes = request_inputs(directory)
            record["image_sizes_wh"] = sizes
            write_json(journal, record)
            with (directory / "rpc_progress.jsonl").open("a", encoding="utf-8") as log:
                def progress(stage, **values):
                    event = {"at": now(), "stage": stage, **values}
                    print(json.dumps(event), file=log, flush=True)

                with tempfile.TemporaryDirectory(prefix="optical-", dir="/private/tmp") as cwd:
                    answer = await asyncio.wait_for(model_turn(cmd, prompt, inputs, cwd, attempt, progress), timeout)
            staged.write_text(answer, encoding="utf-8")
            record.update(status="ok", error=None)
        except Exception as error:
            record.update(status="error", error=error_text(error) or type(error).__name__)
        record["duration_s"] = round(time.monotonic() - started, 3)
        record["finished_at"] = now()
        record["usage"] = attempt["usage"]
        record["tool_calls"] = attempt["tool_calls"]
        record["infrastructure_retries"] = sum(e["will_retry"] is True for e in attempt["service_errors"])
        write_json(result, record)
        if record["status"] == "ok":
            staged.replace(response)
        if assisted.is_file():
            assisted.replace(ready)
        print(f'{directory.name} {record["status"]} {record["duration_s"]}s', flush=True)


async def serve(args, cmd, version):
    queue = args.output.resolve() / ".requests"
    queue.mkdir(exist_ok=True, parents=True)
    running = {}
    while True:
        for request, task in list(running.items()):
            if task.done():
                task.result()
                del running[request]
        for folder in sorted(queue.iterdir(), key=lambda p: p.name):
            if len(running) >= args.workers:
                break
            if folder in running or not folder.is_dir() or folder.is_symlink():
                continue
            ready = (folder / "ready").is_file() or (args.assist and (folder/".ready.assisted").is_file())
            if not ready or (folder / "response.txt").is_file():
                continue
            if (folder / "model_call.json").is_file() and not (folder / ".response.pending").is_file():
                continue
            if args.assist:
                with (folder/".bridge.lock").open("a+b") as slot:
                    try:
                        fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
            running[folder] = asyncio.create_task(process_request(folder, cmd, args.timeout, version, args.assist))
        if (args.once or (queue/".stop").is_file()) and not running:
            return
        if running:
            await asyncio.wait(running.values(), timeout=0.4, return_when=asyncio.FIRST_COMPLETED)
        else:
            await asyncio.sleep(0.4)


def main():
    global EFFORT, REQUIRE_CHATGPT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=1200, help="Seconds per upstream turn")
    parser.add_argument("--once", action="store_true", help="Drain the current queue, then exit")
    parser.add_argument("--assist", action="store_true", help="Claim additional unserved requests alongside an existing worker")
    parser.add_argument("--effort", choices=("high", "max"), default=EFFORT)
    parser.add_argument("--require-chatgpt", action="store_true")
    args = parser.parse_args()
    EFFORT, REQUIRE_CHATGPT = args.effort, args.require_chatgpt
    if args.workers < 1 or args.timeout <= 0:
        parser.error("workers and timeout must be positive")
    if sys.platform != "darwin" or not DESKTOP_CLI.is_file():
        parser.error("requires the installed macOS Codex Desktop CLI")
    import subprocess
    version = subprocess.check_output([str(DESKTOP_CLI), "--version"], text=True,
                                      stderr=subprocess.DEVNULL).strip()
    with tempfile.TemporaryDirectory(prefix="sensor-settings-", dir="/private/tmp") as settings:
        cmd = build_command(Path(settings), DESKTOP_CLI)
        asyncio.run(serve(args, cmd, version))


if __name__ == "__main__":
    main()
