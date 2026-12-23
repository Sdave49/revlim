"""Safe `revlim init` tool configurator with dry-run diffs, backup & rollback."""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import tempfile
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from revlim.config import is_loopback_host
from revlim.proxy.providers import BUILTIN_PROVIDERS

SUPPORTED_TOOLS: tuple[str, ...] = (
    "claude_code",
    "opencode",
    "aider",
    "codex",
)

_MANIFEST_NAME = "init_manifest.json"
_YAML_BASE_RE = re.compile(r"^openai-api-base\s*:.*$", re.MULTILINE)
_TOML_BASE_RE = re.compile(r"^openai_base_url\s*=.*$", re.MULTILINE)
_TOML_SECTION_RE = re.compile(r"^\s*\[", re.MULTILINE)


@dataclass(frozen=True, slots=True)
class InitPlanItem:
    """Preview of a single tool config update."""

    tool: str
    config_path: str
    existed: bool
    already_configured: bool
    changed: bool
    diff: str
    error: str | None = None
    warnings: tuple[str, ...] = ()
    _new_content: str = ""


@dataclass(frozen=True, slots=True)
class InitApplyResult:
    """Outcome of running apply_init()."""

    dry_run: bool
    proxy_url: str
    items: tuple[InitPlanItem, ...]
    applied_tools: tuple[str, ...]
    backup_paths: tuple[str, ...]
    manifest_path: str


@dataclass(frozen=True, slots=True)
class InitRollbackResult:
    """Outcome of running rollback_init()."""

    restored_files: tuple[str, ...]
    removed_files: tuple[str, ...]
    skipped_files: tuple[str, ...]
    manifest_path: str


def _validate_proxy_url(proxy_url: str) -> str:
    clean = (proxy_url or "").strip().rstrip("/")
    parsed = urlparse(clean)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"proxy_url must use http/https, got {proxy_url!r}")
    host = parsed.hostname or ""
    if not is_loopback_host(host):
        raise ValueError(
            f"Refusing non-loopback proxy URL {proxy_url!r}; "
            "RevLim init only wires local loopback proxies."
        )
    return clean


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=".revlim-init-", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    except Exception:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _unified_diff(old_text: str, new_text: str, label: str) -> str:
    lines = list(
        difflib.unified_diff(
            old_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile=f"{label} (before)",
            tofile=f"{label} (after)",
        )
    )
    return "".join(lines)


def _tool_config_path(tool: str, home: Path) -> Path:
    if tool == "claude_code":
        return home / ".claude" / "settings.json"
    if tool == "opencode":
        return home / ".config" / "opencode" / "opencode.json"
    if tool == "aider":
        return home / ".aider.conf.yml"
    if tool == "codex":
        return home / ".codex" / "config.toml"
    raise ValueError(f"Unsupported tool {tool!r}; expected {SUPPORTED_TOOLS}")


def _render_json_update(
    tool: str,
    old_text: str,
    proxy_url: str,
) -> tuple[str | None, str | None]:
    if old_text.strip():
        try:
            data = json.loads(old_text)
        except json.JSONDecodeError as exc:
            return None, f"Invalid JSON ({exc.msg}); refusing to overwrite."
        if not isinstance(data, dict):
            return None, "Config JSON root must be an object."
    else:
        data = {}

    if tool == "claude_code":
        env_obj = data.get("env")
        if env_obj is None:
            env_obj = {}
            data["env"] = env_obj
        if not isinstance(env_obj, dict):
            return None, "Expected 'env' to be a JSON object."
        env_obj["ANTHROPIC_BASE_URL"] = proxy_url
    elif tool == "opencode":
        prov = data.setdefault("provider", {})
        if not isinstance(prov, dict):
            return None, "Expected 'provider' to be a JSON object."
        oa = prov.setdefault("openai", {})
        if not isinstance(oa, dict):
            return None, "Expected 'provider.openai' to be a JSON object."
        opts = oa.setdefault("options", {})
        if not isinstance(opts, dict):
            return None, "Expected 'provider.openai.options' to be an object."
        opts["baseURL"] = f"{proxy_url}/v1"

    return json.dumps(data, indent=2, sort_keys=True) + "\n", None


def _render_aider_update(old_text: str, proxy_url: str) -> str:
    line = f"openai-api-base: {proxy_url}/v1"
    if _YAML_BASE_RE.search(old_text):
        updated = _YAML_BASE_RE.sub(line, old_text, count=1)
        return updated if updated.endswith("\n") else updated + "\n"
    if not old_text:
        return line + "\n"
    sep = "" if old_text.endswith("\n") else "\n"
    return f"{old_text}{sep}{line}\n"


def detect_shell_env_conflicts(env: dict[str, str] | None = None) -> tuple[str, ...]:
    """Detect exported shell variables that may override tool configs or hijack loopback."""
    src = os.environ if env is None else env
    warnings: list[str] = []
    for var in ("ANTHROPIC_BASE_URL", "OPENAI_BASE_URL"):
        val = src.get(var, "").strip()
        if not val:
            continue
        host = urlparse(val).hostname or ""
        if host and not is_loopback_host(host):
            warnings.append(
                f"{var} is exported in shell ({host}); it can override saved tool configs."
            )
    proxy_vars = ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")
    has_sys_proxy = any(src.get(k, "").strip() for k in proxy_vars)
    if has_sys_proxy:
        np = (src.get("NO_PROXY") or src.get("no_proxy") or "").lower()
        if "127.0.0.1" not in np or "localhost" not in np:
            warnings.append(
                "HTTP_PROXY/HTTPS_PROXY is set without 127.0.0.1,localhost in NO_PROXY."
            )
    return tuple(warnings)


def _match_builtin_provider_name(base_url: str) -> str | None:
    host = (urlparse(base_url).hostname or "").strip().lower()
    if not host:
        return None
    for spec in BUILTIN_PROVIDERS:
        if spec.name in ("ollama", "lmstudio"):
            continue
        if host in spec.hosts:
            return spec.name
    return None


def _replace_toml_section_key(
    old_text: str, section_header: str, key: str, new_value: str
) -> str | None:
    pat_sec = re.compile(rf"^\[{re.escape(section_header)}\]\s*$", re.MULTILINE)
    m = pat_sec.search(old_text)
    if m is None:
        return None
    next_sec = _TOML_SECTION_RE.search(old_text, m.end())
    end_idx = next_sec.start() if next_sec else len(old_text)
    body = old_text[m.end() : end_idx]
    pat_key = re.compile(rf"^{re.escape(key)}\s*=.*$", re.MULTILINE)
    replacement = f'{key} = "{new_value}"'
    if pat_key.search(body):
        new_body = pat_key.sub(replacement, body, count=1)
    else:
        sep = "" if body.endswith("\n") or not body else "\n"
        new_body = f"{body}{sep}{replacement}\n"
    updated = old_text[: m.end()] + new_body + old_text[end_idx:]
    return updated if updated.endswith("\n") else updated + "\n"


def _render_codex_update_with_warnings(
    old_text: str, proxy_url: str
) -> tuple[str | None, str | None, tuple[str, ...]]:
    warnings: list[str] = []
    if old_text.strip():
        try:
            parsed = tomllib.loads(old_text)
        except tomllib.TOMLDecodeError as exc:
            return None, f"Invalid TOML ({exc}); refusing to overwrite.", ()
        active_provider = str(parsed.get("model_provider") or "").strip()
        providers = parsed.get("model_providers")
        if active_provider and active_provider != "openai" and isinstance(providers, dict):
            prov_cfg = providers.get(active_provider)
            if isinstance(prov_cfg, dict):
                wire_api = str(prov_cfg.get("wire_api") or "").strip().lower()
                if wire_api == "chat":
                    warnings.append(
                        f'[model_providers.{active_provider}] uses wire_api="chat", '
                        'which Codex 0.119+ rejects (use wire_api="responses").'
                    )
                cur_base = str(prov_cfg.get("base_url") or "").strip()
                matched = _match_builtin_provider_name(cur_base)
                if matched:
                    target = f"{proxy_url}/{matched}/v1"
                    if cur_base.rstrip("/") == target.rstrip("/"):
                        return old_text, None, tuple(warnings)
                    replaced = _replace_toml_section_key(
                        old_text,
                        f"model_providers.{active_provider}",
                        "base_url",
                        target,
                    )
                    if replaced is not None:
                        return replaced, None, tuple(warnings)
                else:
                    cur_host = (urlparse(cur_base).hostname or "").strip().lower()
                    if cur_host and not is_loopback_host(cur_host):
                        warnings.append(
                            f"Custom Codex provider '{active_provider}' ({cur_host}) kept "
                            f"untouched. Set REVLIM_EXTRA_UPSTREAM_HOSTS={cur_host} and "
                            f"REVLIM_UPSTREAM_BASE_URL={cur_base} before routing it via RevLim."
                        )
                    return old_text, None, tuple(warnings)

    line = f'openai_base_url = "{proxy_url}/v1"'
    sec_match = _TOML_SECTION_RE.search(old_text)
    sec_start = sec_match.start() if sec_match else len(old_text)
    head = old_text[:sec_start]
    tail = old_text[sec_start:]
    if _TOML_BASE_RE.search(head):
        updated = f"{_TOML_BASE_RE.sub(line, head, count=1)}{tail}"
        return (updated if updated.endswith("\n") else updated + "\n"), None, tuple(warnings)
    if not old_text:
        return line + "\n", None, tuple(warnings)
    if not tail:
        sep = "" if head.endswith("\n") else "\n"
        return f"{head}{sep}{line}\n", None, tuple(warnings)
    trimmed_head = head.rstrip("\n")
    prefix = f"{trimmed_head}\n{line}\n\n" if trimmed_head else f"{line}\n\n"
    updated = f"{prefix}{tail}"
    return (updated if updated.endswith("\n") else updated + "\n"), None, tuple(warnings)


def _render_codex_update(old_text: str, proxy_url: str) -> str:
    updated, err, _ = _render_codex_update_with_warnings(old_text, proxy_url)
    if err is not None or updated is None:
        raise ValueError(err or "Failed to update Codex config")
    return updated


def plan_init(
    proxy_url: str = "http://127.0.0.1:18789",
    *,
    tools: list[str] | tuple[str, ...] | None = None,
    home_dir: str | Path | None = None,
) -> list[InitPlanItem]:
    """Build a read-only dry-run plan with unified diffs for each tool."""
    clean_url = _validate_proxy_url(proxy_url)
    home = Path(home_dir) if home_dir is not None else Path.home()
    selected = tuple(tools) if tools is not None else SUPPORTED_TOOLS
    items: list[InitPlanItem] = []

    for tool in selected:
        cfg_path = _tool_config_path(tool, home)
        existed = cfg_path.exists()
        old_text = (
            cfg_path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
            if existed
            else ""
        )
        err: str | None = None
        new_text: str | None = None
        item_warnings: list[str] = []

        if tool in ("claude_code", "opencode"):
            new_text, err = _render_json_update(tool, old_text, clean_url)
            if tool == "claude_code":
                item_warnings.extend(
                    w for w in detect_shell_env_conflicts() if "ANTHROPIC_BASE_URL" in w
                )
        elif tool == "aider":
            new_text = _render_aider_update(old_text, clean_url)
        elif tool == "codex":
            new_text, err, codex_warns = _render_codex_update_with_warnings(old_text, clean_url)
            item_warnings.extend(codex_warns)

        if err is not None or new_text is None:
            items.append(
                InitPlanItem(
                    tool=tool,
                    config_path=str(cfg_path),
                    existed=existed,
                    already_configured=False,
                    changed=False,
                    diff="",
                    error=err or "Unknown config error",
                    warnings=tuple(item_warnings),
                )
            )
            continue

        changed = old_text != new_text
        diff_txt = _unified_diff(old_text, new_text, str(cfg_path)) if changed else ""
        items.append(
            InitPlanItem(
                tool=tool,
                config_path=str(cfg_path),
                existed=existed,
                already_configured=existed and not changed,
                changed=changed,
                diff=diff_txt,
                error=None,
                warnings=tuple(item_warnings),
                _new_content=new_text,
            )
        )

    return items


def _manifest_file(home: Path, backup_dir: str | Path | None) -> Path:
    bdir = Path(backup_dir) if backup_dir is not None else (home / ".revlim")
    return bdir / _MANIFEST_NAME


def _load_manifest(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.exists():
        return {"entries": {}}
    raw = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if isinstance(raw, dict) and isinstance(raw.get("entries"), dict):
        return raw
    return {"entries": {}}


def apply_init(
    proxy_url: str = "http://127.0.0.1:18789",
    *,
    tools: list[str] | tuple[str, ...] | None = None,
    home_dir: str | Path | None = None,
    backup_dir: str | Path | None = None,
    dry_run: bool = True,
) -> InitApplyResult:
    """Preview (dry_run=True) or atomically apply tool configs with backups."""
    clean_url = _validate_proxy_url(proxy_url)
    home = Path(home_dir) if home_dir is not None else Path.home()
    manifest_path = _manifest_file(home, backup_dir)
    plan = plan_init(clean_url, tools=tools, home_dir=home)

    if dry_run:
        return InitApplyResult(
            dry_run=True,
            proxy_url=clean_url,
            items=tuple(plan),
            applied_tools=(),
            backup_paths=(),
            manifest_path=str(manifest_path),
        )

    manifest = _load_manifest(manifest_path)
    entries: dict[str, Any] = manifest["entries"]
    ts_tag = time.strftime("%Y%m%d-%H%M%S")
    applied: list[str] = []
    backups: list[str] = []

    for item in plan:
        if item.error is not None or not item.changed:
            continue
        cfg_path = Path(item.config_path)
        bak_path_str: str | None = None
        orig_sha = ""

        if item.existed:
            raw_orig = cfg_path.read_text(encoding="utf-8")
            orig_sha = _sha256_text(raw_orig)
            bak_path = cfg_path.with_name(f"{cfg_path.name}.revlim.bak.{ts_tag}")
            seq = 1
            while bak_path.exists():
                bak_path = cfg_path.with_name(
                    f"{cfg_path.name}.revlim.bak.{ts_tag}.{seq}"
                )
                seq += 1
            _atomic_write_text(bak_path, raw_orig)
            bak_path_str = str(bak_path)
            backups.append(bak_path_str)

        _atomic_write_text(cfg_path, item._new_content)
        if item.tool not in entries:
            entries[item.tool] = {
                "tool": item.tool,
                "config_path": str(cfg_path),
                "existed_before": item.existed,
                "backup_path": bak_path_str,
                "original_sha256": orig_sha,
                "updated_at": ts_tag,
            }
        applied.append(item.tool)

    if applied:
        _atomic_write_text(
            manifest_path,
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        )

    return InitApplyResult(
        dry_run=False,
        proxy_url=clean_url,
        items=tuple(plan),
        applied_tools=tuple(applied),
        backup_paths=tuple(backups),
        manifest_path=str(manifest_path),
    )


def rollback_init(
    *,
    tools: list[str] | tuple[str, ...] | None = None,
    home_dir: str | Path | None = None,
    backup_dir: str | Path | None = None,
) -> InitRollbackResult:
    """Restore pre-init config backups or remove newly created config files."""
    home = Path(home_dir) if home_dir is not None else Path.home()
    manifest_path = _manifest_file(home, backup_dir)
    if not manifest_path.exists():
        return InitRollbackResult(
            restored_files=(),
            removed_files=(),
            skipped_files=(),
            manifest_path=str(manifest_path),
        )

    manifest = _load_manifest(manifest_path)
    entries: dict[str, Any] = manifest["entries"]
    target_tools = set(tools) if tools is not None else set(entries.keys())

    restored: list[str] = []
    removed: list[str] = []
    skipped: list[str] = []

    for tool in sorted(list(entries.keys())):
        if tool not in target_tools:
            continue
        rec = entries[tool]
        cfg_path = Path(str(rec.get("config_path") or ""))
        existed_before = bool(rec.get("existed_before"))
        bak_raw = rec.get("backup_path")

        if existed_before:
            bak_path = Path(str(bak_raw)) if bak_raw else None
            if bak_path is not None and bak_path.exists():
                _atomic_write_text(
                    cfg_path, bak_path.read_text(encoding="utf-8")
                )
                restored.append(str(cfg_path))
                entries.pop(tool, None)
            else:
                skipped.append(str(cfg_path))
        else:
            if cfg_path.exists():
                cfg_path.unlink()
                removed.append(str(cfg_path))
            entries.pop(tool, None)

    _atomic_write_text(
        manifest_path,
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
    )
    return InitRollbackResult(
        restored_files=tuple(restored),
        removed_files=tuple(removed),
        skipped_files=tuple(skipped),
        manifest_path=str(manifest_path),
    )


def format_init_preview(result: InitApplyResult) -> str:
    """Render a concise terminal summary of dry-run or applied init actions."""
    header = (
        f"RevLim Init ({'DRY RUN' if result.dry_run else 'APPLIED'}) -> "
        f"{result.proxy_url}"
    )
    lines = [header]
    for item in result.items:
        if item.error:
            status = f"SKIPPED ({item.error})"
        elif item.already_configured:
            status = "ALREADY CONFIGURED"
        elif item.changed:
            status = "WOULD UPDATE" if result.dry_run else "UPDATED"
        else:
            status = "NO CHANGE"
        lines.append(f"  - {item.tool:<12} | {status} | {item.config_path}")
        for warn in item.warnings:
            lines.append(f"      [WARN] {warn}")
        if item.diff:
            lines.append(item.diff.rstrip())
    if result.dry_run and any(i.changed for i in result.items):
        lines.append("Run with `--apply` to write changes with `.revlim.bak` backups.")
    return "\n".join(lines)
