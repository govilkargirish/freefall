"""Where Freefall keeps the user's settings, on every platform.

The settings folder holds the central config (config.toml), the local key
file (.env) and per-project files (projects/*.toml):

  Windows        %APPDATA%\\freefall            (C:\\Users\\you\\AppData\\Roaming\\freefall)
  macOS, Linux   $XDG_CONFIG_HOME/freefall     (~/.config/freefall when unset)

FREEFALL_CONFIG_DIR overrides the folder on any platform. Before this module,
the user config was always ~/.config/freefall/config.toml; on Windows that
folder is still read when %APPDATA%\\freefall has no config.toml, so an
existing setup keeps working.

The .env reader is deliberately small: KEY=VALUE lines, optional `export `,
optional single or double quotes, `#` comments. It never overrides a variable
that is already set in the environment, so a key injected by a secret
manager or the shell always wins over the file.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

CONFIG_DIR_ENV = "FREEFALL_CONFIG_DIR"
ENV_FILE_NAME = ".env"
PROJECTS_DIR_NAME = "projects"

_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def is_windows() -> bool:
    return sys.platform == "win32"


def legacy_config_dir() -> Path:
    """The folder every earlier version read: ~/.config/freefall."""
    return Path.home() / ".config" / "freefall"


def config_dir() -> Path:
    """The user's settings folder (see the module docstring)."""
    override = os.environ.get(CONFIG_DIR_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    if is_windows():
        appdata = os.environ.get("APPDATA", "").strip()
        if appdata:
            return Path(appdata) / "freefall"
        return Path.home() / "AppData" / "Roaming" / "freefall"
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg and Path(xdg).is_absolute():
        return Path(xdg) / "freefall"
    return legacy_config_dir()


def user_config_path() -> Path:
    """The central config.toml. On Windows, a config only in the legacy
    folder is used until one exists in %APPDATA%\\freefall."""
    path = config_dir() / "config.toml"
    if not path.is_file() and is_windows() and not os.environ.get(CONFIG_DIR_ENV, "").strip():
        legacy = legacy_config_dir() / "config.toml"
        if legacy.is_file():
            return legacy
    return path


def projects_dir() -> Path:
    return config_dir() / PROJECTS_DIR_NAME


def default_env_files() -> list[Path]:
    """.env files read at start, first wins per variable: the settings
    folder, then the Freefall source checkout this package runs from (an
    editable install from a clone the user made, never the working
    directory, which may be someone else's repository)."""
    files = [config_dir() / ENV_FILE_NAME]
    checkout = source_checkout()
    if checkout is not None:
        files.append(checkout / ENV_FILE_NAME)
    return files


def source_checkout() -> Path | None:
    """The Freefall clone this package is imported from, if any (src layout:
    <root>/src/freefall/paths.py with <root>/pyproject.toml naming freefall)."""
    root = Path(__file__).resolve().parents[2]
    project = root / "pyproject.toml"
    try:
        text = project.read_text(encoding="utf-8")
    except OSError:
        return None
    if re.search(r'^name\s*=\s*"freefall"', text, re.M) is None:
        return None
    return root


def parse_env(text: str) -> dict[str, str]:
    """KEY=VALUE pairs of a .env file. Bad lines are skipped, never echoed
    (they may hold a key)."""
    out: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        name, sep, value = line.partition("=")
        name = name.strip()
        if not sep or not _NAME.match(name):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        else:
            # An unquoted value ends at a ` #` comment.
            hash_at = value.find(" #")
            if hash_at >= 0:
                value = value[:hash_at].rstrip()
        out[name] = value
    return out


def load_env_files(paths: list[Path], environ: dict[str, str] | None = None) -> list[str]:
    """Set variables from `paths` that are not already set (an empty value
    in the file sets nothing). Returns the names set, never the values; the
    values are registered with the error scrubber (redact.remember_env)."""
    env = os.environ if environ is None else environ
    loaded: list[str] = []
    for path in paths:
        try:
            # Notepad and PowerShell 5.1 may write a BOM.
            text = path.read_bytes().decode("utf-8-sig")
        except (OSError, UnicodeDecodeError):
            continue
        for name, value in parse_env(text).items():
            if not value or env.get(name):
                continue
            env[name] = value
            loaded.append(name)
    if loaded and environ is None:
        from .redact import remember_env

        for name in loaded:
            remember_env(name)
    return loaded


CONFIG_TEMPLATE = """\
# Freefall settings. Never put API keys here: they go in .env next to this file.
# Every setting: README section "Settings, projects and spending".

# Which company plans and checks actions: anthropic (default), openrouter, openai or gemini.
model_provider = "anthropic"

# Paid model calls stop before this month's estimated spend would pass this many
# US dollars. 0 = no limit (usage is still counted). `freefall usage` shows it.
monthly_limit_usd = 20.0

# Name the models yourself (these win over model_provider):
# provider = "anthropic:claude-opus-5-5"
# decider = "structured:anthropic:claude-haiku-5-5"

# Push to talk: Anthropic has no speech-to-text model. The default uses OpenAI
# (OPENAI_API_KEY); a model on this computer needs no key:
# stt = "parakeet:v3"
"""

ENV_TEMPLATE = """\
# Freefall API keys. This file stays on this computer: never commit or share it.
# Variables already set in your environment win over this file.
ANTHROPIC_API_KEY=
# For push-to-talk speech-to-text with the default OpenAI model:
OPENAI_API_KEY=
"""


def init_settings() -> list[tuple[Path, bool]]:
    """Create the settings folder with a config.toml, a .env and projects/,
    never overwriting a file. Returns (path, created) pairs."""
    root = config_dir()
    root.mkdir(parents=True, exist_ok=True)
    projects_dir().mkdir(exist_ok=True)
    out = []
    for name, text, private in (("config.toml", CONFIG_TEMPLATE, False), (ENV_FILE_NAME, ENV_TEMPLATE, True)):
        path = root / name
        try:
            # 0600 for the key file on macOS and Linux; on Windows the file
            # inherits the user-only ACL of %APPDATA%.
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600 if private else 0o644)
        except FileExistsError:
            out.append((path, False))
            continue
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        out.append((path, True))
    return out
