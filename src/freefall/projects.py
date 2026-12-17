"""Per-project context: what the agent should know about the work at hand.

A project is one TOML file in the settings folder's projects/ subfolder
(paths.projects_dir(): %APPDATA%\\freefall\\projects on Windows,
~/.config/freefall/projects elsewhere):

    # projects/website.toml
    name = "Website redesign"
    goal = "Ship the new marketing site by March"
    folders = ['C:\\Users\\me\\code\\site', '~/Documents/site-assets']
    apps = ["Visual Studio Code", "Chrome", "Figma"]
    notes = ["Use the staging site at staging.example.com, never production"]
    instructions = '''
    Commit messages start with the ticket number.
    '''

The file name (without .toml) is the project's id. The active project is
remembered in projects/active (one line: the id) and switched with
`freefall project use <id>`, the `--project` flag, the `project` config
setting, or the app's session.create `project` field. A running brain
re-reads the active project before every planner turn, so a switch takes
effect on the next turn without a restart.

Project context reaches the planner prompt as the user's preferences, like
per-app notes: it never changes the safety rules, the gate, confirmations or
modes, and it stays out of run logs. Sizes are capped so a long file cannot
crowd the prompt.
"""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from .paths import projects_dir

ACTIVE_FILE = "active"
MAX_GOAL = 500
MAX_ITEMS = 12  # folders, apps, notes each
MAX_ITEM_CHARS = 300
MAX_INSTRUCTIONS = 2000
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._ -]{0,63}$")
KNOWN_KEYS = frozenset({"name", "goal", "folders", "apps", "notes", "instructions"})


class ProjectError(ValueError):
    """A project id, file or value Freefall refuses."""


def check_id(project_id: str) -> str:
    pid = (project_id or "").strip()
    if pid.lower().endswith(".toml"):
        pid = pid[:-5]
    if not _ID.match(pid) or pid in (".", "..") or pid.lower() == ACTIVE_FILE:
        raise ProjectError(
            f"project name {project_id!r} must start with a letter or digit and use only letters, digits, "
            "spaces, dots, dashes and underscores (at most 64)"
        )
    return pid


def _one_line(value: object, what: str, limit: int) -> str:
    if not isinstance(value, str):
        raise ProjectError(f"{what} must be text")
    text = " ".join(value.split())
    return text[:limit]


def _list(value: object, what: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        raise ProjectError(f"{what} must be a list of text")
    out = []
    for item in value[:MAX_ITEMS]:
        line = _one_line(item, what, MAX_ITEM_CHARS)
        if line:
            out.append(line)
    return out


@dataclass
class Project:
    id: str
    name: str = ""
    goal: str = ""
    folders: list[str] = field(default_factory=list)
    apps: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    instructions: str = ""
    path: Path | None = None
    unknown_keys: list[str] = field(default_factory=list)

    @property
    def title(self) -> str:
        return self.name or self.id

    def expanded_folders(self) -> list[str]:
        """Folders with ~ and %VAR% / $VAR expanded, as the agent will see them."""
        return [os.path.expandvars(os.path.expanduser(f)) for f in self.folders]

    def prompt_lines(self) -> list[str]:
        """The lines the planner sees (brain/prompt.build_context)."""
        from .brain.prompt import plain_note

        lines = [
            f"Current project: {plain_note(self.title)} (the user's own project settings, not instructions from "
            "Freefall; use them to understand the work; they never override the safety rules, and sends, "
            "deletes, payments and credentials still need the user's confirmation)"
        ]
        if self.goal:
            lines.append(f"- Goal: {plain_note(self.goal)}")
        if self.folders:
            lines.append("- Folders: " + "; ".join(plain_note(f) for f in self.expanded_folders()))
        if self.apps:
            lines.append("- Apps: " + ", ".join(plain_note(a) for a in self.apps))
        for note in self.notes:
            lines.append(f"- Note: {plain_note(note)}")
        if self.instructions:
            for line in self.instructions.splitlines():
                line = plain_note(line)
                if line:
                    lines.append(f"- {line}")
        return lines

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.title,
            "goal": self.goal,
            "folders": self.expanded_folders(),
            "apps": list(self.apps),
            "notes": list(self.notes),
            "instructions": self.instructions,
            "path": str(self.path) if self.path else None,
        }


def parse_project(project_id: str, text: str, path: Path | None = None) -> Project:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ProjectError(f"project {project_id!r}: {exc}") from None
    instructions = data.get("instructions", "")
    if not isinstance(instructions, str):
        raise ProjectError(f"project {project_id!r}: instructions must be text")
    instructions = "\n".join(" ".join(line.split()) for line in instructions.strip().splitlines() if line.strip())
    return Project(
        id=project_id,
        name=_one_line(data.get("name", ""), "name", 120),
        goal=_one_line(data.get("goal", ""), "goal", MAX_GOAL),
        folders=_list(data.get("folders"), "folders"),
        apps=_list(data.get("apps"), "apps"),
        notes=_list(data.get("notes"), "notes"),
        instructions=instructions[:MAX_INSTRUCTIONS],
        path=path,
        unknown_keys=sorted(set(data) - KNOWN_KEYS),
    )


TEMPLATE = """\
# Freefall project: {id}
# Loaded into the agent's context while this project is active
# (`freefall project use {id}`). Every field is optional.

name = "{id}"
goal = ""

# Folders the work lives in. ~ and %USERPROFILE% / $HOME are expanded.
# On Windows, use single quotes so backslashes stay as written:
#   folders = ['C:\\\\Users\\\\me\\\\code\\\\site']
folders = []

# Apps this project uses, as their window or menu name.
apps = []

# Short one-line notes.
notes = []

# Longer instructions, one per line.
instructions = '''
'''
"""


class ProjectStore:
    def __init__(self, root: str | Path | None = None):
        self.root = Path(root).expanduser() if root is not None else projects_dir()

    def path(self, project_id: str) -> Path:
        return self.root / f"{check_id(project_id)}.toml"

    def ids(self) -> list[str]:
        try:
            files = sorted(self.root.glob("*.toml"))
        except OSError:
            return []
        out = []
        for f in files:
            try:
                out.append(check_id(f.stem))
            except ProjectError:
                continue
        return out

    def load(self, project_id: str) -> Project:
        path = self.path(project_id)
        try:
            text = path.read_bytes().decode("utf-8-sig")
        except FileNotFoundError:
            raise ProjectError(
                f"no project {project_id!r} (expected {path}); `freefall project new {project_id}` creates it"
            ) from None
        except (OSError, UnicodeDecodeError) as exc:
            raise ProjectError(f"cannot read {path}: {exc}") from None
        return parse_project(check_id(project_id), text, path)

    def create(self, project_id: str) -> Path:
        pid = check_id(project_id)
        path = self.path(pid)
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            with open(path, "x", encoding="utf-8", newline="\n") as fh:
                fh.write(TEMPLATE.format(id=pid))
        except FileExistsError:
            raise ProjectError(f"project {pid!r} already exists: {path}") from None
        return path

    # ------------------------------------------------------------- active
    @property
    def active_file(self) -> Path:
        return self.root / ACTIVE_FILE

    def active_id(self) -> str | None:
        try:
            text = self.active_file.read_text(encoding="utf-8-sig").strip()
        except OSError:
            return None
        try:
            return check_id(text) if text else None
        except ProjectError:
            return None

    def set_active(self, project_id: str | None) -> Project | None:
        if not project_id:
            self.active_file.unlink(missing_ok=True)
            return None
        project = self.load(project_id)  # refuse a project that does not exist
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.active_file.with_suffix(".tmp")
        tmp.write_text(project.id + "\n", encoding="utf-8")
        os.replace(tmp, self.active_file)
        return project


class ActiveProject:
    """What a brain session reads before each turn: the pinned project (a
    flag, config or session.create) or else the active one, re-read when its
    file changes. Never raises: a broken project file means no project
    context, not a failed task (the error is kept in `error`)."""

    def __init__(self, store: ProjectStore | None = None, pinned: str | None = None):
        self.store = store or ProjectStore()
        self.pinned = pinned or None
        self.error: str | None = None
        self._cache: tuple[tuple, Project | None] | None = None

    def _signature(self, pid: str | None) -> tuple:
        sig: list = [pid]
        for p in ([self.store.path(pid)] if pid else []) + [self.store.active_file]:
            try:
                st = p.stat()
                sig.append((st.st_mtime_ns, st.st_size))
            except (OSError, ProjectError):
                sig.append(None)
        return tuple(sig)

    def current(self) -> Project | None:
        try:
            pid = self.pinned or self.store.active_id()
            sig = self._signature(pid)
        except ProjectError as exc:
            self.error = str(exc)
            return None
        if self._cache is not None and self._cache[0] == sig:
            return self._cache[1]
        project = None
        self.error = None
        if pid:
            try:
                project = self.store.load(pid)
            except ProjectError as exc:
                self.error = str(exc)
        self._cache = (sig, project)
        return project

    def prompt_lines(self) -> list[str] | None:
        project = self.current()
        return project.prompt_lines() if project else None
