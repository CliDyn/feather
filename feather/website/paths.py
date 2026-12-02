# SPDX-FileCopyrightText: 2026 feather contributors
# SPDX-License-Identifier: BSD-3-Clause
"""Keep file-system paths of the HPC system out of the public website.

Provenance records the absolute path of every input (e.g. colleagues'
``/work/<project>/<user>/…`` directories).  The records keep them, since
``feather verify`` needs them, but the dashboard shows them in public form:

* a path under a prefix listed in ``website.path_aliases`` is shown as the
  alias label followed by the rest of the path;
* any other path is reduced to its last component;
* ``website.show_paths: true`` turns all of this off (internal sites).

Two layers apply it: the ``public_path`` template filter on the fields that
are paths (Inputs, events file), and :meth:`PathRedactor.redact_text` over
each rendered page, which catches paths inside free text (error messages,
method notes, LLM analyses).  With ``website.strict_paths: true`` a path in
free text is an error instead of being redacted.
"""

from __future__ import annotations

import html
import logging
import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

#: Top-level directories treated as private when no ``private_path_roots``
#: is configured.  Levante: /work, /pool, /scratch, /home.
DEFAULT_PRIVATE_ROOTS = ("work", "pool", "scratch", "home")

_PATH_CHARS = r"[^\s<>\"'`,;()\[\]{}|]"


def load_aliases(spec) -> dict[str, str]:
    """``website.path_aliases``: a mapping, or a YAML file holding one.

    A relative file path is looked up in the working directory, then under
    ``$FEATHER_ROOT`` (set to ``/opt/feather`` in the container), then in the
    source tree of an editable install, so ``configs/…`` works from anywhere.
    A missing file is an error: silently showing no aliases would be safe
    but would hide the misconfiguration.
    """
    if not spec:
        return {}
    if isinstance(spec, Mapping):
        return dict(spec)
    path = Path(spec)
    if not path.is_absolute() and not path.exists():
        bases = [os.environ.get("FEATHER_ROOT"),
                 Path(__file__).resolve().parents[2]]
        for base in filter(None, bases):
            if (Path(base) / spec).exists():
                path = Path(base) / spec
                break
        else:
            raise FileNotFoundError(
                f"website.path_aliases file not found: {spec} (looked in "
                f"the working directory and {', '.join(map(str, filter(None, bases)))})"
            )
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, Mapping):
        raise ValueError(f"{path}: path aliases must be a mapping")
    return {str(k): str(v) for k, v in data.items()}


class PrivatePathError(RuntimeError):
    """A private path was found in free text with ``strict_paths`` set."""


class PathRedactor:
    """Rewrite private absolute paths into their public form."""

    def __init__(
        self,
        aliases: Mapping[str, str] | None = None,
        roots: Iterable[str] | None = None,
        enabled: bool = True,
        strict: bool = False,
    ) -> None:
        self.enabled = enabled
        self.strict = strict
        # Longest prefix first, so nested aliases win over their parents.
        self.aliases = sorted(
            ((p.rstrip("/"), str(lbl)) for p, lbl in (aliases or {}).items()
             if p and p.rstrip("/")),
            key=lambda kv: len(kv[0]),
            reverse=True,
        )
        roots = tuple(r.strip("/") for r in (roots or DEFAULT_PRIVATE_ROOTS)
                      if r.strip("/"))
        alt = "|".join(re.escape(r) for r in roots)
        # Not preceded by a path/URL character: skips "https://host/work/…"
        # and relative paths like "figures/work/x.png".
        self._pattern = re.compile(
            rf"(?<![\w.:/~-])/(?:{alt})(?=/|\b){_PATH_CHARS}*"
        ) if roots else None

    @classmethod
    def from_website_config(cls, ws: Mapping | None) -> "PathRedactor":
        ws = ws or {}
        return cls(
            aliases=load_aliases(ws.get("path_aliases")),
            roots=ws.get("private_path_roots"),
            enabled=not ws.get("show_paths", False),
            strict=bool(ws.get("strict_paths", False)),
        )

    # ── single paths ──────────────────────────────────────────────────

    def public_path(self, path) -> str:
        """Public form of *path* (any string; non-private input unchanged)."""
        if path is None:
            return ""
        text = str(path)
        if not self.enabled:
            return text
        # A field may hold several paths or a path plus text.
        if self._pattern is None:
            return text
        return self._pattern.sub(lambda m: self._public(m.group(0)), text)

    def _public(self, path: str) -> str:
        # Trailing sentence punctuation is not part of the path.
        stripped = path.rstrip(".:")
        tail = path[len(stripped):]
        for prefix, label in self.aliases:
            if stripped == prefix or stripped.startswith(prefix + "/"):
                rest = stripped[len(prefix):]
                return f"{label}{rest}{tail}"
        parts = [p for p in stripped.split("/") if p]
        name = parts[-1] if len(parts) > 1 else ""
        return (f"…/{name}" if name else "…") + tail

    # ── whole pages ───────────────────────────────────────────────────

    def find(self, text: str) -> list[str]:
        """Private paths in *text*."""
        if self._pattern is None:
            return []
        return self._pattern.findall(text)

    def redact_text(self, text: str, where: str = "") -> tuple[str, int]:
        """Redact private paths in rendered HTML *text*.

        Labels are HTML-escaped, since *text* is already markup.  Returns
        the new text and the number of paths replaced.  Raises
        :class:`PrivatePathError` in strict mode when any are found.
        """
        if not self.enabled or self._pattern is None:
            return text, 0
        found = self.find(text)
        if not found:
            return text, 0
        if self.strict:
            sample = ", ".join(sorted(set(found))[:3])
            raise PrivatePathError(
                f"{len(found)} private path(s) in {where or 'page'} "
                f"(e.g. {sample}); set website.path_aliases, remove them, "
                "or unset website.strict_paths"
            )
        new = self._pattern.sub(
            lambda m: html.escape(self._public(html.unescape(m.group(0))),
                                  quote=False),
            text,
        )
        return new, len(found)
