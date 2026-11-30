"""Matching URIs against RFC 6570 URI templates."""

from __future__ import annotations

import re
from urllib.parse import unquote

_EXPRESSION = re.compile(r"\{([^}]*)\}")
_VARNAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*", re.ASCII)


class UriTemplate:
    """A URI template supporting simple (``{var}``) and reserved (``{+var}``) expansion.

    Simple variables match one path segment; reserved variables may span ``/``.
    """

    # shortcut: only levels 1-2 of RFC 6570 without lists; add operators if servers need them.

    __slots__ = ("_regex", "template", "variables")

    def __init__(self, template: str) -> None:
        self.template = template
        self.variables: list[str] = []
        pattern: list[str] = []
        pos = 0
        for match in _EXPRESSION.finditer(template):
            literal = template[pos : match.start()]
            if "}" in literal:
                raise ValueError(f"malformed URI template {template!r}")
            pattern.append(re.escape(literal))
            expr = match.group(1)
            reserved = expr.startswith("+")
            name = expr[1:] if reserved else expr
            if not _VARNAME.fullmatch(name):
                raise ValueError(f"unsupported URI template expression {{{expr}}} in {template!r}")
            if name in self.variables:
                raise ValueError(f"duplicate URI template variable {name!r} in {template!r}")
            self.variables.append(name)
            pattern.append(f"(?P<{name}>.+?)" if reserved else f"(?P<{name}>[^/?#]+?)")
            pos = match.end()
        pattern.append(re.escape(template[pos:]))
        if "{" in template[pos:] or "}" in template[pos:]:
            raise ValueError(f"malformed URI template {template!r}")
        self._regex = re.compile("".join(pattern))

    @property
    def is_template(self) -> bool:
        return bool(self.variables)

    def match(self, uri: str) -> dict[str, str] | None:
        """Return the variables of ``uri`` if it matches, else ``None``."""
        m = self._regex.fullmatch(uri)
        return None if m is None else {k: unquote(v) for k, v in m.groupdict().items()}
