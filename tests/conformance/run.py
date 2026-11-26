"""Run the MCP conformance suite's 2026-07-28 requirement set against MCPico.

Needs Node.js (for npx). The suite version is pinned so results are reproducible.
Starts ``server.py``, runs the server and client legs, and reports every scenario as
required, deprecated (required by the suite but depending on a feature the revision
deprecates; see ``baseline.yml``) or optional (not scored), as the suite's frozen
requirement set classifies it. Exits non-zero on any unexpected result.

usage: uv run python tests/conformance/run.py [server] [client]
"""

import json
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import cast

SUITE = "@modelcontextprotocol/conformance@0.2.0-alpha.12"
REVISION = "2026-07-28"
HERE = Path(__file__).parent
BASELINE = HERE / "baseline.yml"

RESULT = re.compile(r"^([✓✗]) (\S+): (\d+) passed, (\d+) failed")


def suite(leg: str, target: list[str], out: Path) -> tuple[int, str]:
    command = [npx(), "-y", SUITE, leg, *target, "--requirements", REVISION]
    command += ["--expected-failures", str(BASELINE), "-o", str(out / leg)]
    done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
    output = done.stdout + done.stderr
    (out / f"{leg}.txt").write_text(output, encoding="utf-8")
    return done.returncode, output


def npx() -> str:
    path = shutil.which("npx")
    if path is None:
        sys.exit("npx not found: install Node.js")
    return path


def not_scored(out: Path) -> dict[str, str]:
    """Scenarios the suite's frozen requirement set runs but does not score, and why."""
    # npx puts the package's bin directory first on PATH; find the package from there.
    script = out / "locate.js"
    script.write_text(
        "const p = require('path');\n"
        "const bin = process.env.PATH.split(p.delimiter)[0];\n"
        "const pkg = '@modelcontextprotocol/conformance/package.json';\n"
        "console.log(p.dirname(require.resolve(pkg, {paths: [p.join(bin, '..')]})));\n",
        encoding="utf-8",
    )
    command = [npx(), "-y", "--package", SUITE, "-c", f"node {script.as_posix()}"]
    done = subprocess.run(command, capture_output=True, check=True)
    package = Path(done.stdout.decode().strip().splitlines()[-1])
    text = (package / "requirements" / f"{REVISION}.yaml").read_text(encoding="utf-8")
    entries = re.findall(r"- scenario: (\S+)\s+leg: \S+\s+reason: (\S+)", text)
    return dict(entries)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def serve_and_run(out: Path) -> tuple[int, str]:
    port = free_port()
    server = subprocess.Popen([sys.executable, str(HERE / "server.py"), str(port)])
    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                if time.monotonic() > deadline or server.poll() is not None:
                    sys.exit("the conformance server did not start")
                time.sleep(0.2)
        return suite("server", ["--url", f"http://127.0.0.1:{port}/mcp"], out)
    finally:
        server.terminate()
        server.wait()


def deprecated() -> dict[str, str]:
    """Baseline entries and their reasons."""
    entries: dict[str, str] = {}
    for line in BASELINE.read_text(encoding="utf-8").splitlines():
        if m := re.match(r"\s*- (\S+)\s*# deprecated: (.+)", line):
            entries[m.group(1)] = m.group(2)
    return entries


def failed_checks(out: Path, leg: str) -> dict[str, list[str]]:
    """Failing check ids per scenario, from the suite's result files."""
    failed: dict[str, list[str]] = {}
    for path in (out / leg).rglob("checks.json"):
        folder = path.parent.relative_to(out / leg).as_posix()
        scenario = re.sub(r"-\d{4}-\d\d-\d\dT[\d-]+Z$", "", folder).removeprefix("server-")
        checks = cast(list[dict[str, str]], json.loads(path.read_text(encoding="utf-8")))
        failed[scenario] = [
            f"{c['id']} ({c['status'].lower()})"
            for c in checks
            if c["status"] in ("FAILURE", "WARNING")
        ]
    return failed


def report(leg: str, output: str, optional: dict[str, str], out: Path) -> None:
    results = {m.group(2): m.group(1) == "✓" for m in map(RESULT.match, output.splitlines()) if m}
    expected = deprecated()
    checks = failed_checks(out, leg)
    groups: dict[str, list[str]] = {}
    for name, passed in results.items():
        if name in optional:
            group, note = "optional (not scored)", optional[name]
        elif name in expected:
            group, note = "deprecated (expected to fail)", expected[name]
        else:
            group, note = "required", ""
        verdict = "passed" if passed else "FAILED"
        lines = [f"{name}  {note}".rstrip()]
        if group == "required":
            for check in checks.get(name, []):
                reason = expected.get(f"{name}:{check.split()[0]}")
                lines.append(
                    f"      - {check}" + (f"  deprecated: {reason}" if reason is not None else "")
                )
        groups.setdefault(f"{group}, {verdict}", []).extend(lines)
    print(f"\n== {leg} leg ({len(results)} scenarios)")
    for title in sorted(groups):
        print(f"  {title}: {sum(not line.startswith(' ') for line in groups[title])}")
        for line in groups[title]:
            print(f"    {line}")


def main() -> None:
    legs = sys.argv[1:] or ["server", "client"]
    out = Path(tempfile.mkdtemp(prefix="mcpico-conformance-"))
    optional = not_scored(out)
    status = 0
    for leg in legs:
        if leg == "server":
            code, output = serve_and_run(out)
        else:
            client = f'"{sys.executable}" "{HERE / "client.py"}"'
            code, output = suite("client", ["--command", client], out)
        report(leg, output, optional, out)
        print(f"  suite exit code: {code}")
        status = status or code
    print(f"\nfull results: {out}")
    sys.exit(status)


if __name__ == "__main__":
    main()
