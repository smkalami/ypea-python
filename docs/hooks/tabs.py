"""Show each Python code block next to its MATLAB version, as two tabs.

The MATLAB blocks, outputs and figures are in docs/snippets/ (copied by tools/import_snippets.py),
listed in docs/snippets/index.json by page and by the position of the Python block on the page.
The Markdown sources stay as they are. Any mismatch between a page and the index fails the build.
"""

import json
import posixpath
import re
from pathlib import Path

SNIPPETS = Path(__file__).resolve().parent.parent / "snippets"
# the same pattern as tests/test_examples.py, so both count the same blocks
FENCE = re.compile(r"^```python\n(.*?)^```\n", re.M | re.S)
OUTPUT = re.compile(r"\n*```text\n.*?^```\n", re.M | re.S)

_index = None


def _entries():
    global _index
    if _index is None:
        _index = {}
        if (SNIPPETS / "index.json").exists():
            for entry in json.loads((SNIPPETS / "index.json").read_text(encoding="utf-8")):
                _index.setdefault(entry["page"], []).append(entry)
    return _index


def _indent(text):
    return "".join("    " + line if line.strip() else line for line in text.splitlines(keepends=True))


def _matlab(entry, page_dir):
    folder = SNIPPETS / entry["page"]
    code = (folder / f"{entry['block']}.m").read_text(encoding="utf-8").rstrip() + "\n"
    out = (folder / f"{entry['block']}.txt").read_text(encoding="utf-8").rstrip()
    parts = []
    if entry.get("differs"):
        parts.append(f"*Differs from Python: {entry['differs']}.*\n\n")
    parts.append(f"```matlab\n{code}```\n")
    if out:
        parts.append(f"\n```text\n{out}\n```\n")
    if (folder / f"{entry['block']}.png").exists():
        src = posixpath.relpath(f"snippets/{entry['page']}/{entry['block']}.png", page_dir or ".")
        parts.append(f"\n![MATLAB figure]({src})\n")
    return "".join(parts)


def on_page_markdown(markdown, page, config, files):
    name = page.file.src_uri[:-3]  # guide/problems.md -> guide/problems
    entries = _entries().get(name)
    if not entries:
        return markdown
    blocks = list(FENCE.finditer(markdown))
    if len(blocks) != len(entries):
        raise ValueError(f"{name}: {len(blocks)} Python blocks, but the snippet index lists {len(entries)}")
    page_dir = posixpath.dirname(page.file.src_uri)
    for match, entry in reversed(list(zip(blocks, entries, strict=True))):
        first = next(line for line in match.group(1).splitlines() if line.strip())
        if first.strip() != entry["python_first_line"].strip():
            raise ValueError(f"{name} block {entry['python_index']}: starts with {first!r}, "
                             f"the snippet index expects {entry['python_first_line']!r}")
        if "skip" in entry:
            continue
        end = match.end()
        output = OUTPUT.match(markdown, end)
        if output:
            end = output.end()
        python = markdown[match.start():end].strip("\n") + "\n"
        tabs = (f'=== "Python"\n\n{_indent(python)}\n'
                f'=== "MATLAB"\n\n{_indent(_matlab(entry, page_dir))}\n')
        markdown = markdown[:match.start()] + tabs + markdown[end:]
    return markdown
