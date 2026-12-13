"""Generate portable PNG copies of README SVGs and update image references.

Run from any directory with Python 3 and CairoSVG installed.
Original SVGs and all surrounding README text are preserved.
"""
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import cairosvg

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
PATTERN = re.compile(r"(!\[[^\]]*\]\()(docs/graphics/[^)\n]+)\.(svg|png)(\))")


def main():
    original = README.read_text(encoding="utf-8")
    matches = list(PATTERN.finditer(original))
    if not matches:
        raise RuntimeError("No local diagram references found")
    # Validate and convert every source before updating README.
    for match in matches:
        source = ROOT / (match.group(2) + ".svg")
        target = source.with_suffix(".png")
        if not source.is_file() or not source.is_relative_to(ROOT / "docs/graphics"):
            raise ValueError(f"Missing or invalid SVG: {source}")
        if ET.parse(source).getroot().tag != "{http://www.w3.org/2000/svg}svg":
            raise ValueError(f"Invalid SVG root: {source}")
        data = cairosvg.svg2png(url=str(source), output_width=1200)
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"Invalid PNG: {source}")
        target.write_bytes(data)
    updated = PATTERN.sub(lambda m: m.group(1) + m.group(2) + ".png" + m.group(4), original)
    README.write_text(updated, encoding="utf-8")
    print(f"Rendered {len(matches)} diagram references to PNG")


if __name__ == "__main__":
    main()
