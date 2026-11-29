"""
Packs an exported model + the JS engine + the UI into ONE self-contained HTML file
that works offline (open it straight from disk; no server, no network).

  python demo/build_demo.py --export export/mini --bench runs/bench.json --out Pocket.html
"""

import argparse
import base64
from pathlib import Path

HERE = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", required=True)
    parser.add_argument("--bench", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    export = Path(args.export)
    meta = (export / "pocket.json").read_text()
    weights = base64.b64encode((export / "pocket.bin").read_bytes()).decode("ascii")
    bench = Path(args.bench).read_text()
    engine = (HERE / "pocket.js").read_text()
    for name, text in (("meta", meta), ("bench", bench), ("engine", engine)):
        assert "</script" not in text.lower(), f"{name} would close its <script> tag early"

    html = (HERE / "template.html").read_text()
    for placeholder, value in (("__META__", meta), ("__BENCH__", bench), ("__ENGINE__", engine), ("__WEIGHTS__", weights)):
        assert html.count(placeholder) == 1, placeholder
        html = html.replace(placeholder, value)
    Path(args.out).write_text(html, encoding="utf-8")
    print(f"wrote {args.out} ({len(html.encode()) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
