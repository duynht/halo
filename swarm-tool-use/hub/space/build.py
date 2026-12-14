"""Builds index.html for the Space from swarm-tool-use/WRITEUP.md: the page renders the markdown in the browser."""

import html
from pathlib import Path

here = Path(__file__).resolve().parent
writeup = (here.parents[1] / "WRITEUP.md").read_text()
page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Teaching Gemma 4 to lead a swarm of subagents with Halo</title>
<style>
body {{ max-width: 860px; margin: 2rem auto; padding: 0 1rem; font: 16px/1.6 system-ui, sans-serif; color: #1a1a1a; }}
table {{ border-collapse: collapse; margin: 1rem 0; font-size: 14px; }}
th, td {{ border: 1px solid #ccc; padding: 4px 8px; text-align: left; vertical-align: top; }}
code {{ background: #f3f3f3; padding: 1px 4px; border-radius: 3px; }}
pre {{ background: #f3f3f3; padding: 12px; overflow-x: auto; }}
pre code {{ padding: 0; }}
</style>
<script src="https://cdn.jsdelivr.net/npm/marked@12/marked.min.js"></script>
</head>
<body>
<div id="content"></div>
<script id="source" type="text/markdown">{html.escape(writeup)}</script>
<script>
const source = document.getElementById("source").textContent;
const decoded = new DOMParser().parseFromString(source, "text/html").documentElement.textContent;
document.getElementById("content").innerHTML = marked.parse(decoded);
</script>
</body>
</html>
"""
(here / "index.html").write_text(page)
