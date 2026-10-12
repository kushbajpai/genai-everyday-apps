"""Wrap web/index.html in the same document skeleton the claude.ai Artifact publisher adds,
producing web/_local.html for local development and browser tests."""
import pathlib

web = pathlib.Path(__file__).resolve().parent.parent / "web"
src = (web / "index.html").read_text(encoding="utf-8")
skeleton = ('<!doctype html><html><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"></head><body>')
(web / "_local.html").write_text(skeleton + src + "</body></html>", encoding="utf-8")
print("Wrote", web / "_local.html")
