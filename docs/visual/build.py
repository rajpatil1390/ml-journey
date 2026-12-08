"""Build the visual documents with one command, from the repo root:

    python docs/visual/build.py            # study guide, plus the local slides if linkedin/src exists
    python docs/visual/build.py guide      # study guide only

Study guide: docs/visual/study_guide.html (self-contained) -> docs/ML_Journey_Visual_Guide.pdf.
Needs the packages under "Visual guide" in requirements-dev.txt and an installed Edge or Chrome.
The build stops if a page has text that is cut off, overlapping or outside the page.
"""

import base64
import importlib
import sys
from pathlib import Path

from playwright.sync_api import Error, sync_playwright

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SLIDES = ROOT / "linkedin" / "src"  # local only, git-ignored
GUIDE_HTML = HERE / "study_guide.html"
GUIDE_PDF = ROOT / "docs" / "ML_Journey_Visual_Guide.pdf"

DEVANAGARI = "U+0900-097F, U+200C-200D, U+25CC, U+A8E0-A8FF"

# Runs in the browser. Returns a list of layout problems for every .page and .slide.
AUDIT = """
(minFont) => {
  const bad = [];
  document.querySelectorAll('.page, .slide').forEach((page, n) => {
    const P = page.getBoundingClientRect(), say = (m, t) => bad.push(`page ${n + 1}: ${m}: "${t.trim().slice(0, 50)}"`);
    const foot = page.querySelector('.foot');
    const items = [];
    const walk = document.createTreeWalker(page, NodeFilter.SHOW_TEXT);
    while (walk.nextNode()) {
      const node = walk.currentNode;
      if (!node.data.trim()) continue;
      const range = document.createRange(); range.selectNodeContents(node);
      const el = node.parentElement, svg = el.closest('svg');
      let scale = 1;
      if (svg && svg.getScreenCTM()) { const m = (el.ownerSVGElement ? el : el.closest('foreignObject')).getScreenCTM(); scale = Math.hypot(m.a, m.b); }
      const size = parseFloat(getComputedStyle(el).fontSize) * scale;
      if (size < minFont - 0.05) say(`text too small (${size.toFixed(1)}px)`, node.data);
      for (const r of range.getClientRects()) {
        if (r.width < 1) continue;
        const pad = r.height * 0.16;
        items.push({ t: node.data, l: r.left, r: r.right, a: r.top + pad, b: r.bottom - pad, foot: foot && foot.contains(el) });
        if (r.left < P.left + 8 || r.right > P.right - 8 || r.top < P.top || r.bottom > P.bottom) say('outside the page', node.data);
      }
    }
    const limit = foot ? foot.getBoundingClientRect().top : P.bottom;
    page.querySelectorAll('.fig, .ours, .rev, table').forEach(e => { if (e.getBoundingClientRect().bottom > limit - 4) say('box runs into the footer', e.textContent); });
    for (const i of items) if (!i.foot && i.b > limit) say('runs into the footer', i.t);
    for (let i = 0; i < items.length; i++) for (let j = i + 1; j < items.length; j++) {
      const A = items[i], B = items[j];
      if (Math.min(A.r, B.r) - Math.max(A.l, B.l) > 2 && Math.min(A.b, B.b) - Math.max(A.a, B.a) > 2) say('overlaps "' + B.t.trim().slice(0, 30) + '"', A.t);
    }
    page.querySelectorAll('.node').forEach(d => {
      const c = d.firstElementChild;
      if (c.offsetHeight > d.clientHeight - 4 || c.scrollWidth > d.clientWidth) say('box too small', d.textContent);
    });
    const tryBox = page.querySelector('.page .try');
    if (tryBox && tryBox.previousElementSibling.getBoundingClientRect().bottom > tryBox.getBoundingClientRect().top - 6) say('text runs into the link box', '');
  });
  return bad;
}
"""


def stylesheet(extra=""):
    """theme.css with the bundled fonts embedded."""
    faces = ""
    for font in sorted((HERE / "fonts").glob("*.woff2")):
        family, weight = font.stem.split("-")
        data = base64.b64encode(font.read_bytes()).decode()
        family = {"Inter": "Inter", "NotoSansDevanagari": "Noto Sans Devanagari"}[family]
        weight = {"Inter400": "400", "Inter600": "600", "Inter800": "700 800"}.get(
            family + weight, "400" if weight == "400" else "600 800"
        )
        scope = f"unicode-range:{DEVANAGARI};" if "Devanagari" in family else ""
        faces += f'@font-face{{font-family:"{family}";font-weight:{weight};{scope}src:url(data:font/woff2;base64,{data}) format("woff2")}}\n'
    return (HERE / "theme.css").read_text(encoding="utf-8").replace("/*FONTS*/", faces) + extra


def document(title, body, css, size):
    return (
        f'<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<title>{title}</title>\n'
        f"<style>\n{css}\n@page {{ size: {size}; margin: 0; }}\n</style>\n</head>\n<body>\n{body}\n</body>\n</html>\n"
    )


def launch(playwright):
    for channel in ("msedge", "chrome", None):
        try:
            return playwright.chromium.launch(channel=channel)
        except Error:
            continue
    sys.exit(
        "No browser found. Install Edge or Chrome, or run: python -m playwright install chromium"
    )


def render(browser, html, pdf, width, height, min_font, png_dir=None):
    """Audit the layout, then write the PDF (and one PNG per slide)."""
    tab = browser.new_page(viewport={"width": width, "height": height})
    tab.set_content(html)
    tab.evaluate("document.fonts.ready")
    problems = tab.evaluate(AUDIT, min_font)
    if problems:
        print(f"{pdf.name}: {len(problems)} layout problems", *problems, sep="\n  ")
    pdf.parent.mkdir(parents=True, exist_ok=True)
    tab.pdf(
        path=pdf,
        width=f"{width}px",
        height=f"{height}px",
        print_background=True,
        prefer_css_page_size=True,
        tagged=True,
        outline=True,
    )
    count = tab.locator(".page, .slide").count()
    if png_dir:
        png_dir.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            tab.locator(".slide").nth(i).screenshot(
                path=png_dir / f"{pdf.stem.removesuffix('_carousel')}_{i + 1:02d}.png"
            )
    tab.close()
    print(f"{pdf.relative_to(ROOT).as_posix()}: {count} pages")
    return len(problems)


def build_guide(browser):
    """Pages come from guide/*.py. A part that is not there yet is simply left out."""
    parts = {}
    for name in ("foundations", "raj", "bhavesh"):
        if (HERE / "guide" / f"{name}.py").exists():
            parts[name] = importlib.import_module(f"guide.{name}")
    if "foundations" not in parts:
        print("docs/visual/guide/foundations.py is missing: no study guide to build")
        return 0
    spreads = {}
    for name in ("raj", "bhavesh"):
        if name in parts:
            spreads.update(parts[name].SPREADS)
    revision = [parts[n].REVISION for n in ("raj", "bhavesh") if n in parts]
    pages = parts["foundations"].assemble(dict(sorted(spreads.items())), revision)
    html = "\n".join(p.replace("@PAGE@", str(i)) for i, p in enumerate(pages, 1))
    html = document("ML Journey: the visual guide", html, stylesheet(), "A4")
    GUIDE_HTML.write_text(html, encoding="utf-8", newline="\n")
    return render(browser, html, GUIDE_PDF, 794, 1122, 11)


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else "all"
    sys.path.insert(0, str(HERE))
    with sync_playwright() as playwright:
        browser = launch(playwright)
        problems = build_guide(browser) if only in ("all", "guide") else 0
        if only in ("all", "slides") and (SLIDES / "slides.py").exists():
            sys.path.insert(0, str(SLIDES))
            problems += importlib.import_module("slides").build(
                browser, render, document, stylesheet
            )
        browser.close()
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
