"""Building blocks for the visual documents: icons, flow diagrams, bar charts, QR codes, legend.

Everything returns an HTML or SVG string. Colours come from theme.css through CSS variables,
so a diagram takes the colour of the ML type class (t-reg, t-cls, ...) it sits in.
"""

import re

import qrcode

REPO = "https://github.com/rajpatil1390/ml-journey"

# CSS class, name
TYPES = [
    ("reg", "Regression"),
    ("cls", "Classification"),
    ("clu", "Clustering"),
    ("nlp", "NLP"),
    ("ts", "Time series"),
    ("rl", "Reinforcement learning"),
    ("rai", "Responsible AI"),
]

# module: (name, type class, owner, live app, folder)
PROJECTS = {
    "02": (
        "Pumpkin Price Predictor",
        "reg",
        "Raj Patil",
        "https://ml-journey-pumpkin.streamlit.app/",
        "02-regression",
    ),
    "03": (
        "Fasal Salah",
        "cls",
        "Bhavesh Patil",
        "https://fasal-salah.streamlit.app/",
        "03-web-app",
    ),
    "04": (
        "Desi Dish Detective",
        "cls",
        "Raj Patil",
        "https://desi-dish-detective.streamlit.app/",
        "04-classification",
    ),
    "05": (
        "Lata Sur Sangam",
        "clu",
        "Bhavesh Patil",
        "https://lata-sur-sangam.streamlit.app/",
        "05-clustering",
    ),
    "06": (
        "Review Radar",
        "nlp",
        "Raj Patil",
        "https://review-radar-india.streamlit.app/",
        "06-nlp",
    ),
    "07": (
        "Urja Drishti",
        "ts",
        "Bhavesh Patil",
        "https://urja-drishti.streamlit.app/",
        "07-timeseries",
    ),
    "08": (
        "Dabbawala Q",
        "rl",
        "Raj Patil",
        "https://dabbawala-q.streamlit.app/",
        "08-reinforcement",
    ),
    "09": (
        "Nyay Lens",
        "rai",
        "Bhavesh Patil",
        "https://nyay-lens.streamlit.app/",
        "09-real-world",
    ),
}


def short_url(url):
    return re.sub(r"^https://|/$", "", url)


def type_name(key):
    return dict(TYPES)[key]


def legend(keys=None, saffron=False):
    """Colour legend: one swatch per ML type, plus saffron for the India track."""
    spans = [
        f'<span class="t-{k}"><i></i>{name}</span>'
        for k, name in TYPES
        if keys is None or k in keys
    ]
    if saffron:
        spans.append('<span><i class="saffron"></i>India track</span>')
    return f'<div class="legend">{"".join(spans)}</div>'


# ---- Icons: flat, two tones, 100 x 100. `a` is the main fill, `b` the detail. ----

ICONS = {
    "02": '<path d="M45 22q-2-12 7-19l9 6q-7 4-6 13z" fill="{a}"/><ellipse cx="26" cy="58" rx="20" ry="28" fill="{a}"/><ellipse cx="74" cy="58" rx="20" ry="28" fill="{a}"/><ellipse cx="50" cy="58" rx="21" ry="31" fill="{a}" stroke="{b}" stroke-width="4"/>',
    "03": '<path d="M47 84V46h6v38z" fill="{a}"/><path d="M48 54C20 56 12 38 12 22c24-1 37 10 36 32z" fill="{a}"/><path d="M53 44c-1-21 12-31 35-31 0 18-9 32-35 31z" fill="{a}"/><path d="M12 80h76v9H12z" rx="4" fill="{a}"/><path d="M24 32q14 4 20 17M78 22q-14 5-21 17" stroke="{b}" stroke-width="4" fill="none" stroke-linecap="round"/>',
    "04": '<path d="M8 50h84c0 22-14 38-34 38H42C22 88 8 72 8 50z" fill="{a}"/><path d="M32 40c-8-10 8-14 0-26M50 40c-8-10 8-14 0-26M68 40c-8-10 8-14 0-26" stroke="{a}" stroke-width="6" fill="none" stroke-linecap="round"/><path d="M22 62h56" stroke="{b}" stroke-width="5" stroke-linecap="round"/>',
    "05": '<path d="M36 18l46-8v12l-46 8z" fill="{a}"/><path d="M36 20h7v54h-7zM75 12h7v54h-7z" fill="{a}"/><ellipse cx="28" cy="76" rx="16" ry="12" fill="{a}"/><ellipse cx="67" cy="68" rx="16" ry="12" fill="{a}"/><circle cx="28" cy="76" r="4" fill="{b}"/><circle cx="67" cy="68" r="4" fill="{b}"/>',
    "06": '<path d="M20 12h60q12 0 12 12v36q0 12-12 12H48L28 90V72h-8Q8 72 8 60V24q0-12 12-12z" fill="{a}"/><circle cx="35" cy="35" r="5" fill="{b}"/><circle cx="65" cy="35" r="5" fill="{b}"/><path d="M32 49q18 16 36 0" stroke="{b}" stroke-width="5" fill="none" stroke-linecap="round"/>',
    "07": '<circle cx="50" cy="50" r="42" fill="{a}"/><path d="M56 16L28 56h18l-4 28 30-42H53z" fill="{b}"/>',
    "08": '<path d="M36 24V14q0-6 6-6h16q6 0 6 6v10" stroke="{a}" stroke-width="7" fill="none"/><rect x="20" y="24" width="60" height="19" rx="6" fill="{a}"/><rect x="20" y="47" width="60" height="19" rx="6" fill="{a}"/><rect x="20" y="70" width="60" height="21" rx="6" fill="{a}"/><path d="M28 33.5h10M28 56.5h10M28 80h10" stroke="{b}" stroke-width="5" stroke-linecap="round"/>',
    "09": '<path d="M47 14h6v70h-6z" fill="{a}"/><path d="M28 82h44v8H28z" fill="{a}"/><path d="M16 24h68v6H16z" fill="{a}"/><circle cx="50" cy="14" r="7" fill="{a}"/><path d="M22 30L8 58h28zM78 30L64 58h28z" fill="none" stroke="{a}" stroke-width="4"/><path d="M5 58h34q-3 13-17 13T5 58zM61 58h34q-3 13-17 13T61 58z" fill="{a}"/>',
}


def icon(module, a="var(--on)", b="var(--c)", attrs='class="icon"'):
    return f'<svg {attrs} viewBox="0 0 100 100" aria-hidden="true">{ICONS[module].format(a=a, b=b)}</svg>'


def icon_at(module, x, y, size, a="var(--on)", b="var(--c)"):
    return f'<svg x="{x}" y="{y}" width="{size}" height="{size}" viewBox="0 0 100 100">{ICONS[module].format(a=a, b=b)}</svg>'


# ---- Low-level SVG ----


def svg(w, h, body, cls="", label=""):
    """An SVG that fills the width of its container. `w` x `h` is its own coordinate system."""
    return f'<svg class="{cls}" viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{label}">{body}</svg>'


def text(x, y, s, size=14, weight=400, anchor="start", fill="var(--navy)", extra=""):
    return f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{fill}" {extra}>{s}</text>'


def line(points, color="var(--ink)", width=3, dash="", extra=""):
    d = "M" + " L".join(f"{x:g} {y:g}" for x, y in points)
    dash = f'stroke-dasharray="{dash}"' if dash else ""
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round" {dash} {extra}/>'


def arrow(points, color="var(--ink)", width=3, head=11, dash=""):
    """A polyline with a solid arrowhead at its last point."""
    (x0, y0), (x1, y1) = points[-2:]
    length = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5 or 1
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    bx, by = x1 - ux * head, y1 - uy * head
    px, py = -uy * head * 0.62, ux * head * 0.62
    body = line([*points[:-1], (bx, by)], color, width, dash)
    return (
        body
        + f'<path d="M{x1:g} {y1:g}L{bx + px:g} {by + py:g}L{bx - px:g} {by - py:g}z" fill="{color}"/>'
    )


STYLES = {  # fill, outline, text
    "solid": ("var(--c)", "var(--ink)", "var(--on)"),
    "soft": ("var(--soft)", "var(--c)", "var(--navy)"),
    "line": ("var(--card)", "var(--ink)", "var(--navy)"),
    "dash": ("var(--card)", "var(--ink)", "var(--navy)"),
    "grey": ("#F1EDE2", "#8A8674", "var(--navy)"),
    "app": ("var(--navy)", "var(--navy)", "#FFFFFF"),
    "saffron": ("var(--saffron)", "var(--saffron-ink)", "var(--navy)"),
}


def box(x, y, w, h, html, style="soft", size=14, cls="", r=14):
    """A rounded box with wrapped, centred HTML text."""
    fill, stroke, ink = STYLES[style]
    dash = 'stroke-dasharray="7 5"' if style == "dash" else ""
    body = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="2.5" {dash}/>'
    body += f'<foreignObject x="{x}" y="{y}" width="{w}" height="{h}"><div class="node" style="font-size:{size}px;color:{ink}"><div>{html}</div></div></foreignObject>'
    return f'<g class="{cls}">{body}</g>'


def note(x, y, w, h, html, size=14, ink="var(--navy)", cls="left"):
    """Wrapped text without a box, left aligned and centred vertically."""
    return f'<foreignObject x="{x}" y="{y}" width="{w}" height="{h}"><div class="node {cls}" style="font-size:{size}px;color:{ink}"><div>{html}</div></div></foreignObject>'


class Flow:
    """A hand-placed flow diagram: boxes joined by arrows."""

    def __init__(self, w, h, size=14, width=3, head=11):
        self.w, self.h, self.size, self.width, self.head = w, h, size, width, head
        self.nodes, self.front, self.back = {}, [], []

    def node(self, key, x, y, w, h, html, style="soft", size=None, cls=""):
        self.nodes[key] = (x, y, w, h)
        self.front.append(box(x, y, w, h, html, style, size or self.size, cls))
        return self

    def port(self, key, side, shift=0):
        x, y, w, h = self.nodes[key]
        return {
            "r": (x + w, y + h / 2 + shift),
            "l": (x, y + h / 2 + shift),
            "t": (x + w / 2 + shift, y),
            "b": (x + w / 2 + shift, y + h),
        }[side]

    def edge(
        self,
        a,
        b,
        sides="rl",
        label="",
        via=(),
        shift=(0, 0),
        color="var(--ink)",
        at=None,
        anchor="middle",
        dash="",
    ):
        p, q = self.port(a, sides[0], shift[0]), self.port(b, sides[1], shift[1])
        gap = 4  # leave a little air between arrowhead and box
        dx, dy = {"l": (-gap, 0), "r": (gap, 0), "t": (0, -gap), "b": (0, gap)}[sides[1]]
        self.back.append(
            arrow([p, *via, (q[0] + dx, q[1] + dy)], color, self.width, self.head, dash)
        )
        if label:
            x, y = at or ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 - 8)
            self.front.append(text(x, y, label, self.size * 0.93, 600, anchor, "var(--ink)"))
        return self

    def add(self, raw):
        self.front.append(raw)
        return self

    def svg(self, label=""):
        return svg(self.w, self.h, "".join(self.back + self.front), "flow", label)


# ---- Charts ----


def hbars(
    rows, w=658, label_w=230, bar=20, gap=13, size=14, vmax=None, unit="", highlight=None, title=""
):
    """Horizontal bars. rows: (label, value, text shown at the tip). Highlighted rows are solid."""
    vmax = vmax or max(abs(r[1]) for r in rows)
    tip_w = max(len(r[2]) for r in rows) * size * 0.62 + 12
    plot = w - label_w - tip_w
    body, y = "", 2
    for i, (label, value, shown) in enumerate(rows):
        length = max(abs(value) / vmax * plot, 2)
        strong = highlight is None or i in highlight
        fill = "var(--c)" if strong else "var(--soft)"
        mid = y + bar / 2 + size * 0.36
        body += text(label_w - 12, mid, label, size, 600 if strong and highlight else 400, "end")
        rad = min(4, length / 2)
        body += f'<path d="M{label_w} {y}h{length - rad:g}q{rad} 0 {rad} {rad}v{bar - 2 * rad}q0 {rad} -{rad} {rad}h-{length - rad:g}z" fill="{fill}" stroke="var(--ink)" stroke-width="1.5"/>'
        body += text(label_w + length + 9, mid, shown, size, 800)
        y += bar + gap
    body += f'<path d="M{label_w} 0V{y - gap + 2}" stroke="var(--navy)" stroke-width="2"/>'
    return svg(w, y - gap + 4, body, "chart", title)


def qr(url):
    """A QR code as plain SVG, with the four-module quiet zone scanners need."""
    code = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M, border=4)
    code.add_data(url)
    code.make(fit=True)
    grid = code.get_matrix()
    path = "".join(
        f"M{x} {y}h1v1h-1z" for y, row in enumerate(grid) for x, on in enumerate(row) if on
    )
    n = len(grid)
    return (
        f'<svg class="qr" data-url="{url}" viewBox="0 0 {n} {n}" shape-rendering="crispEdges" role="img" aria-label="QR code for {url}">'
        f'<path d="M0 0h{n}v{n}H0z" fill="#FFFFFF"/><path d="{path}" fill="#14213D"/></svg>'
    )


# ---- Study guide pages ----


def page(body, types=(), saffron=False, cls="", module=""):
    """One A4 page. The legend appears when the page uses more than one ML type (or the saffron accent)."""
    keys = [k for k, _ in TYPES if k in types]
    show = len(keys) > 1 or saffron
    foot = legend(keys, saffron) if show else "<span>ML Journey: the visual guide</span>"
    main = cls or (f"t-{keys[0]}" if keys else "t-nav")
    tag = f' data-module="{module}"' if module else ""
    return (
        f'<section class="page {main}"{tag}>{body}'
        f'<div class="foot">{foot}<span class="num">@PAGE@</span></div></section>'
    )


def head(kicker, title, lead=""):
    lead = f'<p class="lead">{lead}</p>' if lead else ""
    return f'<p class="kicker">{kicker}</p><h1>{title}</h1>{lead}'


def lines(items):
    return '<ul class="lines">' + "".join(f"<li>{i}</li>" for i in items) + "</ul>"


def fig(diagram, caption=""):
    caption = f'<p class="cap">{caption}</p>' if caption else ""
    return f'<div class="fig">{diagram}{caption}</div>'


def table(header, rows, best=(), numeric=()):
    def cells(row, tag):
        return "".join(
            f'<{tag} class="{"n" if i in numeric else ""}">{c}</{tag}>' for i, c in enumerate(row)
        )

    body = "".join(
        f'<tr class="{"best" if i in best else ""}">{cells(r, "td")}</tr>'
        for i, r in enumerate(rows)
    )
    return f"<table><tr>{cells(header, 'th')}</tr>{body}</table>"


def spread(
    module,
    hindi,
    problem,
    india,
    how,
    how_note,
    stats,
    results,
    chart_title,
    chart,
    learned,
    honest,
    extra=(),
):
    """The two pages of a project: problem and flow on the left, results and lessons on the right.

    `extra` names other ML types used in the flow, so the legend can show them.
    """
    name, key, owner, url, folder = PROJECTS[module]
    sub = f"{hindi} · {type_name(key)}" if hindi else type_name(key)
    track = module != "02"  # module 02 has no India track
    chip = (
        '<span class="chip saffron">India track</span>'
        if track
        else '<span class="chip">Lesson track, US data</span>'
    )
    left = (
        f'<div class="band">{icon(module)}<div><p class="kicker">Module {module}</p><h1>{name}</h1>'
        f'<p class="sub">{sub} · Owner: {owner}</p></div></div>'
        f'<div class="sect"><h2>The problem {chip}</h2><p style="font-size:17px">{problem}</p></div>'
        f'<div class="{"india" if track else "ours plain"}"><b>Why it matters in India.</b> {india}</div>'
        f'<div class="sect"><h2>How it works, from data to app</h2></div><div class="fig" style="margin-top:4px">{how}</div>'
        f'<p style="margin-top:14px;font-size:17px">{how_note}</p>'
    )
    cards = "".join(
        f'<div class="stat"><p class="v">{v}</p><p class="l">{label}</p></div>'
        for v, label in stats
    )
    right = (
        f'<p class="kicker">Module {module} · {name}</p><h1 style="font-size:28px">Key results</h1><div class="cards">{cards}</div>'
        f'<div style="margin-top:14px">{results}</div>'
        f'<div class="fig" style="margin-top:14px;padding:14px 16px"><p style="font-weight:800;font-size:15px;margin-bottom:10px">{chart_title}</p>{chart}</div>'
        f'<div class="sect"><h2>What I learned</h2><ul class="lines" style="font-size:16.5px;gap:8px;margin-top:6px">{"".join(f"<li>{i}</li>" for i in learned)}</ul></div>'
        f'<p style="margin-top:14px;font-size:16px"><b>Honest limit:</b> {honest}</p>'
        f'<a class="try" href="{url}">{qr(url)}<div><p class="t">Try the live app</p><p class="u">{short_url(url)}</p>'
        f'<p class="o">Owner: {owner} · Code: <b>{folder}/</b> in the repo</p></div></a>'
    )
    return [
        page(left, [key, *extra], saffron=track, cls=f"t-{key}", module=module),
        page(right, [key], module=module),
    ]


def revision(owner, pitch, cards):
    """Interview page of one person. cards: (module, number to remember, [(question, answer), ...])."""
    body = (
        head("Interview revision", owner)
        + f'<div class="ours" style="font-size:16px;margin-top:12px"><b>Opening line.</b> {pitch}</div>'
    )
    for module, number, qa in cards:
        name, key, *_ = PROJECTS[module]
        qa = "".join(f"<p><b>{q}</b> {a}</p>" for q, a in qa)
        body += f'<div class="rev t-{key}"><div class="side">{icon(module, attrs="")}<p class="p">{module} {name}</p><p class="k">{number}</p></div><div class="qa">{qa}</div></div>'
    return owner, page(body, [PROJECTS[c[0]][1] for c in cards], cls="t-nav")
