// Draws the page that is on screen as SVG shapes: boxes, borders, text, icons and
// pictures at the positions, colours and sizes the browser computed. Used by
// tools/generate_readme_art.py. Returns { width, height, body }.
(async () => {
  const out = [];
  const defs = [];
  const W = innerWidth;
  const H = innerHeight;
  const num = (v) => String(Math.round(v * 100) / 100);
  const esc = (s) =>
    s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  const canvas = document.createElement("canvas");
  const pen = canvas.getContext("2d", { willReadFrequently: true });

  // Any CSS colour (oklab, color-mix...) as hex and opacity, or null when invisible.
  const colours = new Map();
  const colour = (css) => {
    if (!colours.has(css)) {
      canvas.width = canvas.height = 1;
      pen.clearRect(0, 0, 1, 1);
      pen.fillStyle = "rgba(0,0,0,0)";
      pen.fillStyle = css;
      pen.fillRect(0, 0, 1, 1);
      const [r, g, b, a] = pen.getImageData(0, 0, 1, 1).data;
      const hex = "#" + [r, g, b].map((v) => v.toString(16).padStart(2, "0")).join("");
      colours.set(css, a ? { hex, a: a / 255 } : null);
    }
    return colours.get(css);
  };
  const paint = (name, css) => {
    const c = colour(css);
    if (!c) return "";
    return ` ${name}="${c.hex}"` + (c.a < 0.995 ? ` ${name}-opacity="${num(c.a)}"` : "");
  };

  const cut = (a, b) => ({
    l: Math.max(a.l, b.l),
    t: Math.max(a.t, b.t),
    r: Math.min(a.r, b.r),
    b: Math.min(a.b, b.b),
  });
  const box = (r) => ({ l: r.left, t: r.top, r: r.right, b: r.bottom });
  const empty = (a) => a.r - a.l < 0.5 || a.b - a.t < 0.5;
  const inside = (a, b) =>
    a.l >= b.l - 0.5 && a.t >= b.t - 0.5 && a.r <= b.r + 0.5 && a.b <= b.b + 0.5;
  const clips = new Map();
  const clipId = (c, rx = 0) => {
    const key = [c.l, c.t, c.r, c.b, rx].map(num).join(" ");
    if (!clips.has(key)) {
      const id = `c${clips.size}`;
      clips.set(key, id);
      defs.push(
        `<clipPath id="${id}"><rect x="${num(c.l)}" y="${num(c.t)}" width="${num(c.r - c.l)}" height="${num(c.b - c.t)}" rx="${num(rx)}"/></clipPath>`,
      );
    }
    return clips.get(key);
  };
  const clipped = (bounds, clip) =>
    inside(bounds, clip) ? "" : ` clip-path="url(#${clipId(clip)})"`;

  const line = (text, rect, style, clip, dim = 1) => {
    if (!text.trim()) return;
    const bounds = box(rect);
    if (empty(cut(bounds, clip))) return;
    pen.font = `${style.fontStyle} ${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
    const m = pen.measureText("x");
    const up = m.fontBoundingBoxAscent;
    const y = rect.top + (rect.height - up - m.fontBoundingBoxDescent) / 2 + up;
    const mono = /mono|consol/i.test(style.fontFamily) ? ' font-family="Consolas, monospace"' : "";
    const spacing = parseFloat(style.letterSpacing);
    out.push(
      `<text x="${num(rect.left)}" y="${num(y)}" font-size="${num(parseFloat(style.fontSize))}"` +
        (style.fontWeight === "400" ? "" : ` font-weight="${style.fontWeight}"`) +
        (spacing ? ` letter-spacing="${num(spacing)}"` : "") +
        mono +
        (dim < 1 ? ` opacity="${num(dim)}"` : "") +
        paint("fill", style.color) +
        ` textLength="${num(rect.width)}" lengthAdjust="spacingAndGlyphs"` +
        `${clipped(bounds, clip)}>${esc(text)}</text>`,
    );
  };

  const cased = (text, style) => (style.textTransform === "uppercase" ? text.toUpperCase() : text);

  // A text node, one piece per line the browser broke it into.
  const words = (node, style, clip, dim) => {
    const range = document.createRange();
    let start = 0;
    let top = null;
    const flush = (end) => {
      let a = start;
      let b = end;
      while (a < b && /\s/.test(node.data[a])) a++;
      while (b > a && /\s/.test(node.data[b - 1])) b--;
      if (a === b) return;
      range.setStart(node, a);
      range.setEnd(node, b);
      const text = node.data.slice(a, b).replace(/\s+/g, " ");
      line(cased(text, style), range.getBoundingClientRect(), style, clip, dim);
    };
    for (let i = 0; i < node.data.length; i++) {
      range.setStart(node, i);
      range.setEnd(node, i + 1);
      const r = range.getClientRects()[0];
      if (!r || !r.width) continue;
      if (top !== null && Math.abs(r.top - top) > 3) {
        flush(i);
        start = i;
      }
      top = r.top;
    }
    flush(node.data.length);
  };

  // What a field shows: its value, or its placeholder.
  const field = (el, style, rect, clip, dim) => {
    const text = el.tagName === "SELECT" ? el.selectedOptions[0]?.text : el.value;
    const look = text ? style : getComputedStyle(el, "::placeholder");
    const shown = text || el.placeholder;
    if (!shown) return;
    pen.font = `${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
    const width = pen.measureText(shown).width;
    const size = parseFloat(style.fontSize) * 1.33;
    const left = rect.left + parseFloat(style.paddingLeft) + parseFloat(style.borderLeftWidth);
    const top =
      el.tagName === "TEXTAREA"
        ? rect.top + parseFloat(style.paddingTop) + 2
        : rect.top + (rect.height - size) / 2;
    const place = {
      fontStyle: style.fontStyle,
      fontWeight: style.fontWeight,
      fontSize: style.fontSize,
      fontFamily: style.fontFamily,
      letterSpacing: style.letterSpacing,
      color: look.color,
    };
    line(shown, new DOMRect(left, top, width, size), place, clip, dim * (text ? 1 : +look.opacity));
  };

  const checkbox = (el, style, r) => {
    const fill = el.checked ? paint("fill", style.accentColor) : paint("fill", "#262626");
    out.push(
      `<rect x="${num(r.left)}" y="${num(r.top)}" width="${num(r.width)}" height="${num(r.height)}" rx="2.5"${fill}` +
        (el.checked ? "" : ' stroke="#7a7a7a"') +
        "/>",
    );
    if (el.checked) {
      const p = (x, y) => `${num(r.left + r.width * x)} ${num(r.top + r.height * y)}`;
      out.push(
        `<path d="M${p(0.22, 0.52)} L${p(0.42, 0.72)} L${p(0.78, 0.3)}" fill="none" stroke="#fff" stroke-width="1.8"/>`,
      );
    }
  };

  const picture = async (el, style, r, clip, dim) => {
    if (!el.naturalWidth) return;
    // Twice the size it is shown at, so it stays sharp when the readme is zoomed.
    const cover = style.objectFit === "cover";
    const fit = (cover ? Math.max : Math.min)(
      r.width / el.naturalWidth,
      r.height / el.naturalHeight,
    );
    const scale = Math.min(1, fit * 1.5);
    canvas.width = Math.round(el.naturalWidth * scale);
    canvas.height = Math.round(el.naturalHeight * scale);
    pen.drawImage(el, 0, 0, canvas.width, canvas.height);
    const data = canvas.toDataURL("image/jpeg", 0.86);
    const w = cover ? r.width : el.naturalWidth * fit;
    const h = cover ? r.height : el.naturalHeight * fit;
    const x = r.left + (r.width - w) / 2;
    const y = r.top + (r.height - h) / 2;
    const seen = cut({ l: x, t: y, r: x + w, b: y + h }, clip);
    if (empty(seen)) return;
    out.push(
      `<image x="${num(x)}" y="${num(y)}" width="${num(w)}" height="${num(h)}" preserveAspectRatio="xMidYMid ${cover ? "slice" : "meet"}"` +
        (dim < 1 ? ` opacity="${num(dim)}"` : "") +
        ` clip-path="url(#${clipId(seen, parseFloat(style.borderTopLeftRadius) || 0)})" href="${data}"/>`,
    );
  };

  const KEEP = [
    "d",
    "x",
    "y",
    "x1",
    "x2",
    "y1",
    "y2",
    "cx",
    "cy",
    "r",
    "rx",
    "ry",
    "width",
    "height",
  ];
  const icon = (el, r, clip, dim) => {
    const view = el.viewBox.baseVal;
    if (!view?.width) return;
    const parts = [...el.querySelectorAll("path,line,circle,rect,polyline,polygon,ellipse")].map(
      (p) => {
        const s = getComputedStyle(p);
        const attrs = [...KEEP, "points"]
          .filter((k) => p.hasAttribute(k))
          .map((k) => ` ${k}="${esc(p.getAttribute(k))}"`)
          .join("");
        const fill = s.fill === "none" ? ' fill="none"' : paint("fill", s.fill) || ' fill="none"';
        const stroke =
          s.stroke === "none"
            ? ""
            : paint("stroke", s.stroke) + ` stroke-width="${num(parseFloat(s.strokeWidth))}"`;
        return `<${p.tagName}${attrs}${fill}${stroke}/>`;
      },
    );
    out.push(
      `<g${clipped(box(r), clip)}><g transform="translate(${num(r.left)} ${num(r.top)}) scale(${num(r.width / view.width)})"` +
        (dim < 1 ? ` opacity="${num(dim)}"` : "") +
        ` stroke-linecap="round" stroke-linejoin="round">${parts.join("")}</g></g>`,
    );
  };

  const shape = (el, style, r, clip, dim) => {
    const sides = ["Top", "Right", "Bottom", "Left"].map((s) => ({
      w: parseFloat(style[`border${s}Width`]),
      c: colour(style[`border${s}Color`]) ? style[`border${s}Color`] : null,
    }));
    const even =
      sides.every((s) => s.w === sides[0].w && s.c === sides[0].c) && sides[0].w && sides[0].c;
    const fill = paint("fill", style.backgroundColor);
    const extra = (dim < 1 ? ` opacity="${num(dim)}"` : "") + clipped(box(r), clip);
    if (fill || even) {
      const b = even ? sides[0].w : 0;
      const rx = Math.min(parseFloat(style.borderTopLeftRadius) || 0, r.width / 2, r.height / 2);
      out.push(
        `<rect x="${num(r.left + b / 2)}" y="${num(r.top + b / 2)}" width="${num(r.width - b)}" height="${num(r.height - b)}"` +
          (rx ? ` rx="${num(Math.max(0, rx - b / 2))}"` : "") +
          (fill || ' fill="none"') +
          (even ? paint("stroke", sides[0].c) + (b === 1 ? "" : ` stroke-width="${num(b)}"`) : "") +
          `${extra}/>`,
      );
    }
    if (!even) {
      const [t, rt, b, l] = sides;
      const bar = (x, y, w, h, c) =>
        out.push(
          `<rect x="${num(x)}" y="${num(y)}" width="${num(w)}" height="${num(h)}"${paint("fill", c)}${extra}/>`,
        );
      if (t.w && t.c) bar(r.left, r.top, r.width, t.w, t.c);
      if (b.w && b.c) bar(r.left, r.bottom - b.w, r.width, b.w, b.c);
      if (l.w && l.c) bar(r.left, r.top, l.w, r.height, l.c);
      if (rt.w && rt.c) bar(r.right - rt.w, r.top, rt.w, r.height, rt.c);
    }
  };

  const visit = async (el, clip, dim) => {
    const style = getComputedStyle(el);
    if (style.display === "none" || style.visibility === "hidden" || +style.opacity === 0) return;
    dim *= +style.opacity;
    const r = el.getBoundingClientRect();
    if (style.display !== "contents" && r.width && r.height && !empty(cut(box(r), clip))) {
      if (el.tagName === "svg") return icon(el, r, clip, dim);
      if (el.type === "checkbox" && style.appearance !== "none") return checkbox(el, style, r);
      shape(el, style, r, clip, dim);
      if (el.tagName === "IMG") return picture(el, style, r, clip, dim);
      if (/^(INPUT|TEXTAREA|SELECT)$/.test(el.tagName)) return field(el, style, r, clip, dim);
    }
    if (/hidden|auto|scroll|clip/.test(style.overflowX + style.overflowY)) clip = cut(clip, box(r));
    if (empty(clip)) return;
    for (const child of el.childNodes) {
      if (child.nodeType === Node.TEXT_NODE) words(child, style, clip, dim);
      else if (child.nodeType === Node.ELEMENT_NODE) await visit(child, clip, dim);
    }
  };

  await document.fonts.ready;
  await visit(document.body, { l: 0, t: 0, r: W, b: H }, 1);
  return {
    width: W,
    height: H,
    body: (defs.length ? `<defs>${defs.join("")}</defs>` : "") + out.join("\n"),
  };
})();
