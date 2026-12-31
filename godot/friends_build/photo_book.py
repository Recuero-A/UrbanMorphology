"""Photo book PDF for the friends walking folder: a cover, a page of all seven towns, then two pages per town
(a lead photo with what the town is, what it needs and an in-app screenshot from the start spot; then four photos).

The photos (book.json) are the Blender photo tours under outputs/trialcities; the in-app screenshots are the street
views the shipped apps save with --shot (<id>_street.png), i.e. exactly where a friend starts.

    ~/miniconda3/bin/python -I godot/friends_build/photo_book.py --shots outputs/trialcities/photo_book/app_shots \
        --out "$HOME/Desktop/UrbanMorph towns/UrbanMorph photo book.pdf"
"""
import argparse
import json
import os
import tempfile
from xml.sax.saxutils import escape

from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
W, H = 864.0, 576.0                         # 12 x 8 in: a 3:2 page, like the photos
M = 28.0
BG, BOX = HexColor("#15171b"), HexColor("#23262c")
INK, MUTED, ACCENT = HexColor("#eeebe5"), HexColor("#a7a299"), HexColor("#eaa25c")


def style(size, colour=INK, bold=False, lead=1.3, align=0):
    return ParagraphStyle("s", fontName="Helvetica-Bold" if bold else "Helvetica", fontSize=size,
                          leading=size * lead, textColor=colour, alignment=align)


class Book:
    def __init__(self, out, src, shots):
        self.src, self.shots = src, shots
        self.tmp = tempfile.mkdtemp(prefix="photo_book_")
        self.c = canvas.Canvas(out, pagesize=(W, H))
        self.c.setTitle("UrbanMorph towns: photo book")
        self.c.setAuthor("UrbanMorph")
        self.page = 0
        self.n_img = 0

    # ---- helpers
    def new_page(self, footer=True):
        if self.page:
            self.c.showPage()
        self.page += 1
        self.c.setFillColor(BG)
        self.c.rect(0, 0, W, H, stroke=0, fill=1)
        if footer:
            self.c.setFont("Helvetica", 7.5)
            self.c.setFillColor(MUTED)
            self.c.drawString(M, 14, "UrbanMorph towns: photo book")
            self.c.drawRightString(W - M, 14, str(self.page))

    def image(self, path, x, y, w, h, px, fade=0.0):
        """Centre-crop to w:h, downsize to px wide, embed as JPEG. fade: darken the bottom (fraction of height)."""
        im = Image.open(path).convert("RGB")
        r = w / h
        iw, ih = im.size
        if iw / ih > r:
            nw = round(ih * r)
            im = im.crop(((iw - nw) // 2, 0, (iw - nw) // 2 + nw, ih))
        else:
            nh = round(iw / r)
            im = im.crop((0, (ih - nh) // 2, iw, (ih - nh) // 2 + nh))
        if im.size[0] > px:
            im = im.resize((px, round(px / r)), Image.LANCZOS)
        if fade:
            band = int(im.size[1] * fade)
            mask = Image.new("L", im.size, 0)
            for r in range(band):
                mask.paste(round(255 * 0.8 * (1 - r / band) ** 1.5), (0, im.size[1] - 1 - r, im.size[0], im.size[1] - r))
            im = Image.composite(Image.new("RGB", im.size, (0, 0, 0)), im, mask)
        self.n_img += 1
        f = os.path.join(self.tmp, f"{self.n_img:03d}.jpg")
        im.save(f, quality=84, optimize=True, progressive=False)
        self.c.drawImage(f, x, y, w, h)

    def text(self, s, x, y_top, w, st):
        """Paragraph whose top is at y_top; returns its bottom."""
        p = Paragraph(s, st)
        _, h = p.wrap(w, H)
        p.drawOn(self.c, x, y_top - h)
        return y_top - h

    def photo(self, rel):
        p = os.path.join(self.src, rel)
        assert os.path.exists(p), p
        return p

    # ---- pages
    def cover(self, cfg, towns):
        self.new_page(footer=False)
        self.image(self.photo(cfg["photo"]), 0, 0, W, H, 2400, fade=0.45)   # dark band under the title
        y = self.text("UrbanMorph towns", M + 8, 178, W - 2 * M, style(44, bold=True, lead=1.1))
        y = self.text("A photo book of the seven 3D towns you can walk through", M + 8, y - 6, W - 2 * M,
                      style(17, lead=1.2))
        self.text("The streets were made by our town generator; the buildings were added automatically. "
                  "Pick a town here, then open it in the app (instructions: READ ME.txt).",
                  M + 8, y - 10, 600, style(10.5, HexColor("#dcd7cf")))

    def contents(self, towns):
        self.new_page()
        self.text("The seven towns", M, H - M, W, style(24, bold=True))
        cw, ch, gap = 186.0, 124.0, 24.0
        x0 = (W - (4 * cw + 3 * gap)) / 2
        for i, t in enumerate(towns):
            row, col = divmod(i, 4)
            x = x0 + col * (cw + gap) if row == 0 else x0 + (cw + gap) / 2 + col * (cw + gap)
            y = H - M - 44 - ch - row * (ch + 66)
            self.image(self.photo(t["hero"][0]), x, y, cw, ch, 700)
            yb = self.text(f"<b>{i + 1}. {escape(t['name'])}</b>", x, y - 5, cw, style(10))
            yb = self.text(f"Download {t['download']} · memory {t['memory']} · page {3 + 2 * i}", x, yb - 1, cw,
                           style(8.5, MUTED))
            if t.get("heavy"):
                self.text(escape(t["heavy"]), x, yb - 1, cw, style(8.5, ACCENT))
        notes = [
            "<b>About the photos.</b> The big photos are rendered in Blender, a film-quality renderer, with extra haze "
            "and softer light. The walker app draws the same towns live, so the light there is simpler. Each town's "
            "page has a small <b>In the app</b> screenshot taken from the spot where you start.",
            "<b>Walking.</b> Mouse to look, W A S D to walk, Shift to run, Space to jump, F to switch between walking "
            "and flying, Esc to free the mouse, Q to quit. Opening a town, and what your computer needs: READ ME.txt.",
            "A research prototype. Made with OpenStreetMap data (c) OpenStreetMap contributors, and public terrain "
            "data.",
        ]
        y = 118
        for n in notes:
            y = self.text(n, M, y, W - 2 * M, style(9, MUTED if n.startswith("A research") else INK)) - 6

    def town_lead(self, i, n, t):
        self.new_page()
        hw, hh = 576.0, 384.0
        hy = H - M - hh
        self.image(self.photo(t["hero"][0]), M, hy, hw, hh, 1800)
        self.text(escape(t["hero"][1]), M, hy - 5, hw, style(9, MUTED))
        # facts row across the page
        facts = [("App", t["app"], False), ("Download", t["download"], False), ("Memory it uses", t["memory"], False),
                 ("Computer needed", t["computer"], bool(t.get("heavy"))), ("Times of day", t["lights"], False)]
        fw = [150.0, 96.0, 106.0, 214.0]
        fw.append(W - 2 * M - sum(fw) - 4 * 8)
        x, fy, fh = M, M + 2, 62.0
        for (k, v, warn), w in zip(facts, fw):
            self.c.setFillColor(BOX)
            self.c.roundRect(x, fy, w, fh, 5, stroke=0, fill=1)
            self.text(k.upper(), x + 9, fy + fh - 9, w - 18, style(7, MUTED))
            self.text(escape(v), x + 9, fy + fh - 23, w - 18,
                      style(10.5 if len(v) < 24 else 9.5, ACCENT if warn else INK, bold=len(v) < 24, lead=1.25))
            x += w + 8
        # right column: what the town is, then the in-app view with its bottom on the photo's bottom
        cx = M + hw + 22
        cw = W - M - cx
        sw, sh = cw, cw / 1.5
        y = self.text(f"TOWN {i + 1} OF {n}", cx, H - M, cw, style(8, ACCENT, bold=True))
        y = self.text(escape(t["name"]), cx, y - 4, cw, style(22, bold=True, lead=1.12))
        y = self.text(escape(t["about"]), cx, y - 10, cw, style(10.5, lead=1.42))
        if t.get("heavy"):
            y = self.text(escape(t["heavy"]), cx, y - 8, cw, style(9.5, ACCENT, bold=True))
        assert y > hy + sh + 24, (t["id"], "text runs into the in-app picture")
        shot = os.path.join(self.shots, f"{t['id']}_street.png")
        assert os.path.exists(shot), shot
        self.text("IN THE APP", cx, hy + sh + 13, cw, style(7.5, ACCENT, bold=True))
        self.image(shot, cx, hy, sw, sh, 900)
        self.c.setStrokeColor(MUTED)
        self.c.setLineWidth(0.5)
        self.c.rect(cx, hy, sw, sh, stroke=1, fill=0)
        self.text(f"In the app ({t['app_light']}): what you see when you open this town", cx, hy - 5, cw,
                  style(8, MUTED))

    def town_grid(self, t):
        self.new_page()
        self.text(f"<b>{escape(t['name'])}</b>  <font color='#a7a299'>more photos</font>", M, H - M + 4, W,
                  style(13))
        cap, gap = 20.0, 14.0
        ih = (H - M - 26 - 26 - 2 * cap - gap) / 2
        iw = ih * 1.5
        x0 = (W - (2 * iw + 18)) / 2
        for k, (rel, caption) in enumerate(t["grid"]):
            row, col = divmod(k, 2)
            x = x0 + col * (iw + 18)
            y = H - M - 26 - ih - row * (ih + cap + gap)
            self.image(self.photo(rel), x, y, iw, ih, 1300)
            self.text(escape(caption), x, y - 4, iw, style(9, MUTED))

    def save(self):
        self.c.save()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--shots", required=True, help="folder with the apps' <id>_street.png screenshots")
    ap.add_argument("--src", default=os.path.join(REPO, "outputs", "trialcities"))
    ap.add_argument("--book", default=os.path.join(HERE, "book.json"))
    a = ap.parse_args()
    cfg = json.load(open(a.book))
    towns = cfg["towns"]
    b = Book(a.out, a.src, a.shots)
    b.cover(cfg["cover"], towns)
    b.contents(towns)
    for i, t in enumerate(towns):
        b.town_lead(i, len(towns), t)
        b.town_grid(t)
    b.save()
    print(f"{a.out}: {b.page} pages, {os.path.getsize(a.out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
