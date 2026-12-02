"""The speaker notes as a PDF to read on a phone: one page per slide, phone-wide, as tall as its notes need.

    face3d\\Scripts\\python.exe presentation\\make_notes_pdf.py        -> presentation/speaker_notes.pdf (git-ignored)

The titles and notes are read from build_deck.js, so the PDF always says what the deck says. A page shows a small
picture of its slide when presentation/render/talk/SlideN.PNG exists (PowerPoint: File > Export > PNG, all slides,
into that folder), then the slide number and the time from the notes ("About 50 seconds."), the title and the notes.
Each page is as tall as its text: a phone fits the width, so the text stays large and the reader scrolls down.
"""
import re
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

HERE = Path(__file__).parent
WIDTH, MARGIN, GAP = 100 * mm, 7 * mm, 4 * mm                   # about a phone's shape when it fits the width
NAVY, VIOLET, GREY = colors.HexColor("#0c1f66"), colors.HexColor("#7c5cfa"), colors.HexColor("#6b7280")


def slides(js_text):
    """[(title, time, notes)] in deck order, from build_deck.js. The time is the notes' own "About ..." sentence."""
    titles = re.findall(r's\.addText\("([^"]+)", \{ placeholder: "title" \}\)', js_text)
    notes = [n.replace('\\"', '"') for n in re.findall(r'addNotes\("((?:[^"\\]|\\.)*)"\)', js_text)]
    if len(titles) != len(notes):
        raise SystemExit(f"{len(titles)} titles but {len(notes)} notes in build_deck.js: a slide without notes?")
    out = []
    for title, note in zip(titles, notes):
        m = re.match(r"About ([^.]+)\.\s*", note)
        out.append((title, m[1] if m else "", note[m.end():] if m else note))
    return out


def main(out=HERE / "speaker_notes.pdf", pictures=HERE / "render" / "talk"):
    deck = slides((HERE / "build_deck.js").read_text(encoding="utf-8"))
    head = ParagraphStyle("head", fontName="Helvetica-Bold", fontSize=10, leading=13, textColor=VIOLET)
    title = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=17, leading=21, textColor=NAVY)
    body = ParagraphStyle("body", fontName="Helvetica", fontSize=14, leading=20, textColor=colors.black)
    inner = WIDTH - 2 * MARGIN
    c = canvas.Canvas(str(out))
    c.setTitle("Speaker notes")
    for i, (t, time, note) in enumerate(deck, 1):
        parts = [Paragraph(f"SLIDE {i} OF {len(deck)}  |  {time.upper()}", head), Paragraph(t, title),
                 Paragraph(note.replace("&", "&amp;").replace("<", "&lt;"), body)]
        sizes = [p.wrap(inner, 10_000)[1] for p in parts]
        pic = pictures / f"Slide{i}.PNG"
        pic_h = 0.0
        if pic.exists():
            w, h = ImageReader(str(pic)).getSize()
            pic_h = inner * h / w
        height = MARGIN + (pic_h + GAP if pic_h else 0) + sum(sizes) + GAP * (len(parts) - 1) + MARGIN
        c.setPageSize((WIDTH, height))
        y = height - MARGIN
        if pic_h:
            c.drawImage(str(pic), MARGIN, y - pic_h, inner, pic_h)
            c.setStrokeColor(GREY)
            c.rect(MARGIN, y - pic_h, inner, pic_h, stroke=1, fill=0)
            y -= pic_h + GAP
        for p, h in zip(parts, sizes):
            p.drawOn(c, MARGIN, y - h)
            y -= h + GAP
        c.showPage()
    c.save()
    print(f"wrote {out}: {len(deck)} pages" + ("" if (pictures / "Slide1.PNG").exists() else " (no slide pictures)"))


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:]))
