"""Look and widgets of the desktop window (src/ui/app.py): sharp text on a scaled display, an image
that fits the space it has, and a result dashboard (verdict banner, number cards, checks table).

Only Tkinter and Pillow (already installed: matplotlib and reportlab need it). No measuring happens here.
"""
import ctypes
import os
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

from PIL import Image, ImageChops, ImageTk

import config

C = config.UI["colors"]
KIND_COLOR = {"above": C["above"], "within": C["muted"], "unknown": C["unknown"], "plain": C["text"]}


def enable_dpi_awareness():
    """Call BEFORE the first window is made. Without it Windows draws the window at 96 dpi and enlarges
    it as a picture on a scaled display (125%, 150%), which makes every letter slightly blurry.
    Silent where it does not apply (not Windows, or already set: it can only be set once)."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass


def dark_title_bar(root):
    """Ask Windows 10/11 for a dark title bar, so the window looks like one dark piece (attribute 20 =
    DWMWA_USE_IMMERSIVE_DARK_MODE). Silent where it does not apply: the bar then just stays light."""
    try:
        root.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
        ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(ctypes.c_int(1)), 4)
    except Exception:
        pass


def setup_theme(root):
    """Fonts and ttk styles for the whole window: the dark navy / violet look of the presentation. Returns
    px(n): n pixels at 100% scaling, scaled to this display (fonts follow the display's scaling, pixels do not).

    Built on ttk's "clam" theme: the Windows theme ("vista") draws buttons, lists and entries with the
    system's own light colours and ignores most colour settings."""
    k = root.winfo_fpixels("1i") / 96.0
    ui, mono = config.UI["font"], config.UI["mono_font"]
    for name, spec in (("TkDefaultFont", (ui, 10)), ("TkTextFont", (ui, 10)), ("TkMenuFont", (ui, 10)),
                       ("TkHeadingFont", (ui, 10, "bold")), ("TkFixedFont", (mono, 10))):
        f = tkfont.nametofont(name)
        f.configure(family=spec[0], size=spec[1], weight="bold" if len(spec) > 2 else "normal")
    px = lambda n: int(round(n * k))
    root.configure(bg=C["page"])
    s = ttk.Style(root)
    s.theme_use("clam")
    s.configure(".", background=C["page"], foreground=C["text"], fieldbackground=C["card"], bordercolor=C["line"],
                lightcolor=C["card"], darkcolor=C["card"], troughcolor=C["card"], focuscolor=C["accent"],
                selectbackground=C["accent"], selectforeground=C["text"], insertcolor=C["text"], arrowcolor=C["text"])
    s.map(".", foreground=[("disabled", C["disabled"])])
    s.configure("TButton", background=C["card"], padding=(px(10), px(4)))
    s.map("TButton", background=[("disabled", C["page"]), ("pressed", C["accent"]), ("active", C["line"])])
    s.configure("Primary.TButton", background=C["accent"], font=(ui, 10, "bold"))
    s.map("Primary.TButton", background=[("disabled", C["page"]), ("active", C["accent_hover"])])
    s.configure("TNotebook", background=C["page"], borderwidth=0)
    s.configure("TNotebook.Tab", background=C["page"], foreground=C["muted"], padding=(px(16), px(7)))
    s.map("TNotebook.Tab", background=[("selected", C["card"])], foreground=[("selected", C["text"])])
    s.configure("Treeview", background=C["card"], fieldbackground=C["card"], rowheight=px(22), font=(ui, 10))
    s.map("Treeview", background=[("selected", C["accent"])])
    s.configure("Treeview.Heading", background=C["page"], foreground=C["muted"], font=(ui, 10, "bold"))
    s.map("Treeview.Heading", background=[("active", C["card"])])
    s.configure("TCheckbutton", indicatorbackground=C["card"], indicatorforeground=C["text"])
    s.map("TCheckbutton", background=[("active", C["page"])], indicatorbackground=[("selected", C["accent"])])
    s.configure("TCombobox", background=C["line"])                              # the arrow button
    s.map("TCombobox", fieldbackground=[("readonly", C["card"])], selectbackground=[("readonly", C["card"])],
          background=[("active", C["accent"])])
    s.configure("Vertical.TScrollbar", background=C["line"], troughcolor=C["card"], bordercolor=C["card"])
    s.map("Vertical.TScrollbar", background=[("active", C["accent"])])
    for opt, value in (("background", C["card"]), ("foreground", C["text"]), ("selectBackground", C["accent"]),
                       ("selectForeground", C["text"])):
        root.option_add(f"*TCombobox*Listbox.{opt}", value)                # the list that drops down is a plain Tk list
    s.configure("TLabelframe.Label", foreground=C["muted"])
    s.configure("Horizontal.TProgressbar", background=C["accent"])
    s.configure("Muted.TLabel", foreground=C["muted"])
    s.configure("Warn.TLabel", foreground=C["warn_text"], font=(ui, 10, "bold"))
    root.px = px
    return px


def trim_margins(im, pad=12):
    """`im` without its white border (plus `pad` pixels): the figures have wide empty margins, and every
    pixel of margin is a pixel less for the picture itself. A blank image comes back unchanged."""
    box = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).getbbox()
    if not box:
        return im
    return im.crop((max(box[0] - pad, 0), max(box[1] - pad, 0), min(box[2] + pad, im.width), min(box[3] + pad, im.height)))


class ImageView(ttk.Frame):
    """A picture that always fits the space it has and opens full size (default image viewer) on a click.

    It is drawn on a canvas and resized with Pillow's LANCZOS filter. The old version shrank by a whole
    number with Tk's own reader (a 1690 px figure came out 422 px wide, unreadable). Never enlarged beyond
    its own size: that only blurs. `.image` is the picture currently shown (None = none)."""

    def __init__(self, parent, caption="Click the picture to open it full size"):
        super().__init__(parent)
        self.canvas = tk.Canvas(self, highlightthickness=0, bg=C["card"], cursor="hand2")
        self.canvas.pack(fill="both", expand=True)
        self.caption = ttk.Label(self, text=caption, style="Muted.TLabel", anchor="center")
        self.caption.pack(fill="x")
        self.path, self.image, self._pil, self._pending = None, None, None, None
        self.canvas.bind("<Configure>", lambda e: self._later())
        self.canvas.bind("<Button-1>", self._open)
        self.set(None)

    def set(self, png, empty="no image yet"):
        """Show the PNG at `png` (None or a missing file: the text `empty`)."""
        self.path = str(png) if png and os.path.exists(png) else None
        self._empty = empty
        self._pil = None
        if self.path:
            with Image.open(self.path) as im:
                self._pil = trim_margins(im.convert("RGB"))
        self.caption.configure(text="Click the picture to open it full size" if self.path else "")
        self._draw()

    def _later(self):                      # a drag of the window edge sends dozens of events: draw once
        if self._pending:
            self.after_cancel(self._pending)
        self._pending = self.after(60, self._draw)

    def _draw(self):
        self._pending = None
        c = self.canvas
        c.delete("all")
        w, h = max(c.winfo_width(), 2), max(c.winfo_height(), 2)
        if self._pil is None:
            self.image = None
            c.create_text(w // 2, h // 2, text=self._empty, fill=C["muted"])
            return
        iw, ih = self._pil.size
        scale = min(w / iw, h / ih, 1.0)
        shown = self._pil.resize((max(1, int(iw * scale)), max(1, int(ih * scale))), Image.LANCZOS)
        self.image = ImageTk.PhotoImage(shown)             # Tk keeps no reference of its own
        c.create_image(w // 2, h // 2, image=self.image)

    def _open(self, _event):
        if self.path and hasattr(os, "startfile"):
            os.startfile(self.path)


class Card(tk.Frame):
    """One number with a caption and a small coloured badge."""

    def __init__(self, parent):
        super().__init__(parent, bg=C["card"], highlightbackground=C["line"], highlightthickness=1)
        ui = config.UI["font"]
        self.title = tk.Label(self, bg=C["card"], fg=C["muted"], anchor="w", font=(ui, 9))
        self.value = tk.Label(self, bg=C["card"], fg=C["text"], anchor="w", font=(ui, 20, "bold"))
        # width=1: a label that wraps to its container must not also REQUEST that width, or the container
        # grows, the label wraps wider, and the layout never settles (the window test hung on exactly this)
        self.note = tk.Label(self, bg=C["card"], fg=C["muted"], anchor="nw", justify="left", font=(ui, 9), width=1)
        self.badge = tk.Label(self, bg=C["card"], anchor="w", justify="left", font=(ui, 9, "bold"), width=1)
        for i, w in enumerate((self.title, self.value, self.note, self.badge)):
            w.grid(row=i, column=0, sticky="ew", padx=10, pady=(8 if i == 0 else 0, 8 if i == 3 else 0))
        self.columnconfigure(0, weight=1)
        self.bind("<Configure>", lambda e: [w.configure(wraplength=max(e.width - 24, 40)) for w in (self.note, self.badge)])

    def show(self, card):
        self.title.configure(text=card["title"])
        self.value.configure(text=card["value"], fg=C["text"] if card["kind"] != "unknown" else C["muted"])
        self.note.configure(text=card["note"])
        self.badge.configure(text=card["badge"], fg=KIND_COLOR[card["kind"]])


class Dashboard(ttk.Frame):
    """The result of a comparison at a glance: verdict banner, three number cards and the scan quality checks
    as a table (select a row to read its reason). The "What this says" box is built on `says_parent` (under
    the heatmap) and placed by the caller: `.says`. `data` comes from src.ui.app.dashboard."""

    def __init__(self, parent, says_parent):
        super().__init__(parent)
        ui = config.UI["font"]
        self.columnconfigure(0, weight=1)
        self.banner = tk.Frame(self)
        self.headline = tk.Label(self.banner, anchor="w", fg="white", font=(ui, 14, "bold"))
        self.reason = tk.Label(self.banner, anchor="w", justify="left", fg="white", font=(ui, 9), width=1)
        self.headline.pack(fill="x", padx=12, pady=(8, 0))
        self.reason.pack(fill="x", padx=12, pady=(0, 8))
        self.banner.grid(row=0, column=0, sticky="ew")
        self.banner.bind("<Configure>", lambda e: self.reason.configure(wraplength=max(e.width - 28, 40)))

        self.cards_frame = ttk.Frame(self)
        self.cards = [Card(self.cards_frame) for _ in range(3)]
        for i, card in enumerate(self.cards):
            card.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 8, 0))
            self.cards_frame.columnconfigure(i, weight=1, uniform="cards")
        self.cards_frame.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        self.no_change = ttk.Label(self, text="No change was measured: the scans could not be lined up.",
                                   style="Warn.TLabel")
        self.simulated = ttk.Label(self, style="Warn.TLabel", justify="left", width=1)
        # A simulated scan session hides its change: the result is shown first, the truth only on request,
        # so a live demo can ask "where did it change?" before giving the answer.
        self.reveal = ttk.Button(self, text="Reveal the hidden truth", style="Primary.TButton", command=self.reveal_truth)
        self._truth = None

        self.says = ttk.LabelFrame(says_parent, text="What this says")
        self.says_text = ttk.Label(self.says, justify="left", width=1)
        self.says_text.pack(fill="x", padx=10, pady=(6, 2))
        self.source = ttk.Label(self.says, style="Muted.TLabel", justify="left", width=1)
        self.source.pack(fill="x", padx=10, pady=(0, 6))
        self.says.bind("<Configure>", lambda e: [w.configure(wraplength=max(e.width - 28, 40))
                                                  for w in (self.says_text, self.source)])

        box = ttk.Frame(self)
        box.grid(row=3, column=0, sticky="nsew", pady=(10, 0))
        self.rowconfigure(3, weight=1)
        self.table = ttk.Treeview(box, columns=("scan", "check", "verdict"), show="headings", height=6,
                                  selectmode="browse")
        scroll = ttk.Scrollbar(box, orient="vertical", command=self.table.yview)
        def scrolled(lo, hi):                    # show the scrollbar only when some rows are out of sight
            scroll.set(lo, hi)
            if float(lo) <= 0.0 and float(hi) >= 1.0:
                scroll.pack_forget()
            elif not scroll.winfo_ismapped():
                scroll.pack(side="right", fill="y")

        self.table.configure(yscrollcommand=scrolled)
        for col, text, width in (("scan", "Scan", 110), ("check", "Check", 130), ("verdict", "Verdict", 80)):
            self.table.heading(col, text=text, anchor="w")
            self.table.column(col, width=width, anchor="w", stretch=col != "verdict")
        for verdict in ("pass", "warn", "fail"):
            self.table.tag_configure(verdict, foreground=C[verdict + "_text"])
        self.table.pack(side="left", fill="both", expand=True)
        self.table.bind("<<TreeviewSelect>>", self._select)
        self.why = ttk.Label(self, style="Muted.TLabel", justify="left", text="Select a check to read why.", width=1)
        self.why.grid(row=4, column=0, sticky="ew", pady=(4, 0))
        self.bind("<Configure>", lambda e: [w.configure(wraplength=max(e.width - 8, 40)) for w in (self.why, self.simulated)])
        self._reasons = {}

    def show(self, data):
        color = C[data["verdict"]]
        self.banner.configure(bg=color)
        self.headline.configure(text=data["headline"], bg=color)
        self.reason.configure(text=data["reason"], bg=color)
        if data["cards"]:
            for card, d in zip(self.cards, data["cards"]):
                card.show(d)
            self.no_change.grid_remove()
            self.cards_frame.grid()
        else:
            self.cards_frame.grid_remove()
            self.no_change.grid(row=1, column=0, sticky="w", pady=(10, 0))
        self._truth = data["truth"]
        self.simulated.grid_remove()
        self.reveal.grid_remove()
        if self._truth:
            self.reveal.grid(row=2, column=0, sticky="w", pady=(8, 0))
        elif data["simulated"]:              # the demo, or a simulated scan from another session: no truth to hide
            self.simulated.configure(text="The second scan is SIMULATED (the PDF's Limits say how).")
            self.simulated.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        self.says_text.configure(text=data["says"] + (f"\n\n{data['regions']}" if data.get("regions") else ""))
        self.source.configure(text=data["source"])
        self.table.delete(*self.table.get_children())
        self._reasons = {}
        for scan, name, verdict, reason in data["checks"]:
            self._reasons[self.table.insert("", "end", values=(scan, name, verdict.upper()), tags=(verdict,))] = reason
        self.why.configure(text="Select a check to read why.")

    def reveal_truth(self):
        """Show the hidden change of a simulated session next to what the tool found."""
        self.reveal.grid_remove()
        self.simulated.configure(text=self._truth)
        self.simulated.grid(row=2, column=0, sticky="ew", pady=(8, 0))

    def _select(self, _event):
        for item in self.table.selection():
            self.why.configure(text=self._reasons.get(item, ""))
