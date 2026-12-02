"""Makes the pictures of the presentation into presentation/assets/ (git-ignored).

    PYTHONPATH=. face3d\\Scripts\\python.exe presentation\\make_assets.py

  backgrounds   bg_title / bg_content / bg_close .png   navy gradient, glowing dot field, concentric rings
  icons         icon_align / icon_measure / icon_judge / icon_report .png   white glyph on a violet-pink disc
  head renders  head_points / head_wire / head_shaded .png   one HUTUBS head as points, triangles, a surface
                stable_regions .png   the forehead and ear areas used to line the scans up
                align_before / align_after .png   two simulated scans of the same head, shifted and lined up
  noise         noise_profile .png   a 2 mm bump under no noise, noise on every point, and smooth noise
  viewer        viewer_hutubs .png   the Open3D viewer (cropped from viewer_raw.png, made by hand once)

The head is HUTUBS (TU Berlin, CC BY 4.0). Everything here is illustration of the method; the scans in the
alignment pictures are the simulated session scans of src/synthetic/scan_session.py.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config
from src.core.alignment import icp_align, points_in_boxes, region_boxes
from src.viewer.runs import load_target

A = Path(__file__).parent / "assets"
A.mkdir(exist_ok=True)
CARD, NAVY = (12, 31, 102), (5, 14, 51)                         # the deck's card and page colours
VIOLET, FUCHSIA, PINK, SKY, LAV, BLUE = (124, 92, 250), (217, 70, 239), (244, 114, 182), (56, 189, 248), (196, 181, 253), (47, 75, 214)


def lerp(a, b, t):
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))


def ramp(t, stops=(PINK, VIOLET, BLUE)):
    """Colour at t in 0..1 along the stops."""
    t = min(max(t, 0.0), 1.0) * (len(stops) - 1)
    i = min(int(t), len(stops) - 2)
    return lerp(stops[i], stops[i + 1], t - i)


# ---------------------------------------------------------------------------------------------------------
# backgrounds: navy gradient, a halftone dot field that fades out, concentric rings
# ---------------------------------------------------------------------------------------------------------
def make_background(kind):
    W, H, SS = 1920, 1080, 2
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    base = np.array([9, 22, 78], np.float32) + (np.array([4, 10, 40], np.float32) - np.array([9, 22, 78], np.float32)) * (yy / H)[..., None]
    gx, gy, gs = {"title": (0.9, 0.08, 0.5), "content": (0.97, 0.03, 0.3), "close": (0.1, 0.95, 0.45)}[kind]
    glow = np.exp(-(((xx - gx * W) ** 2 + (yy - gy * H) ** 2) / (0.45 * W) ** 2))[..., None] * np.array([70, 30, 140], np.float32) * gs
    im = Image.fromarray(np.clip(base + glow, 0, 255).astype(np.uint8)).convert("RGBA")

    M = 60                                                                              # the dot layer is drawn M px beyond every edge, so that it can drift without showing a border
    dots = Image.new("RGBA", (W + 2 * M, H + 2 * M), (0, 0, 0, 0))
    d = ImageDraw.Draw(dots)
    anchor, radius, spacing, max_r, strength = {"title": ((0, H), 480, 24, 7.5, 0.6), "content": ((0, H), 430, 22, 5.0, 0.45),
                                                 "close": ((W, 0), 700, 24, 8.0, 0.9)}[kind]
    for gy_ in np.arange(-M, H + M + spacing, spacing):
        for gx_ in np.arange(-M, W + M + spacing, spacing):
            t = np.hypot(gx_ - anchor[0], gy_ - anchor[1]) / radius
            if t >= 1.0:
                continue
            r = max_r * (1 - t) ** 1.15
            if r < 0.8:
                continue
            c = tuple(int(v) for v in ramp(t))
            x, y = gx_ + M, gy_ + M
            d.ellipse((x - r, y - r, x + r, y + r), fill=c + (int(255 * strength * (1 - t) ** 0.7),))
    # Three files per background, so that PowerPoint can animate the two moving layers (a slide background cannot move):
    # bg_<kind>.png = the gradient with its glow (the layout background), dots_<kind>.png = the dot field (full slide, transparent),
    # rings_<kind>.png = the rings, a square centred on the ring centre so that scaling it keeps the centre in place.
    dots.save(A / f"dots_{kind}.png")
    im.convert("RGB").save(A / f"bg_{kind}.png")

    R = 900                                                                             # rings stay within R px of their centre and fade out
    rings = Image.new("RGBA", (2 * R * SS, 2 * R * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(rings)
    cx, cy, alpha, r0 = {"title": (W * 0.97, H * 0.02, 170, 230), "content": (W * 0.99, H * 0.0, 70, 300), "close": (W * 0.03, H * 1.0, 150, 230)}[kind]
    for r in np.arange(r0, R, 52):
        t = (r - r0) / (R - r0)
        c = tuple(int(v) for v in ramp(t, (PINK, VIOLET, BLUE)))
        a = int(alpha * (1 - t) ** 0.9)
        d.ellipse(((R - r) * SS, (R - r) * SS, (R + r) * SS, (R + r) * SS), outline=c + (a,), width=6 * SS)
    rings = rings.resize((2 * R, 2 * R), Image.LANCZOS)
    rings = Image.alpha_composite(rings.filter(ImageFilter.GaussianBlur(9)), rings)    # a soft glow under the crisp lines
    rings.resize((1200, 1200), Image.LANCZOS).save(A / f"rings_{kind}.png", optimize=True)   # 96 dpi when shown 12.5 in wide: smooth lines need no more
    return {"ring_cx": cx / W, "ring_cy": cy / H, "ring_r": R / W, "dots_margin": M / W}   # as shares of the slide width/height, for build_deck.js


def make_orbs(N=800):
    """Big soft colour glows (a blurred disc: opaque in the middle, fading smoothly to nothing at the rim). Moved slowly along
    curved paths they give the background depth; they have no edge that could look like a sliding picture."""
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    r = np.hypot(xx - N / 2, yy - N / 2) / (N / 2)
    fall = np.clip(1 - r, 0, 1) ** 2.2                                                   # smooth falloff, exactly 0 at the rim
    for name, rgb in (("violet", VIOLET), ("pink", FUCHSIA), ("blue", BLUE)):
        px = np.zeros((N, N, 4), np.uint8)
        px[..., :3] = rgb
        px[..., 3] = (200 * fall).astype(np.uint8)
        Image.fromarray(px).save(A / f"orb_{name}.png", optimize=True)


# ---------------------------------------------------------------------------------------------------------
# icons: a white glyph on a violet-pink disc
# ---------------------------------------------------------------------------------------------------------
def make_icon(kind, S=256):
    SS = 4
    N = S * SS
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    t = ((xx + yy) / (2 * N))[..., None]
    grad = (np.array(VIOLET, np.float32) * (1 - t) + np.array(FUCHSIA, np.float32) * t).astype(np.uint8)
    disc = Image.fromarray(grad).convert("RGBA")
    mask = Image.new("L", (N, N), 0)
    ImageDraw.Draw(mask).ellipse((8 * SS, 8 * SS, N - 8 * SS, N - 8 * SS), fill=255)
    disc.putalpha(mask)
    d = ImageDraw.Draw(disc)
    s = lambda *pts: [v * SS for v in pts]
    W = 11 * SS
    if kind == "align":                                                                # two overlapping outlines
        d.ellipse(s(66, 70, 166, 170), outline="white", width=W)
        d.ellipse(s(92, 88, 192, 188), outline="white", width=W)
    elif kind == "measure":                                                            # a surface with a bump and an arrow up
        xs = np.linspace(58, 198, 80)
        ys = 178 - 52 * np.exp(-((xs - 128) / 22) ** 2)
        d.line([v * SS for p in zip(xs, ys) for v in p], fill="white", width=W - 2 * SS, joint="curve")
        d.line(s(128, 112, 128, 66), fill="white", width=W - 2 * SS)
        d.polygon(s(128, 54, 108, 82, 148, 82), fill="white")
    elif kind == "judge":                                                              # noise under a dashed line, one peak above it
        for x in range(58, 200, 24):
            d.line(s(x, 120, x + 13, 120), fill=(255, 220, 140), width=W - 3 * SS)
        pts = [(58, 170), (76, 160), (92, 174), (108, 162), (120, 172), (130, 70), (140, 170), (156, 160), (172, 172), (198, 164)]
        d.line([v * SS for p in pts for v in p], fill="white", width=W - 2 * SS, joint="curve")
    elif kind == "report":                                                             # a page with lines
        d.rounded_rectangle(s(76, 56, 180, 200), radius=12 * SS, outline="white", width=W)
        for y, x2 in ((98, 152), (128, 152), (158, 124)):
            d.line(s(98, y, x2, y), fill="white", width=W - 3 * SS)
    elif kind == "medical":                                                            # a plus sign
        d.rounded_rectangle(s(108, 62, 148, 194), radius=8 * SS, fill="white")
        d.rounded_rectangle(s(62, 108, 194, 148), radius=8 * SS, fill="white")
    elif kind == "dental":                                                             # a tooth: two bumps on top, two roots
        tooth = [(84, 90), (96, 70), (116, 68), (128, 80), (140, 68), (160, 70), (172, 90), (172, 112), (164, 134), (160, 186),
                 (148, 196), (138, 160), (128, 150), (118, 160), (108, 196), (96, 186), (92, 134), (84, 112)]
        d.polygon(s(*[v for p in tooth for v in p]), fill="white")
        d.line(s(*[v for p in tooth + tooth[:1] for v in p]), fill="white", width=6 * SS, joint="curve")   # rounds the corners a little
    elif kind == "cosmetic":                                                           # a sparkle
        d.polygon(s(128, 54, 142, 114, 202, 128, 142, 142, 128, 202, 114, 142, 54, 128, 114, 114), fill="white")
        d.polygon(s(190, 52, 196, 72, 216, 78, 196, 84, 190, 104, 184, 84, 164, 78, 184, 72), fill="white")
    elif kind == "sport":                                                              # a dumbbell
        d.line(s(84, 128, 172, 128), fill="white", width=W + 2 * SS)
        for x0, x1 in ((62, 86), (170, 194)):
            d.rounded_rectangle(s(x0, 88, x1, 168), radius=6 * SS, fill="white")
        for x0, x1 in ((46, 62), (194, 210)):
            d.rounded_rectangle(s(x0, 108, x1, 148), radius=5 * SS, fill="white")
    elif kind == "fit":                                                                # glasses
        d.ellipse(s(48, 94, 118, 164), outline="white", width=W)
        d.ellipse(s(138, 94, 208, 164), outline="white", width=W)
        d.line(s(116, 118, 140, 118), fill="white", width=W - 2 * SS)
    elif kind == "industry":                                                           # a gear
        for ang in np.deg2rad(np.arange(0, 360, 45)):
            c, sn = np.cos(ang), np.sin(ang)
            corners = [(128 + r * c - w_ * sn, 128 + r * sn + w_ * c) for r, w_ in ((46, -11), (46, 11), (72, 11), (72, -11))]
            d.polygon([v * SS for p in corners for v in p], fill="white")
        d.ellipse(s(68, 68, 188, 188), fill="white")
        d.ellipse(s(104, 104, 152, 152), fill=(158, 82, 245))
    disc.resize((S, S), Image.LANCZOS).save(A / f"icon_{kind}.png")


# ---------------------------------------------------------------------------------------------------------
# renders of the head with Open3D (offscreen), on the card colour so they blend into a card
# ---------------------------------------------------------------------------------------------------------
def render(geoms, name, front=(0, 0, 1), zoom=0.62, size=900, point_size=3.0, lookat=None, bg=CARD):
    vis = o3d.visualization.Visualizer()
    vis.create_window(width=size, height=size, visible=False)
    for g in geoms:
        vis.add_geometry(g)
    opt = vis.get_render_option()
    opt.background_color = np.array(bg) / 255.0
    opt.point_size = point_size
    opt.mesh_show_back_face = True
    opt.line_width = 1.0
    ctr = vis.get_view_control()
    ctr.set_front(list(np.array(front) / np.linalg.norm(front)))
    ctr.set_up([0, 1, 0])
    ctr.set_lookat(list(lookat if lookat is not None else geoms[0].get_center()))
    ctr.set_zoom(zoom)
    vis.poll_events()
    vis.update_renderer()
    vis.capture_screen_image(str(A / name), do_render=True)
    vis.destroy_window()


def colored_cloud(points, colors):
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(points)
    pc.colors = o3d.utility.Vector3dVector(np.clip(np.asarray(colors, float), 0, 1))
    return pc


def make_head_renders():
    head, _ = load_target(config.HUTUBS_DIR / "hutubs_pp10_mm.ply")
    v = np.asarray(head.vertices)
    three_quarter = (0.55, 0.12, 1.0)
    # 1 points: the vertices coloured from pink (top) to sky blue (bottom)
    h = (v[:, 1] - v[:, 1].min()) / np.ptp(v[:, 1])
    render([colored_cloud(v, [np.array(ramp(1 - x, (PINK, VIOLET, SKY))) / 255 for x in h])], "head_points.png", three_quarter, point_size=2.6)
    # 2 triangles: a coarse copy so that single triangles can be seen
    coarse = head.simplify_quadric_decimation(target_number_of_triangles=5000)
    ls = o3d.geometry.LineSet.create_from_triangle_mesh(coarse)
    ls.paint_uniform_color(np.array(SKY) / 255)
    render([ls], "head_wire.png", three_quarter, lookat=coarse.get_center())
    # 3 surface: shaded
    shaded = o3d.geometry.TriangleMesh(head)
    shaded.compute_vertex_normals()
    shaded.paint_uniform_color(np.array(LAV) / 255 * 0.92)
    render([shaded], "head_shaded.png", three_quarter)
    # stable regions: the areas the alignment uses
    boxes = region_boxes(v, config.PROFILES[config.ACTIVE_PROFILE])
    inside = points_in_boxes(v, boxes)
    col = np.where(inside[:, None], np.array(PINK) / 255, np.array((95, 112, 175)) / 255)
    render([colored_cloud(v, col)], "stable_regions.png", (0.75, 0.2, 1.0), point_size=3.2)


def make_alignment_renders():
    pairs = sorted((ROOT / "data" / "sim_scans").glob("sim_hutubs_pp10_good_*_A.ply"), key=lambda p: p.stat().st_mtime)
    if not pairs:
        print("no HUTUBS good-scanner session in data/sim_scans: alignment pictures skipped (press the session button on a HUTUBS head)")
        return
    a, _ = load_target(pairs[-1])
    b, _ = load_target(str(pairs[-1]).replace("_A.ply", "_B.ply"))
    aligned = o3d.geometry.TriangleMesh(b)
    aligned.transform(icp_align(b, a).transform)
    centre = a.get_center()
    for name, second in (("align_before.png", b), ("align_after.png", aligned)):
        pa = np.asarray(a.vertices)[::3]                                                  # sparse points: both colours stay visible
        pb = np.asarray(second.vertices)[::3]
        render([colored_cloud(pa, np.tile(np.array(SKY) / 255, (len(pa), 1))), colored_cloud(pb, np.tile(np.array(PINK) / 255, (len(pb), 1)))],
               name, (0.95, 0.12, 0.3), zoom=0.5, point_size=3.4, lookat=centre)         # from the side: shifts and turns show best


# ---------------------------------------------------------------------------------------------------------
# the noise explainer: a surface profile with a 2 mm bump
# ---------------------------------------------------------------------------------------------------------
def make_noise_profile():
    plt.rcParams["font.family"] = "Segoe UI"
    x = np.linspace(-60, 60, 600)
    bump = np.where(np.abs(x) < 20, 1.0 * (1 + np.cos(np.pi * x / 20)), 0.0)           # 2 mm high, 40 mm wide
    independent = np.random.default_rng(11).normal(0, 0.55, x.size)
    inside, outside = np.abs(x) < 20, (np.abs(x) > 28) & (np.abs(x) < 54)
    for seed in range(500):                                                              # a smooth wave that fools the eye:
        wave = gaussian_filter1d(np.random.default_rng(seed).normal(0, 1, x.size), 24)  # neighbouring points move together
        wave *= 0.95 / wave.std()
        if (bump + wave)[outside].max() > 1.15 * (bump + wave)[inside].max() and (bump + wave)[inside].max() < 1.9:
            break                                                                        # a false peak outside, taller than the real one
    panels = [("1   A clean scan", bump, "the 2 mm bump is easy to see"),
              ("2   Noise on every point", bump + independent, "averaging cancels it: the bump is still there"),
              ("3   Noise that moves together", bump + wave, "averaging cannot cancel it: the bump is hidden")]
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.7), facecolor=np.array(CARD) / 255)       # not sharey: shared axes share the hidden labels
    fig.subplots_adjust(left=0.07, right=0.995, top=0.8, bottom=0.2, wspace=0.06)
    lo, hi = -3.2, 3.9
    for n, (ax, (title, y, note)) in enumerate(zip(axes, panels)):
        ax.set_facecolor(np.array(CARD) / 255)
        ax.fill_between(x, 0, bump, color=np.array(PINK) / 255, alpha=0.28, linewidth=0)
        ax.plot(x, np.zeros_like(x), color=np.array((120, 135, 200)) / 255, lw=1, ls=(0, (4, 4)))
        ax.plot(x, y, color="white", lw=2.2, solid_capstyle="round")
        ax.set_xlim(-60, 60)
        ax.set_ylim(lo, hi)
        ax.set_title(title, color="white", fontsize=17, fontweight="bold", loc="left", pad=12)
        ax.text(-58, lo + 0.25, note, color=np.array(LAV) / 255, fontsize=13)
        ax.set_xticks([])
        ax.set_yticks([-2, 0, 2])
        ax.set_yticklabels(["-2 mm", "0", "+2 mm"] if n == 0 else [], color=np.array((150, 165, 220)) / 255, fontsize=12)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    axes[0].text(0, 2.45, "real bump", color=np.array(PINK) / 255, fontsize=13, ha="center", fontweight="bold")
    y3 = bump + wave
    peak = np.argmax(np.where(outside, y3, -9))
    axes[2].annotate("a false bump", xy=(x[peak], y3[peak] + 0.1), xytext=(x[peak] - 14, 3.25), color=np.array(SKY) / 255, fontsize=13,
                     fontweight="bold", ha="center", arrowprops=dict(arrowstyle="->", color=np.array(SKY) / 255, lw=2))
    fig.savefig(A / "noise_profile.png", dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def make_viewer_crop():
    raw = A / "viewer_raw.png"
    if raw.exists():
        im = Image.open(raw).convert("RGB")
        w, h = im.size
        im.crop((int(w * 0.27), int(h * 0.11), int(w * 0.74), int(h * 0.9))).save(A / "viewer_hutubs.png")
    else:
        print("viewer_raw.png missing: viewer picture skipped")


def _crop(src, box, out, fractions=False):
    """Crop `src` to `box` (pixels, or shares of the size with fractions=True) into assets/`out`; say so if missing."""
    if not Path(src).exists():
        print(f"{Path(src).name} missing: {out} skipped")
        return
    im = Image.open(src).convert("RGB")
    if fractions:
        box = (int(box[0] * im.width), int(box[1] * im.height), int(box[2] * im.width), int(box[3] * im.height))
    im.crop(box).save(A / out)


def make_app_pictures():
    """The app window, the demo results, a report page, a history chart and the how-sure maps, all from the two
    simulated HUTUBS scan sessions of the talk (sim_hutubs_pp10_good_182313 and _poor_182328).

    window_*.png: screenshots of the real window made by presentation/make_screens.py (1652 x 972 px). The status line
    and the disclaimer under it are cut off.
    report_raw.png: page 1 of the good session's PDF rendered to an image (Windows.Data.Pdf, 2188 px wide).
    history chart: results/hutubs_pp10_mm/m7_history.png from `python -m src.ai.history --demo --mesh <hutubs head>`;
    only its left panel is used (volume and landmark panels are too much for one slide).
    how-sure maps: results/<session>_A/m5_confidence.png of `src.ai.report ... --confidence`; only the front view.
    """
    _crop(A / "window_good.png", (0, 0, 1652, 892), "app_window.png")
    # the verdict, the three numbers and the revealed truth: 778 px wide like the pictures the slide was laid out for
    _crop(A / "window_good_truth.png", (25, 318, 803, 660), "good_crop.png")
    _crop(A / "window_poor_truth.png", (25, 318, 803, 704), "poor_crop.png")
    _crop(A / "report_raw.png", (0.07, 0.0, 0.93, 0.462), "report_top.png", fractions=True)   # header to "Scan quality"
    _crop(ROOT / "results" / "hutubs_pp10_mm" / "m7_history.png", (0, 0.15, 0.335, 0.93), "history_left.png", fractions=True)
    for kind, session in (("good", "sim_hutubs_pp10_good_182313"), ("poor", "sim_hutubs_pp10_poor_182328")):
        _crop(ROOT / "results" / f"{session}_A" / "m5_confidence.png", (0.385, 0.165, 0.615, 0.875),
              f"sure_{kind}.png", fractions=True)


if __name__ == "__main__":
    import json
    layers = {kind: make_background(kind) for kind in ("title", "content", "close")}
    (A / "backdrop.json").write_text(json.dumps(layers))
    make_orbs()
    for kind in ("align", "measure", "judge", "report", "medical", "dental", "cosmetic", "sport", "fit", "industry"):
        make_icon(kind)
    make_head_renders()
    make_alignment_renders()
    make_noise_profile()
    make_viewer_crop()
    make_app_pictures()
    print("wrote", ", ".join(sorted(p.name for p in A.glob("*.png"))))
