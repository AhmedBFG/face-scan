"""Screenshots of the real desktop window for the slides (12 and 13), into presentation/assets/ (git-ignored).

    face3d\\Scripts\\python.exe presentation\\make_screens.py

Opens src.ui.app and shows the saved result of the two HUTUBS scan sessions used in the talk (good and poor scanner),
exactly as after "Simulated scan session". Run the two comparisons first, so their summary.json holds a result:
    face3d\\Scripts\\python.exe -m src.ai.report data\\sim_scans\\<A>.ply data\\sim_scans\\<B>.ply --no-llm --confidence
The status line shows only the PDF's file name: a full path would show the Windows user name on a slide.
make_assets.py crops these screenshots (make_app_pictures).
"""
import sys
import time
from pathlib import Path

from PIL import ImageGrab

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from src.ui.app import App  # noqa: E402

A = Path(__file__).parent / "assets"
SESSIONS = {"good": "sim_hutubs_pp10_good_182313", "poor": "sim_hutubs_pp10_poor_182328"}


def settle(app):
    for _ in range(30):                          # the picture is re-scaled after the window has its size
        app.update()
        time.sleep(0.05)


def shoot(kind, session):
    app = App()
    app.geometry("1652x972+0+0")                 # the size the slide markers are placed for
    app.first.set(f"data\\sim_scans\\{session}_A.ply")
    app.second.set(f"data\\sim_scans\\{session}_B.ply")
    app.preset.set(f"{kind} scanner")
    app.use_llm.set(False)
    settle(app)
    app._summary = config.RESULTS_DIR / f"{session}_A" / "summary.json"
    app._compare_done((0, "", ""))
    app.status.configure(text=f"Done. PDF: {Path(app.pdf).name}")
    for suffix in ("", "_truth"):                # as the result first appears, then after "Reveal the hidden truth"
        if suffix:
            app.dashboard.reveal_truth()
        settle(app)
        x, y = app.winfo_rootx(), app.winfo_rooty()
        out = A / f"window_{kind}{suffix}.png"
        ImageGrab.grab((x, y, x + app.winfo_width(), y + app.winfo_height())).save(out)
        print("wrote", out)
    app.destroy()


if __name__ == "__main__":
    for kind, session in SESSIONS.items():
        shoot(kind, session)
