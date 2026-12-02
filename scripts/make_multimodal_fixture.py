"""Build the small test lecture PDF used by the tests and the multimodal eval."""

import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = ROOT / "eval" / "fixtures" / "multimodal_lecture.pdf"

WORKLOAD = [
    ["Process", "Arrival Time (ms)", "Burst Time (ms)", "Priority"],
    ["P1", "0", "8", "3"],
    ["P2", "1", "4", "1"],
    ["P3", "2", "9", ""],          # empty on purpose: must stay empty
    ["P4", "3", "5", "2"],
    ["P5", "4", "2", "4"],
]
CHART = [("FCFS", 10.4), ("SJF", 5.2), ("Round Robin", 7.8)]
RR_PROCESSES = ["P1", "P2", "P3", "P4", "P5"]


def _paragraph(page, y, text, size=11):
    rect = pymupdf.Rect(72, y, page.rect.width - 72, page.rect.height - 60)
    page.insert_textbox(rect, text, fontsize=size, fontname="helv")


def _ruled_table(page, top, rows, widths, row_height=18, size=9):
    x = 72
    xs = [x]
    for w in widths:
        xs.append(xs[-1] + w)
    ys = [top + i * row_height for i in range(len(rows) + 1)]
    for xv in xs:
        page.draw_line((xv, ys[0]), (xv, ys[-1]), width=0.7)
    for yv in ys:
        page.draw_line((xs[0], yv), (xs[-1], yv), width=0.7)
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            if value:
                page.insert_text((xs[c] + 4, ys[r] + row_height - 5), value, fontsize=size)
    return ys[-1]


def _logo_png() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=60, height=60)
    page.draw_circle((30, 30), 26, color=(0.1, 0.3, 0.7), fill=(0.1, 0.3, 0.7))
    page.insert_text((14, 36), "SM", fontsize=18, color=(1, 1, 1))
    png = page.get_pixmap(dpi=144).tobytes("png")
    doc.close()
    return png


def _chart_png() -> bytes:
    """Bar chart drawn on a scratch page, then rasterised: the values exist only as pixels."""
    doc = pymupdf.open()
    page = doc.new_page(width=360, height=260)
    page.insert_text((70, 24), "Average waiting time by algorithm", fontsize=13)
    left, bottom, top = 60, 220, 50
    page.draw_line((left, top), (left, bottom), width=1)            # y axis
    page.draw_line((left, bottom), (340, bottom), width=1)          # x axis
    page.insert_text((8, 40), "Waiting time (ms)", fontsize=8)
    for tick in range(0, 13, 4):
        y = bottom - tick * (bottom - top) / 12
        page.insert_text((40, y + 3), str(tick), fontsize=8)
    colors = [(0.85, 0.3, 0.3), (0.3, 0.65, 0.3), (0.3, 0.45, 0.85)]
    for i, ((name, value), color) in enumerate(zip(CHART, colors)):
        x0 = left + 25 + i * 92
        y0 = bottom - value * (bottom - top) / 12
        page.draw_rect(pymupdf.Rect(x0, y0, x0 + 55, bottom), color=color, fill=color)
        page.insert_text((x0 + 12, y0 - 5), f"{value}", fontsize=10)
        page.insert_text((x0, bottom + 14), name, fontsize=9)
    png = page.get_pixmap(dpi=150).tobytes("png")
    doc.close()
    return png


def _scanned_png(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(72, 72, 540, 760), text, fontsize=13, fontname="helv")
    png = page.get_pixmap(dpi=150).tobytes("png")
    doc.close()
    return png


def _state_diagram(page):
    boxes = {
        "New": pymupdf.Rect(72, 150, 162, 185),
        "Ready": pymupdf.Rect(232, 150, 322, 185),
        "Running": pymupdf.Rect(400, 150, 490, 185),
        "Waiting": pymupdf.Rect(316, 290, 406, 325),
        "Terminated": pymupdf.Rect(400, 400, 500, 435),
    }
    for name, box in boxes.items():
        page.draw_rect(box, color=(0, 0, 0), fill=(0.92, 0.95, 1), width=1)
        page.insert_text((box.x0 + 8, box.y0 + 22), name, fontsize=11)

    def arrow(p, q, label, label_at):
        page.draw_line(p, q, width=1)
        # arrow head
        d = pymupdf.Point(q) - pymupdf.Point(p)
        length = (d.x ** 2 + d.y ** 2) ** 0.5
        ux, uy = d.x / length, d.y / length
        a = pymupdf.Point(q.x - 8 * ux + 4 * uy, q.y - 8 * uy - 4 * ux)
        b = pymupdf.Point(q.x - 8 * ux - 4 * uy, q.y - 8 * uy + 4 * ux)
        page.draw_polyline([a, q, b], width=1)
        page.insert_text(label_at, label, fontsize=8)

    P = pymupdf.Point
    arrow(P(162, 160), P(232, 160), "admitted", (170, 152))
    arrow(P(322, 160), P(400, 160), "scheduler dispatch", (318, 146))
    arrow(P(400, 178), P(322, 178), "interrupt", (338, 194))
    arrow(P(445, 185), P(380, 290), "I/O or event wait", (420, 240))
    arrow(P(330, 290), P(277, 185), "I/O or event completion", (190, 245))
    arrow(P(470, 185), P(450, 400), "exit", (465, 300))


def build_fixture(path: Path = DEFAULT_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    logo = _logo_png()
    doc = pymupdf.open()

    page = doc.new_page()                                                   # 1
    page.insert_text((72, 90), "Operating Systems - Lecture 4: CPU Scheduling", fontsize=16)
    _paragraph(page, 120, "CPU scheduling decides which process in the ready queue gets the CPU next. "
               "Good scheduling improves CPU utilization and throughput and reduces waiting time. "
               "This lecture covers First Come First Served, Shortest Job First and Round Robin.")
    page.insert_image(pymupdf.Rect(500, 30, 550, 80), stream=logo)

    page = doc.new_page()                                                   # 2
    page.insert_text((72, 90), "FCFS and SJF", fontsize=14)
    _paragraph(page, 110, "FCFS stands for First Come First Served. Processes are served in the order "
               "they arrive; it is simple but a long process can delay all the short ones behind it "
               "(the convoy effect). SJF stands for Shortest Job First. It is non-preemptive in its basic "
               "form and always picks the process with the smallest burst time, which favours short jobs "
               "and gives the minimum average waiting time for a given set of processes.")
    page.insert_image(pymupdf.Rect(500, 30, 550, 80), stream=logo)

    page = doc.new_page()                                                   # 3
    page.insert_text((72, 80), "Example workload", fontsize=14)
    page.insert_text((72, 108), "Table 1: Process workload used in the examples", fontsize=10)
    _ruled_table(page, 115, WORKLOAD, [80, 120, 120, 80])
    _paragraph(page, 250, "A lower priority number means a higher priority.")

    page = doc.new_page()                                                   # 4
    page.insert_text((72, 80), "Comparing the algorithms", fontsize=14)
    page.insert_image(pymupdf.Rect(110, 110, 470, 370), stream=_chart_png())
    page.insert_text((110, 390), "Figure 1: Comparison of the three algorithms on the workload of Table 1.",
                     fontsize=9)

    page = doc.new_page()                                                   # 5
    page.insert_text((72, 80), "Process states", fontsize=14)
    _state_diagram(page)
    page.insert_text((72, 480), "Figure 2: Process state diagram.", fontsize=9)

    page = doc.new_page()                                                   # 6
    page.insert_text((72, 90), "Round Robin", fontsize=14)
    _paragraph(page, 110, "Round Robin is a preemptive algorithm designed for time-sharing systems. "
               "Every process gets the CPU for at most one time quantum; in our examples the time quantum "
               "is 4 ms. When the quantum expires the process is preempted and moved to the end of the "
               "ready queue. A very large quantum makes Round Robin behave like FCFS.")
    page.insert_image(pymupdf.Rect(500, 30, 550, 80), stream=logo)

    page = doc.new_page()                                                   # 7 (scanned)
    page.insert_image(page.rect, stream=_scanned_png(
        "Starvation and Aging\n\nIn priority scheduling a low priority process may wait forever. "
        "This problem is called starvation. The solution is aging: the system gradually increases "
        "the priority of processes that have been waiting in the ready queue for a long time."))

    page = doc.new_page()                                                   # 8
    page.insert_text((72, 60), "Table 2: Round Robin time slots (quantum = 4 ms)", fontsize=10)
    slots = [["Time slot (ms)", "Running process", "Queue position"]]
    for k in range(30):
        slots.append([f"{4 * k}-{4 * k + 4}", RR_PROCESSES[k % 5], str(k % 5 + 1)])
    _ruled_table(page, 70, slots, [120, 120, 120], row_height=17, size=8)

    doc.save(path, garbage=3, deflate=True)
    doc.close()
    return path


if __name__ == "__main__":
    out = build_fixture(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PATH)
    print(f"Saved {out}")
