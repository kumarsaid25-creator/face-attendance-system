"""
dashboard.py
------------
Flask admin dashboard (extra feature).

Routes
------
    /                     Today's attendance + registered students
    /reports              30-day attendance chart (Chart.js)
    /date/<YYYY-MM-DD>    Attendance for a specific day
    /export               Download ALL records as an Excel workbook
    /export/<YYYY-MM-DD>  Download one day as Excel

Run:
    python dashboard.py
    → http://127.0.0.1:5000
"""

from __future__ import annotations

import io
import os
from datetime import datetime

from flask import Flask, render_template_string, send_file

from attendance import AttendanceManager
from utils import DATASET_DIR, ensure_dirs

ensure_dirs()
app = Flask(__name__)
attendance = AttendanceManager()

# --------------------------------------------------------------------------- #
# Dark-themed base template (Chart.js loaded from CDN on the reports page)
# --------------------------------------------------------------------------- #

BASE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ title }} · Attendance Admin</title>
<style>
  :root {
    --bg: #101418; --panel: #171d24; --line: #232c36;
    --ink: #e8edf2; --muted: #8b98a5; --accent: #e8b04b;
    --ok: #57c785; --warn: #e35d5d;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--ink);
    font: 15px/1.6 "Segoe UI", system-ui, sans-serif;
  }
  header {
    display: flex; align-items: baseline; gap: 24px;
    padding: 20px 32px; border-bottom: 1px solid var(--line);
  }
  header h1 { font-size: 18px; margin: 0; letter-spacing: .04em; }
  header h1 span { color: var(--accent); }
  nav a {
    color: var(--muted); text-decoration: none; margin-right: 18px;
    padding-bottom: 4px;
  }
  nav a:hover, nav a.active { color: var(--ink); border-bottom: 2px solid var(--accent); }
  main { max-width: 960px; margin: 32px auto; padding: 0 24px; }
  .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin-bottom: 28px; }
  .card { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 18px 20px; }
  .card .num { font-size: 32px; font-weight: 600; color: var(--accent); font-variant-numeric: tabular-nums; }
  .card .lbl { color: var(--muted); font-size: 13px; text-transform: uppercase; letter-spacing: .08em; }
  table { width: 100%; border-collapse: collapse; background: var(--panel); border: 1px solid var(--line); border-radius: 10px; overflow: hidden; }
  th, td { padding: 10px 16px; text-align: left; border-bottom: 1px solid var(--line); }
  th { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .08em; }
  td.time { font-family: ui-monospace, monospace; color: var(--muted); }
  .status { color: var(--ok); }
  .btn {
    display: inline-block; margin: 18px 0; padding: 9px 18px;
    background: var(--accent); color: #14100a; border-radius: 8px;
    text-decoration: none; font-weight: 600;
  }
  .empty { color: var(--muted); padding: 28px; text-align: center; }
  canvas { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 12px; }
</style>
</head>
<body>
<header>
  <h1>Attendance <span>Admin</span></h1>
  <nav>
    <a href="/" class="{{ 'active' if title == 'Today' }}">Today</a>
    <a href="/reports" class="{{ 'active' if title == 'Reports' }}">Reports</a>
    <a href="/export">Export all (Excel)</a>
  </nav>
</header>
<main>{{ body|safe }}</main>
</body>
</html>
"""


def page(title: str, body: str) -> str:
    return render_template_string(BASE, title=title, body=body)


def registered_students() -> list[str]:
    """Names derived from the dataset/ folder."""
    if not os.path.isdir(DATASET_DIR):
        return []
    names = set()
    for entry in os.listdir(DATASET_DIR):
        base = entry if os.path.isdir(os.path.join(DATASET_DIR, entry)) \
            else os.path.splitext(entry)[0]
        if not entry.startswith("."):
            names.add(base.replace("_", " "))
    return sorted(names)


def rows_table(rows: list[dict]) -> str:
    if not rows:
        return '<div class="empty">No attendance records for this view yet. ' \
               'Run <code>python app.py</code> to start marking.</div>'
    trs = "".join(
        f"<tr><td>{r['name']}</td><td class='time'>{r['date']}</td>"
        f"<td class='time'>{r['time']}</td>"
        f"<td class='status'>{r['status']}</td></tr>"
        for r in rows
    )
    return (f"<table><tr><th>Name</th><th>Date</th><th>Time</th>"
            f"<th>Status</th></tr>{trs}</table>")


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #

@app.route("/")
def index():
    today = datetime.now().strftime("%Y-%m-%d")
    rows = attendance.records(date=today)
    students = registered_students()
    absent = len(students) - len(rows) if students else 0

    body = f"""
    <div class="cards">
      <div class="card"><div class="num">{len(rows)}</div>
        <div class="lbl">Present today</div></div>
      <div class="card"><div class="num">{max(absent, 0)}</div>
        <div class="lbl">Not yet marked</div></div>
      <div class="card"><div class="num">{len(students)}</div>
        <div class="lbl">Registered students</div></div>
    </div>
    <a class="btn" href="/export/{today}">Download today as Excel</a>
    {rows_table(rows)}
    """
    return page("Today", body)


@app.route("/date/<date>")
def by_date(date):
    return page(date, rows_table(attendance.records(date=date)))


@app.route("/reports")
def reports():
    counts = attendance.daily_counts(limit_days=30)
    labels = [d for d, _ in counts]
    values = [c for _, c in counts]
    body = f"""
    <canvas id="chart" height="120"></canvas>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
    <script>
      new Chart(document.getElementById('chart'), {{
        type: 'bar',
        data: {{
          labels: {labels},
          datasets: [{{
            label: 'Students present',
            data: {values},
            backgroundColor: '#e8b04b',
            borderRadius: 6
          }}]
        }},
        options: {{
          scales: {{
            x: {{ ticks: {{ color: '#8b98a5' }}, grid: {{ color: '#232c36' }} }},
            y: {{ ticks: {{ color: '#8b98a5', precision: 0 }}, grid: {{ color: '#232c36' }} }}
          }},
          plugins: {{ legend: {{ labels: {{ color: '#e8edf2' }} }} }}
        }}
      }});
    </script>
    <h3 style="margin-top:32px">All records</h3>
    {rows_table(attendance.records())}
    """
    return page("Reports", body)


def _excel_response(rows: list[dict], filename: str):
    """Build an .xlsx in memory with openpyxl and stream it."""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill

    wb = Workbook()
    ws = wb.active
    ws.title = "Attendance"
    ws.append(["Name", "Date", "Time", "Status"])
    header_fill = PatternFill("solid", fgColor="1F2933")
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = header_fill
    for r in rows:
        ws.append([r["name"], r["date"], r["time"], r["status"]])
    for col, width in zip("ABCD", (28, 14, 12, 12)):
        ws.column_dimensions[col].width = width

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return send_file(
        buf, as_attachment=True, download_name=filename,
        mimetype="application/vnd.openxmlformats-officedocument"
                 ".spreadsheetml.sheet",
    )


@app.route("/export")
def export_all():
    return _excel_response(attendance.records(), "attendance_all.xlsx")


@app.route("/export/<date>")
def export_date(date):
    return _excel_response(
        attendance.records(date=date), f"attendance_{date}.xlsx"
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
