"""
MedRoute AI — Report Generator  v5.0
========================================
Generates automated reports:
- Daily detection reports (text + JSON + CSV)
- Violation summary reports
- System performance reports

Saves to reports/ folder and Firebase /reports/YYYY-MM-DD/
"""

import os
import time
import datetime
import threading
import schedule

from logger import get_logger
from config import (
    REPORTS_FOLDER, FB_PATH_REPORTS, FB_PATH_VIOLATIONS,
    FB_PATH_VEHICLES, FB_PATH_AMBULANCE_STATS,
    FB_PATH_TRAFFIC, REPORT_TIME,
)

log = get_logger("reports")


def generate_daily_report(db_ref=None, target_date=None):
    """
    Generate a daily report for the given date (defaults to yesterday).
    """
    if target_date is None:
        target_date = (datetime.datetime.now() - datetime.timedelta(days=1)).strftime("%Y-%m-%d")

    log.info(f"Generating daily report for {target_date}...")
    os.makedirs(REPORTS_FOLDER, exist_ok=True)

    report = {
        "date": target_date,
        "generated_at": datetime.datetime.now().isoformat(),
        "total_vehicles_detected": 0,
        "total_ambulances_detected": 0,
        "total_violations": 0,
        "average_response_time_ms": 0,
        "peak_traffic_hours": [],
        "top_10_violators": [],
        "congestion_summary": {},
    }

    if db_ref is not None:
        try:
            # ── Ambulance stats ──
            amb_stats = db_ref.reference(FB_PATH_AMBULANCE_STATS).get()
            if amb_stats:
                report["total_ambulances_detected"] = amb_stats.get("total_detections_today", 0)
                report["average_response_time_ms"] = amb_stats.get("avg_response_time_ms", 0)
                report["busiest_junction"] = amb_stats.get("busiest_junction", "none")
                report["busiest_hour"] = amb_stats.get("busiest_hour", "none")

            # ── Violations ──
            violations = db_ref.reference(FB_PATH_VIOLATIONS).get()
            if violations and isinstance(violations, dict):
                today_violations = [
                    v for v in violations.values()
                    if isinstance(v, dict) and v.get("timestamp", "").startswith(target_date)
                ]
                report["total_violations"] = len(today_violations)

            # ── Vehicles ──
            vehicles = db_ref.reference(FB_PATH_VEHICLES).get()
            if vehicles and isinstance(vehicles, dict):
                report["total_vehicles_detected"] = len(vehicles)

                # Top 10 violators
                violators = [
                    {"plate": plate, "violations": v.get("violations", 0),
                     "status": v.get("status", "normal")}
                    for plate, v in vehicles.items()
                    if isinstance(v, dict) and v.get("violations", 0) > 0
                ]
                violators.sort(key=lambda x: x["violations"], reverse=True)
                report["top_10_violators"] = violators[:10]

            # ── Traffic analytics ──
            traffic = db_ref.reference(FB_PATH_TRAFFIC).get()
            if traffic and isinstance(traffic, dict):
                for jid, data in traffic.items():
                    if isinstance(data, dict):
                        report["congestion_summary"][jid] = {
                            "congestion_level": data.get("congestion_level", "LOW"),
                            "vehicles_per_minute": data.get("vehicles_per_minute", 0),
                            "peak_hour": data.get("peak_hour", False),
                        }

        except Exception as e:
            log.error(f"Failed to fetch data for report: {e}")

    # ── Save in multiple formats ──
    report_text = _format_report(report)
    _save_report_multi(report, report_text, target_date, db_ref)
    return report


def _save_report_multi(report, report_text, target_date, db_ref):
    """Save report in text, JSON, and CSV formats."""
    import json, csv
    os.makedirs(REPORTS_FOLDER, exist_ok=True)

    # Text report
    txt_path = os.path.join(REPORTS_FOLDER, f"daily_report_{target_date}.txt")
    try:
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(report_text)
        log.info(f"Text report saved: {txt_path}")
    except Exception as e:
        log.error(f"Text report save failed: {e}")

    # JSON report
    json_path = os.path.join(REPORTS_FOLDER, f"daily_report_{target_date}.json")
    try:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=str)
        log.info(f"JSON report saved: {json_path}")
    except Exception as e:
        log.error(f"JSON report save failed: {e}")

    # CSV summary (append to running CSV)
    csv_path = os.path.join(REPORTS_FOLDER, "daily_reports.csv")
    try:
        exists = os.path.exists(csv_path)
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if not exists:
                w.writerow(["date", "vehicles", "ambulances", "violations",
                            "avg_response_ms", "generated_at"])
            w.writerow([
                report["date"], report["total_vehicles_detected"],
                report["total_ambulances_detected"], report["total_violations"],
                report["average_response_time_ms"], report["generated_at"],
            ])
        log.info(f"CSV appended: {csv_path}")
    except Exception as e:
        log.error(f"CSV append failed: {e}")

    # Firebase
    if db_ref is not None:
        try:
            db_ref.reference(f"{FB_PATH_REPORTS}/{target_date}").set(report)
            log.info(f"Report pushed to Firebase")
        except Exception as e:
            log.error(f"Firebase report push failed: {e}")


def _format_report(report: dict) -> str:
    """Format report dict into readable text."""
    lines = [
        "=" * 60,
        f"  MedRoute AI — Daily Traffic Report",
        f"  Date: {report['date']}",
        f"  Generated: {report['generated_at']}",
        "=" * 60,
        "",
        "─── SUMMARY ───────────────────────────────────────",
        f"  Total Vehicles Detected:   {report['total_vehicles_detected']}",
        f"  Total Ambulances Detected: {report['total_ambulances_detected']}",
        f"  Total Violations:          {report['total_violations']}",
        f"  Avg Response Time:         {report['average_response_time_ms']} ms",
        "",
        "─── TRAFFIC ────────────────────────────────────────",
    ]

    cs = report.get("congestion_summary", {})
    if cs:
        for jid, data in cs.items():
            lines.append(f"  {jid}: {data.get('congestion_level', 'N/A')} "
                         f"| {data.get('vehicles_per_minute', 0)} veh/min "
                         f"| Peak: {data.get('peak_hour', False)}")
    else:
        lines.append("  No traffic data available.")

    lines.append("")
    lines.append("─── TOP VIOLATORS ──────────────────────────────────")

    top = report.get("top_10_violators", [])
    if top:
        for i, v in enumerate(top, 1):
            lines.append(f"  {i:2d}. {v['plate']:16s} — "
                         f"{v['violations']} violations ({v['status']})")
    else:
        lines.append("  No violators recorded.")

    lines.append("")
    lines.append("=" * 60)
    lines.append("  End of Report")
    lines.append("=" * 60)
    return "\n".join(lines)


# ── Scheduler ──────────────────────────────────────────────

_scheduler_thread = None
_scheduler_running = False


def start_report_scheduler(db_ref=None):
    """Start background scheduler for daily reports."""
    global _scheduler_thread, _scheduler_running

    if _scheduler_running:
        return

    def _run_scheduler():
        global _scheduler_running
        _scheduler_running = True
        schedule.every().day.at(REPORT_TIME).do(generate_daily_report, db_ref=db_ref)
        log.info(f"Report scheduler started — daily at {REPORT_TIME}")

        while _scheduler_running:
            schedule.run_pending()
            time.sleep(30)

    _scheduler_thread = threading.Thread(target=_run_scheduler, daemon=True)
    _scheduler_thread.start()


def stop_report_scheduler():
    """Stop the background scheduler."""
    global _scheduler_running
    _scheduler_running = False
    log.info("Report scheduler stopped.")
