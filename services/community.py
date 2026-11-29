"""Community Awareness and Engagement Service for JalDrishti.

Manages:
1. Citizen / RWA Incident Reporting (borewell dry-outs, contamination, tanker price gouging, illegal extraction)
2. Water Stress Advisory Bulletins (in English, Telugu, Hindi, Urdu via TranslationService)
3. Community Action Recommendations (Do's and Don'ts for summer groundwater conservation)
4. Local Verification & Incident Feed (persisted in SQLite for auditability)
"""
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Any
from services.translation import TranslationService

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / ".runtime/community_reports.sqlite"


class CommunityService:
    def __init__(self, root: Path = ROOT, db_path: Optional[Path] = None):
        self.root = Path(root)
        self.db_path = db_path or DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.translation = TranslationService()
        self._init_db()

    def _init_db(self):
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS incident_reports (
                    report_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    reporter_type TEXT NOT NULL,
                    locality TEXT NOT NULL,
                    latitude REAL,
                    longitude REAL,
                    incident_type TEXT NOT NULL,
                    description TEXT NOT NULL,
                    status TEXT NOT NULL,
                    verification_count INTEGER DEFAULT 0
                )
            """)
            conn.commit()

    def submit_report(
        self,
        report_id: str,
        reporter_type: str,
        locality: str,
        incident_type: str,
        description: str,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None
    ) -> Dict[str, Any]:
        """Submit a new community incident report."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO incident_reports 
                (report_id, created_at, reporter_type, locality, latitude, longitude, incident_type, description, status, verification_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'RECEIVED', 0)
            """, (report_id, now_iso, reporter_type, locality, latitude, longitude, incident_type, description))
            conn.commit()

        return {
            "report_id": report_id,
            "status": "RECEIVED",
            "locality": locality,
            "created_at": now_iso,
            "message": "Incident report logged successfully and queued for municipal verification."
        }

    def list_reports(self, limit: int = 50, locality: Optional[str] = None) -> List[Dict[str, Any]]:
        """Retrieve recent community incident reports."""
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            if locality:
                rows = conn.execute(
                    "SELECT * FROM incident_reports WHERE locality = ? ORDER BY created_at DESC LIMIT ?",
                    (locality, limit)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM incident_reports ORDER BY created_at DESC LIMIT ?",
                    (limit,)
                ).fetchall()

        return [dict(r) for r in rows]

    def get_advisory_bulletin(self, target_lang: str = "en") -> Dict[str, Any]:
        """Generate community advisory bulletin translated into target language."""
        # Core advisory template in English
        advisories = [
            dict(id="conservation", category="CONSERVATION", severity="INFO",
                 title="Household conservation", summary="Check for leaks and consider treated water for suitable non-potable uses.",
                 action="Review household water use."),
            dict(id="harvesting", category="RECHARGE", severity="INFO",
                 title="Rainwater harvesting", summary="Inspect catchments and filters before rainfall. Assess site geology and water quality before proposing recharge structures.",
                 action="Arrange a site assessment.")
        ]

        # Translate if target is not English
        translated_items = []
        for adv in advisories:
            if target_lang in ["te", "hi", "ur"]:
                tr_title = self.translation.translate(adv["title"], target_lang).get("text", adv["title"])
                tr_summary = self.translation.translate(adv["summary"], target_lang).get("text", adv["summary"])
                tr_action = self.translation.translate(adv["action"], target_lang).get("text", adv["action"])
            else:
                tr_title = adv["title"]
                tr_summary = adv["summary"]
                tr_action = adv["action"]

            translated_items.append({
                "id": adv["id"],
                "category": adv["category"],
                "severity": adv["severity"],
                "title": tr_title,
                "summary": tr_summary,
                "action": tr_action
            })

        return {
            "bulletin_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "language": target_lang,
            "region": "Hyderabad Metropolitan Area (HMA)",
            "bulletin_count": len(translated_items),
            "bulletins": translated_items
        }
