import json
import sqlite3
from pathlib import Path
from threading import Lock
from typing import Any

from config import get_settings


class StudentMemory:
    def __init__(self, database_path: str | Path | None = None) -> None:
        settings = get_settings()
        path = Path(database_path or settings.student_db_path)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[1] / path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.database_path = str(path)
        self._lock = Lock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._lock, self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS student_profiles (
                    student_id TEXT PRIMARY KEY,
                    cefr_level TEXT NOT NULL DEFAULT 'A1',
                    learning_history TEXT NOT NULL DEFAULT '[]',
                    repeated_grammar_mistakes TEXT NOT NULL DEFAULT '{}',
                    vocabulary_progress TEXT NOT NULL DEFAULT '{}',
                    assessment_results TEXT NOT NULL DEFAULT '[]',
                    recommendations TEXT NOT NULL DEFAULT '[]',
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                """
            )

    def get_profile(self, student_id: str) -> dict[str, Any]:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM student_profiles WHERE student_id = ?",
                (student_id,),
            ).fetchone()
        if row is None:
            return {
                "student_id": student_id,
                "cefr_level": "A1",
                "learning_history": [],
                "repeated_grammar_mistakes": {},
                "vocabulary_progress": {},
                "assessment_results": [],
                "recommendations": [],
            }
        return {
            "student_id": row["student_id"],
            "cefr_level": row["cefr_level"],
            "learning_history": json.loads(row["learning_history"]),
            "repeated_grammar_mistakes": json.loads(row["repeated_grammar_mistakes"]),
            "vocabulary_progress": json.loads(row["vocabulary_progress"]),
            "assessment_results": json.loads(row["assessment_results"]),
            "recommendations": json.loads(row["recommendations"]),
        }

    def update_level(self, student_id: str, level: str) -> dict[str, Any]:
        profile = self.get_profile(student_id)
        profile["cefr_level"] = level
        self._save(profile)
        return profile

    def record_interaction(
        self,
        student_id: str,
        route: list[str],
        user_input: str,
        summary: str,
    ) -> dict[str, Any]:
        profile = self.get_profile(student_id)
        history = profile["learning_history"]
        history.append(
            {
                "route": route,
                "input": user_input[:500],
                "summary": summary[:500],
            }
        )
        profile["learning_history"] = history[-100:]
        self._save(profile)
        return profile

    def record_assessment(
        self,
        student_id: str,
        score: float | None,
        mistake_types: list[str] | None = None,
        recommendations: list[str] | None = None,
    ) -> dict[str, Any]:
        profile = self.get_profile(student_id)
        profile["assessment_results"].append(
            {
                "score": score,
                "mistake_types": mistake_types or [],
                "recommendations": recommendations or [],
            }
        )
        profile["assessment_results"] = profile["assessment_results"][-100:]
        for mistake in mistake_types or []:
            counts = profile["repeated_grammar_mistakes"]
            counts[mistake] = int(counts.get(mistake, 0)) + 1
        if recommendations:
            existing = list(profile["recommendations"])
            profile["recommendations"] = list(dict.fromkeys(existing + recommendations))[:20]
        self._save(profile)
        return profile

    def _save(self, profile: dict[str, Any]) -> None:
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                INSERT INTO student_profiles (
                    student_id, cefr_level, learning_history,
                    repeated_grammar_mistakes, vocabulary_progress,
                    assessment_results, recommendations, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(student_id) DO UPDATE SET
                    cefr_level = excluded.cefr_level,
                    learning_history = excluded.learning_history,
                    repeated_grammar_mistakes = excluded.repeated_grammar_mistakes,
                    vocabulary_progress = excluded.vocabulary_progress,
                    assessment_results = excluded.assessment_results,
                    recommendations = excluded.recommendations,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (
                    profile["student_id"],
                    profile["cefr_level"],
                    json.dumps(profile["learning_history"], ensure_ascii=False),
                    json.dumps(profile["repeated_grammar_mistakes"], ensure_ascii=False),
                    json.dumps(profile["vocabulary_progress"], ensure_ascii=False),
                    json.dumps(profile["assessment_results"], ensure_ascii=False),
                    json.dumps(profile["recommendations"], ensure_ascii=False),
                ),
            )
