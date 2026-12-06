"""Central configuration for the AI Learning Analytics Dashboard (Task AI-LT-008)."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
DEFAULT_CSV = DATA_DIR / "learning_data.csv"

SUBJECTS = ["Python", "Machine Learning", "Deep Learning", "Data Science", "NLP", "SQL"]

# Relative difficulty of each subject (added to performance; negative = harder)
SUBJECT_DIFFICULTY = {
    "Python": 4, "SQL": 5, "Data Science": 0,
    "Machine Learning": -3, "NLP": -4, "Deep Learning": -6,
}

# Data-generation defaults (task asks for 50+ students and 30 days)
N_STUDENTS = 50
N_DAYS = 30
RANDOM_SEED = 42

# Student classification thresholds
AT_RISK_PERFORMANCE = 55       # average performance below this -> At Risk
AT_RISK_DECLINE = -0.25        # points/day slope below this (and perf < 70) -> At Risk
EXCELLING_PERFORMANCE = 70     # avg performance at/above this ...
EXCELLING_ENGAGEMENT = 65      # ... and avg engagement at/above this -> Excelling

# Insight thresholds
PERF_EXCELLENT, PERF_GOOD = 75, 60
ENG_HIGH, ENG_MODERATE = 70, 50
CORR_STRONG, CORR_MODERATE = 0.5, 0.3

REQUIRED_COLUMNS = ["student_id", "day", "date", "subject",
                    "engagement", "performance", "time_spent"]
