"""Generates a realistic synthetic student-performance dataset."""
import numpy as np
import pandas as pd

import config


def generate_student_data(n=config.N_STUDENTS, seed=config.RANDOM_STATE):
    rng = np.random.default_rng(seed)
    attendance = np.clip(rng.normal(75, 15, n), 30, 100)
    study_hours = np.clip(rng.normal(3.5, 1.5, n), 0, 10)
    previous_marks = np.clip(rng.normal(62, 15, n), 15, 100)
    assignment = np.clip(0.5 * previous_marks + 0.3 * attendance + rng.normal(0, 8, n), 0, 100)
    quiz = np.clip(0.4 * previous_marks + 4 * study_hours + rng.normal(0, 8, n), 0, 100)
    lms_logins = np.clip(rng.normal(25, 10, n) + 2 * study_hours, 0, 80).round()

    score = (0.30 * previous_marks + 0.20 * attendance + 0.15 * assignment
             + 0.20 * quiz + 2.0 * study_hours + rng.normal(0, 6, n))
    result = (score > np.percentile(score, 35)).astype(int)  # about 65% pass

    return pd.DataFrame({
        "attendance": attendance.round(1),
        "study_hours": study_hours.round(1),
        "previous_marks": previous_marks.round(1),
        "assignment_score": assignment.round(1),
        "quiz_score": quiz.round(1),
        "lms_logins": lms_logins,
        "result": result,
    })
