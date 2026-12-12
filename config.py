"""Central configuration for Experiment 3."""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
GRAPH_DIR = os.path.join(BASE_DIR, "outputs", "graphs")
RESULT_DIR = os.path.join(BASE_DIR, "outputs", "results")

DATASET_FILE = os.path.join(DATA_DIR, "student_performance.csv")
CSV_PATH = None             # set to your own CSV path to use your dataset
TARGET_COLUMN = "result"    # 1 = Pass, 0 = Fail

TEST_SIZE = 0.2             # 80% train / 20% test
RANDOM_STATE = 42
N_STUDENTS = 600
CV_FOLDS = 5
