"""Installs missing libraries automatically so no terminal is needed."""
import subprocess
import sys

REQUIRED = [("numpy", "numpy"), ("pandas", "pandas"), ("matplotlib", "matplotlib"),
            ("seaborn", "seaborn"), ("scikit-learn", "sklearn")]


def install_missing_packages():
    for pip_name, module_name in REQUIRED:
        try:
            __import__(module_name)
        except ImportError:
            print(f"Installing {pip_name} ...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", pip_name])
