
import pandas as pd
import os

def load_state_data(filepath="data/state_opd_summary.csv"):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"{filepath} not found. Run generator.py first.")
    return pd.read_csv(filepath)

def load_district_data(filepath="data/district_opd_summary.csv"):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"{filepath} not found. Run generator.py first.")
    return pd.read_csv(filepath)
