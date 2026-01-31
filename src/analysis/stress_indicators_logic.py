
import numpy as np
import pandas as pd

def gini_coefficient(x):
    """Compute Gini coefficient of an array-like object."""
    x = np.array(x, dtype=np.float64)
    if np.amin(x) < 0:
        # Shift values to be non-negative
        x -= np.amin(x)
    x += 0.0000001 # Avoid div by zero
    x = np.sort(x)
    index = np.arange(1, x.shape[0] + 1)
    n = x.shape[0]
    return ((np.sum((2 * index - n  - 1) * x)) / (n * np.sum(x)))

def calculate_load_concentration(df, value_col='Avg_OPD', group_cols=['Date', 'State']):
    """
    Calculates Gini coefficient for OPD distribution across facilities 
    for each time step.
    Note: Requires individual facility data or distribution data.
    Since we have aggregated data, we can try to estimate or if we have district level,
    we calculate inequality between districts.
    """
    results = []
    # Group by Date and compute Gini across the granular entities (e.g. Districts)
    for name, group in df.groupby(group_cols):
        gini = gini_coefficient(group[value_col].values)
        record = {col: val for col, val in zip(group_cols, name)}
        record['Gini_Index'] = gini
        results.append(record)
        
    return pd.DataFrame(results)

def calculate_stress_score(row):
    """
    Calculates a 'Stress Score' for a given time period.
    
    Why this metric?
    We can't just count patients. A system with 10k patients distributed evenly is fine.
    A system with 10k patients where 5 hospitals are empty and 1 is overflowing is BROKEN.
    
    This score penalizes:
    1. Overloading (Facilities_gt_1000) -> Weight 1.0 (High risk of staff burnout)
    2. Zero Reporting (Facilities_Nil) -> Weight 0.5 (Sign of administrative failure)
    """
    # Weights were decided based on the assumption that overloading is immediately dangerous
    w_nil = 0.5 
    w_high = 1.0 
    
    total = row['Total_Facilities']
    if total == 0: return 0
    
    score = (row['Facilities_gt_1000'] * w_high + row['Facilities_Nil'] * w_nil) / total
    return score
