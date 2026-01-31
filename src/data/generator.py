
import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

def generate_dates(start_date, periods, freq='M'):
    return pd.date_range(start=start_date, periods=periods, freq=freq)

def generate_synthetic_data(num_months=36):
    """
    Generates synthetic OPD data for State and District levels.
    Simulates:
    - Seasonality (higher in monsoon/winter)
    - Trend (gradual increase)
    - Noise
    - Stress events (spikes in some districts)
    """
    
    dates = generate_dates('2023-01-01', num_months, freq='ME')
    states = ['State_A', 'State_B']
    districts_map = {
        'State_A': ['District_A1', 'District_A2', 'District_A3'],
        'State_B': ['District_B1', 'District_B2']
    }
    facility_types = ['DH', 'CHC', 'PHC']
    
    # Dataset 2: District-Level Data
    district_data = []
    
    for state in states:
        for district in districts_map[state]:
            for f_type in facility_types:
                # Base load varies by facility type
                base_load = {'DH': 5000, 'CHC': 2000, 'PHC': 500}[f_type]
                
                # Trend
                trend = np.linspace(1.0, 1.2, num_months) # 20% growth over 3 years
                
                # Seasonality (Sine wave)
                # We use a sine wave to approximate the annual cycle of diseases (flu season, etc.)
                seasonality = 1 + 0.1 * np.sin(np.linspace(0, 4*np.pi, num_months))
                
                # Generate Monthly Data
                for i, date in enumerate(dates):
                    # Random noise - real data is never perfectly smooth
                    noise = np.random.normal(1, 0.05)
                    
                    # Stress Event Injection (Random spikes in specific districts)
                    # We simulate a "stressed" district (District_A3) by artificially boosting load 
                    # significantly in the last year to test if our detection logic catches it.
                    stress_factor = 1.0
                    if district == 'District_A3' and i > 24: # Increasing stress in last year for A3
                        stress_factor = 1.0 + (i-24)*0.02 
                        
                    avg_opd = int(base_load * trend[i] * seasonality[i] * noise * stress_factor)
                    total_facilities = {'DH': 1, 'CHC': 5, 'PHC': 20}[f_type]
                    
                    # Simulated bucket distribution (approximate)
                    # For stress detection, we want to see shifts here
                    # If stressed, 'Over 1000' bucket grows
                    
                    # Simplified bucket logic
                    facilities_nil = int(total_facilities * 0.05 * random.random())
                    remaining = total_facilities - facilities_nil
                    
                    # Distribute remaining loosely based on avg_opd intensity
                    # This is a simplification for the demo
                    if avg_opd / total_facilities > 1000:
                        bucket_1000 = int(remaining * 0.8)
                        bucket_500 = remaining - bucket_1000
                        bucket_100 = 0
                        bucket_low = 0
                    elif avg_opd / total_facilities > 500:
                         bucket_1000 = int(remaining * 0.2)
                         bucket_500 = int(remaining * 0.6)
                         bucket_100 = remaining - bucket_1000 - bucket_500
                         bucket_low = 0
                    else:
                        bucket_1000 = 0
                        bucket_500 = int(remaining * 0.1)
                        bucket_100 = int(remaining * 0.5)
                        bucket_low = remaining - bucket_500 - bucket_100
                        
                    district_data.append({
                        'Date': date,
                        'State': state,
                        'District': district,
                        'Facility_Type': f_type,
                        'Total_Facilities': total_facilities,
                        'Facilities_Nil': facilities_nil,
                        'Avg_OPD': avg_opd,
                        'Max_OPD': int(avg_opd * 1.5),
                        'Min_OPD': int(avg_opd * 0.1),
                        'Facilities_1_100': bucket_low,
                        'Facilities_101_500': bucket_100,
                        'Facilities_501_1000': bucket_500,
                        'Facilities_gt_1000': bucket_1000
                    })
                    
    df_district = pd.DataFrame(district_data)
    
    # Dataset 1: State-Level Aggregation
    # In a real scenario this might be a separate file, here we can aggregate or generate separately
    # Let's aggregate for consistency
    df_state = df_district.groupby(['Date', 'State', 'Facility_Type']).agg({
        'Total_Facilities': 'sum',
        'Facilities_Nil': 'sum',
        'Avg_OPD': 'mean', # Average of averages is approximation, but okay for demo
        'Max_OPD': 'max',
        'Min_OPD': 'min',
        'Facilities_1_100': 'sum',
        'Facilities_101_500': 'sum',
        'Facilities_501_1000': 'sum',
        'Facilities_gt_1000': 'sum'
    }).reset_index()
    
    return df_state, df_district

if __name__ == "__main__":
    print("Generating synthetic data...")
    state_df, district_df = generate_synthetic_data()
    state_df.to_csv("data/state_opd_summary.csv", index=False)
    district_df.to_csv("data/district_opd_summary.csv", index=False)
    print("Data generated in data/")
