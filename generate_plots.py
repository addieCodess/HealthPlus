
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from src.data.generator import generate_synthetic_data
from src.analysis.timeseries import perform_decomposition
import os

def generate_report_plots():
    os.makedirs('plots', exist_ok=True)
    
    # 1. Generate Data
    print("Generating data...")
    state_df, district_df = generate_synthetic_data()
    district_df['Date'] = pd.to_datetime(district_df['Date'])
    district_df = district_df.sort_values('Date')
    
    # Set Style
    sns.set_theme(style="whitegrid")
    
    # 2. Plot 1: OPD Trends (Seasonality)
    print("Generating opd_trends.png...")
    plt.figure(figsize=(12, 5))
    chc_data = district_df[district_df['Facility_Type'] == 'CHC']
    sns.lineplot(data=chc_data, x='Date', y='Avg_OPD', hue='District')
    plt.title("Average OPD Attendance: Community Health Centers")
    plt.tight_layout()
    plt.savefig('plots/opd_trends.png')
    plt.close()
    
    # 3. Plot 2: Decomposition of Stress
    print("Generating decomposition.png...")
    target_data = district_df[(district_df['District'] == 'District_A3') & 
                             (district_df['Facility_Type'] == 'CHC')].set_index('Date')['Avg_OPD']
    
    res = perform_decomposition(target_data, period=12)
    fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    res.observed.plot(ax=ax1, title='Observed')
    res.trend.plot(ax=ax2, title='Trend (Notice the decline/change)')
    res.seasonal.plot(ax=ax3, title='Seasonality')
    res.resid.plot(ax=ax4, title='Residuals')
    plt.tight_layout()
    plt.savefig('plots/decomposition.png')
    plt.close()
    
    # 4. Plot 3: Stress Score Evolution
    print("Generating stress_score.png...")
    def calc_stress(row):
        total = row['Total_Facilities']
        if total == 0: return 0
        return (row['Facilities_gt_1000'] * 1.0 + row['Facilities_Nil'] * 0.5) / total
    
    district_df['Stress_Score'] = district_df.apply(calc_stress, axis=1)
    
    plt.figure(figsize=(12, 6))
    sns.lineplot(data=district_df, x='Date', y='Stress_Score', hue='District', style='Facility_Type', errorbar=None)
    plt.axhline(0.5, color='orange', linestyle='--', label='Warning Threshold')
    plt.axhline(0.8, color='red', linestyle='--', label='Critical Threshold')
    plt.title("Stress Score Evolution by District")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig('plots/stress_score.png')
    plt.close()
    
    # 5. Plot 4: Bucket Distribution Area Plot (For District A3)
    print("Generating bucket_evolution.png...")
    a3_data = district_df[(district_df['District'] == 'District_A3') & (district_df['Facility_Type'] == 'CHC')]
    colors = ['#green', '#yellow', '#orange', '#red']
    bucket_cols = ['Facilities_1_100', 'Facilities_101_500', 'Facilities_501_1000', 'Facilities_gt_1000']
    
    plt.figure(figsize=(12, 6))
    plt.stackplot(a3_data['Date'], 
                  a3_data['Facilities_1_100'], 
                  a3_data['Facilities_101_500'], 
                  a3_data['Facilities_501_1000'],
                  a3_data['Facilities_gt_1000'],
                  labels=['Low Load', 'Optimal', 'High', 'Overload/Stress'],
                  alpha=0.7)
    plt.legend(loc='upper left')
    plt.title("Evolution of Facility Load Categories (District A3)")
    plt.tight_layout()
    plt.savefig('plots/bucket_evolution.png')
    plt.close()

    # 6. Plot 5: Forecasting
    print("Generating forecast.png...")
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    
    # Use District_A1 (Stable) for clean forecast demo, or A3 to show deviation
    ts_data = district_df[(district_df['District'] == 'District_A1') & 
                          (district_df['Facility_Type'] == 'CHC')].set_index('Date')['Avg_OPD']
    
    train = ts_data.iloc[:-6]
    test = ts_data.iloc[-6:]
    model = ExponentialSmoothing(train, trend='add', seasonal='add', seasonal_periods=12).fit()
    forecast = model.forecast(6)
    
    plt.figure(figsize=(12, 6))
    plt.plot(train.index, train, label='Historical Data')
    plt.plot(test.index, test, label='Actual (Test)', color='green')
    plt.plot(test.index, forecast, label='Holt-Winters Forecast', color='red', linestyle='--')
    plt.title("6-Month OPD Load Forecast (Holt-Winters)")
    plt.legend()
    plt.tight_layout()
    plt.savefig('plots/forecast.png')
    plt.close()
    
    print("All plots saved to plots/")

if __name__ == "__main__":
    generate_report_plots()
