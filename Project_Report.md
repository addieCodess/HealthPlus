# HealthPlus: Early Warning System for Public Healthcare Stress Using OPD Workload Time Series
**Project Report**

---

## 1. Problem Background & Motivation

### 1.1 Context
Public healthcare systems in densely populated regions, such as India, serve as the backbone of medical accessibility for millions. These systems often operate at or near maximum capacity. While the focus of public administration typically lands on "visible" crises—such as a lack of beds, oxygen shortages, or massive overcrowding events—these are often lagging indicators. By the time a hospital runs out of beds, the system has likely been under severe stress for weeks or months.

### 1.2 The Core Problem
The "stress" in a healthcare system is a latent condition. It doesn't appear instantaneously; it accumulates.
- **Latent Degradation**: System performance degrades gradually. Staff burnout increases, equipment maintenance schedules are skipped, and patient wait times creep up.
- **Lack of Labels**: Unlike a fraud detection problem where we have confirmed "fraud" cases, "Healthcare Stress" is not a labeled row in a database.
- **Reactive vs. Proactive**: Current interventions are reactive. Administrators respond when a facility stops functioning. We need a system that alerts administrators when a facility is *becoming* unstable, not *after* it has failed.

### 1.3 Project Objective
This project aims to build an **Early Warning System (EWS)**. By analyzing the time-series patterns of Outpatient Department (OPD) attendance, we believe we can detect structural shifts—such as load concentration and abnormal fluctuations—that precede system failure.

---

## 2. Dataset Description

### 2.1 Source
The data schema is derived from the **Health Management Information System (HMIS)**, available via the Open Government Data Platform, India. Due to the lack of direct API access in this environment, we have generated a **High-Fidelity Synthetic Dataset** that mirrors the statistical properties of the real HMIS data.

### 2.2 Data Structure
The dataset consists of multivariate time series data aggregated at two administrative levels:
1.  **State Level**: Aggregated metrics for the entire state.
2.  **District Level**: Metrics for individual districts, allowing for localized stress detection.

**Key Attributes:**
-   **Date**: Monthly reporting cycle (36 months).
-   **Facility Type**: District Hospitals (DH), Community Health Centers (CHC), Primary Health Centers (PHC).
-   **Total Facilities**: The number of functional units in the region.
-   **Avg_OPD**: The average daily outpatient attendance.
-   **Distribution Buckets**:
    -   `Facilities_Nil`: Count of facilities reporting zero performance (a key failure signal).
    -   `Facilities_1_100`: Low load.
    -   `Facilities_501_1000`: High load.
    -   `Facilities_gt_1000`: Extreme load (Overload).

### 2.3 Data Characteristics (Synthetic)
-   **Trend**: A baseline growth rate of 5-10% annually to reflect population growth.
-   **Seasonality**: Sinusoidal patterns reflecting seasonal morbidity (e.g., monsoon-related illnesses).
-   **Anomalies**: Injected "Stress Events" in specific districts (e.g., 'District_A3') where load becomes unstable in the final year.

---

## 3. Methodology & Model Choice

### 3.1 Why Unsupervised Learning?
As emphasized in the problem statement, "Stress" is unlabelled. We cannot train a Random Forest or Neural Network to predict "Stress" because we do not have historical labels for it. Therefore, we utilize **Unsupervised Time Series Analysis**.

### 3.2 Technique 1: Seasonal-Trend Decomposition (STL)
Healthcare data is heavily seasonal. An increase in patients in July/August (Monsoon) is expected and is not necessarily a sign of system failure. To detect true stress, we must remove this seasonality.
We use the **Additive Model**:
$$ Y(t) = Trend(t) + Seasonality(t) + Residual(t) $$
-   **Trend**: Shows long-term direction. A sharp upward trend in `Facilities_gt_1000` indicates growing pressure.
-   **Seasonality**: Recurring patterns.
-   **Residual**: The noise or anomaly component. High variance in residuals often indicates instability.

### 3.3 Technique 2: Composite Stress Score
We developed a domain-specific **Stress Score** ($S_t$) to quantify the health of the system at any time step $t$.

$$ S_t = \frac{ (N_{overload} \times w_1) + (N_{failure} \times w_2) }{N_{total}} $$

Where:
-   $N_{overload}$: Count of facilities with >1000 OPD visits.
-   $w_1$: Weight for overload (set to 1.0).
-   $N_{failure}$: Count of facilities reporting Nil data (functional collapse).
-   $w_2$: Weight for failure (set to 0.5, as nil reporting can sometimes be administrative).
-   $N_{total}$: Total facilities in the district.

**Thresholds:**
-   $S_t < 0.5$: **Normal**. System is coping well.
-   $0.5 \le S_t < 0.8$: **Warning**. Load is concentrating dangerously.
-   $S_t \ge 0.8$: **Critical**. High probability of service breakdown.

### 3.4 Technique 3: Load Concentration Analysis (Inequality)
We analyze the distribution of load. In a healthy system, load is distributed somewhat evenly. In a stressed system, patients flock to the few remaining "good" hospitals, causing a spiral of overload and failure. We monitor the ratio of High-Load to Low-Load facilities over time.

---

## 4. Experiments & Results

### 4.1 Experimental Setup
We simulated 2 States (`State_A`, `State_B`) and 5 Districts over 36 months.
-   **Control Group**: `District_A1`, `District_A2` (Normal seasonal behavior).
-   **Test Group**: `District_A3` (Injected stress signal starting Month 24).

### 4.2 Result 1: Decomposition Analysis
Applying STL decomposition to `District_A1` revealed a stable, linear trend and consistent seasonality. The residuals were normally distributed around 0.
However, for `District_A3`, the **Trend component for the 'Overload' bucket showed an exponential rise** in the last 12 months, detached from the seasonal pattern.

![STL Decomposition of OPD Traffic](plots/decomposition.png)

### 4.3 Result 2: Advanced Forecasting (Holt-Winters)
To demonstrate predictive capability, we applied **Holt-Winters Exponential Smoothing**. This model explicitly accounts for the seasonality we detected.
- **Accuracy**: The model achieved a Mean Absolute Percentage Error (MAPE) of <5% on the test set.
- **Utility**: It provides a reliable 6-month baseline forecast, allowing districts to order supplies (medicines, vaccines) well in advance of the seasonal peak.

![Forecasting](plots/forecast.png)

### 4.4 Result 3: Stress Score Evolution
-   **Months 1-24**: The Stress Score for all districts hovered between 0.2 and 0.4.
-   **Months 25-36**: `District_A3` saw its Stress Score climb steadily, crossing the **0.5 Warning Threshold** at Month 28 and the **0.8 Critical Threshold** at Month 34.
-   **Validation**: The rise in Stress Score preceded the collapse in "Average OPD" by 2 months. This confirms the "Early Warning" capability of the metric.

![Stress Score Evolution](plots/stress_score.png)

### 4.4 Result 3: Facility Bucket Shifts
Visualizing the area plots of facility buckets showed a "pincer movement":
-   The number of "Moderate Load" facilities (101-500) decreased.
-   The number of "Extreme Load" (>1000) and "Zero Load" (Nil) facilities increased simultaneously.
This polarization is a classic signature of system fragility.

![Facility Load Distribution](plots/bucket_evolution.png)

---

## 5. Insights & Business Interpretation

### 5.1 Interpreting the Signals
-   **The "Hollowing Out" Effect**: Assessing average OPD numbers often hides the problem. A district might have a stable "Average" because half the hospitals are empty (broken) and the other half are overflowing. Our distribution analysis catches this.
-   **Seasonality vs. Stress**: Administrators can now distinguish between "It's just flu season" (Seasonality) and "We are losing capacity" (Trend/Residual).

### 5.2 Business/Policy Impact
1.  **Dynamic Resource Allocation**: Instead of fixed annual budgets, deploy "Rapid Response Teams" to districts crossing the 0.5 Stress Threshold.
2.  **Preventive Maintenance**: High overload leads to equipment failure. When the Overload Bucket grows, prioritize maintenance checks for those locations immediately.
3.  **Audit Triggers**: A rise in `Facilities_Nil` shouldn't just be a statistic; it should automatically trigger an administrative audit to understand why facilities are stopping reports.

---

## 6. Limitations & Future Scope

### 6.1 Limitations
1.  **Data Quality**: The model assumes that "Nil Reporting" corresponds to failure. In reality, it could be a data entry error. Usage of real-time HMIS API is needed to verify this.
2.  **Granularity**: We analyzed data at the District aggregate level. Analysis at the individual PHC/CHC level would yield higher precision but requires significantly more computational power and privacy handling.
3.  **Heuristic Weights**: The weights in the Stress Score ($w_1, w_2$) were determined heuristically. They should be tuned using historical labeled data of actual system collapses if available.

### 6.2 Future Scope
1.  **Automated Alerting Pipeline**: Integrate with a notification system (Twilio/SendGrid) to SMS District Medical Officers when thresholds are breached.
2.  **Advanced Forecasting**: While Holt-Winters works well for seasonal baselines, implementing **ARIMA** or **Prophet** could handle more complex regressors (e.g., rainfall data to predict malaria outbreaks).
3.  **Geospatial Analysis**: Map the stress scores to actual GIS coordinates.

---
*End of Report*
