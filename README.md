# HealthPlus: Early Warning System

## Overview
HealthPlus analyzes OPD time series data to detect stress in public healthcare systems.

## Folder Structure
```
HealthPlus/
├── notebooks/
│   └── HealthPlus_Analysis.ipynb  # Main Analysis Notebook
├── src/
│   └── data/                      # Data generation and loading scripts
├── data/                          # CSV Data files
├── Project_Report.md              # Detailed project report
├── README.md                      # This file
└── requirements.txt               # Python dependencies
```

## How to Run
1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
2.  **Generate Data** (if not present):
    ```bash
    python3 src/data/generator.py
    ```
3.  **Run Notebook**:
    Open `notebooks/HealthPlus_Analysis.ipynb` in Jupyter Lab or VS Code.

## Data Access
The dataset is included in the `data/` folder (synthetic). 
Real data should be placed in `data/` and loaded using the provided scripts.
Google Drive Link: [INSERT GOOGLE DRIVE LINK HERE]

## Dependencies
- pandas
- numpy
- matplotlib
- seaborn
- statsmodels
