
import pandas as pd

def preprocess_data(df):
    """
    Standard preprocessing for OPD data.
    - Convert Date to datetime
    - Sort by Date
    """
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
    
    df = df.sort_values(by=['Date'])
    return df

def filter_by_location(df, state=None, district=None):
    if state:
        df = df[df['State'] == state]
    if district and 'District' in df.columns:
        df = df[df['District'] == district]
    return df
