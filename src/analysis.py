import pandas as pd
import os

def calculate_survival_metrics(results_csv, output_summary_path):
    df = pd.read_csv(results_csv)
    total = len(df)
    survived = len(df[df['status'] == 'Survived'])
    rate = (survived / total * 100) if total > 0 else 0.0
    
    casualties = df[df['status'] == 'Casualty'][['lat', 'lon']]
    casualties.to_csv(output_summary_path, index=False)
    return rate, len(casualties)