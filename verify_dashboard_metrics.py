import pandas as pd

try:
    predictions = pd.read_csv('logs/predictions_log.csv')

    print("\n--- DASHBOARD AGGREGATE (EPOCH 5-30) VERIFICATION ---")
    
    classes = sorted(predictions['true_class_name'].unique())
    for cls in classes:
        cls_df = predictions[predictions['true_class_name'] == cls]
        rel_c = len(cls_df[cls_df['hallucination_label'] == 'Reliable'])
        hall_c = len(cls_df[cls_df['hallucination_label'] == 'Hallucinated'])
        sev_c = len(cls_df[cls_df['hallucination_label'] == 'Severely Hallucinated'])
        print(f"{cls:10s} | R: {rel_c}, H: {hall_c}, S: {sev_c}")
    
except Exception as e:
    print(f"Error: {e}")
