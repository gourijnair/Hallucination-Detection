import pandas as pd

try:
    predictions = pd.read_csv('logs/predictions_log.csv')
    summary = pd.read_csv('logs/epoch_summary.csv')
    train_logs = pd.read_csv('logs/training_log.csv')

    print("--- TABLE II + III VERIFICATION ---")
    for epoch in [5, 10, 15, 20, 25, 30]:
        df = predictions[predictions['epoch'] == epoch]
        t = train_logs[train_logs['epoch'] == epoch].iloc[0]
        s = summary[summary['epoch'] == epoch].iloc[0]
        
        total = len(df)
        rel_c = len(df[df['hallucination_label'] == 'Reliable'])
        hall_c = len(df[df['hallucination_label'] == 'Hallucinated'])
        sev_c = len(df[df['hallucination_label'] == 'Severely Hallucinated'])
        
        print(f"E{epoch} | Train A: {t['train_acc']*100:.2f}% V: {t['val_acc']*100:.2f}% | Train L: {t['train_loss']:.4f} V: {t['val_loss']:.4f} | TS: {s['trustworthiness_score']:.4f}")
        print(f"E{epoch} | Rel: {rel_c/total*100:.1f}% ({rel_c}/{total}) | Hall: {hall_c/total*100:.1f}% ({hall_c}/{total}) | Sev: {sev_c/total*100:.1f}% ({sev_c}/{total}) | Tot Hall: {(hall_c+sev_c)/total*100:.1f}%\n")

    print("\n--- FIGURE 2 (CLASS-WISE) VERIFICATION @ EPOCH 30 ---")
    e30 = predictions[predictions['epoch'] == 30]
    # Check classes
    classes = e30['true_class_name'].unique()
    classes.sort()
    for cls in classes:
        cls_df = e30[e30['true_class_name'] == cls]
        rel_c = len(cls_df[cls_df['hallucination_label'] == 'Reliable'])
        hall_c = len(cls_df[cls_df['hallucination_label'] == 'Hallucinated'])
        sev_c = len(cls_df[cls_df['hallucination_label'] == 'Severely Hallucinated'])
        print(f"{cls:10s} | R: {rel_c}, H: {hall_c}, S: {sev_c}")
    
except Exception as e:
    print(f"Error: {e}")
