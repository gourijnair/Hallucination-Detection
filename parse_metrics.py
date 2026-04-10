import pandas as pd
predictions = pd.read_csv('logs/predictions_log.csv')
for epoch in [5, 10, 15, 20, 25, 30]:
    df = predictions[predictions['epoch'] == epoch]
    total = len(df)
    rel = len(df[df['hallucination_label'] == 'Reliable'])
    hall = len(df[df['hallucination_label'] == 'Hallucinated'])
    sev = len(df[df['hallucination_label'] == 'Severely Hallucinated'])
    print(f"Epoch {epoch}: Reliable: {rel} ({rel/total*100:.1f}%), Hallucinated: {hall} ({hall/total*100:.1f}%), Severe: {sev} ({sev/total*100:.1f}%), Total Hall: {(hall+sev)/total*100:.1f}%")

print("\nTable II Data from epoch_summary.csv and training_log.csv:")
summary = pd.read_csv('logs/epoch_summary.csv')
train_logs = pd.read_csv('logs/training_log.csv')
for epoch in [5, 10, 15, 20, 25, 30]:
    t = train_logs[train_logs['epoch'] == epoch].iloc[0]
    s = summary[summary['epoch'] == epoch].iloc[0]
    ts = s['trustworthiness_score']
    print(f"Epoch {epoch}: Train Acc: {t['train_acc']*100:.2f}, Val Acc: {t['val_acc']*100:.2f}, Train Loss: {t['train_loss']:.4f}, Val Loss: {t['val_loss']:.4f}, Trust: {ts:.4f}")
