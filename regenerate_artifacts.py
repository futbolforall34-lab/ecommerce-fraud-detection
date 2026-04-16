import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

# ============================================================
# CONFIGURATION
# ============================================================
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_TX_PATH = os.path.join(ROOT_DIR, "data", "raw", "train_transaction.csv")
PROCESSED_DIR = os.path.join(ROOT_DIR, "data", "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)

COST_FN_RATIO = 1.00
COST_FP_RATIO = 0.10

def main():
    print("Loading raw transactions...")
    # Load only necessary columns to save memory
    cols = [
        'TransactionID', 'isFraud', 'TransactionDT', 'TransactionAmt', 
        'ProductCD', 'card4', 'card6', 'addr1', 'P_emaildomain', 'dist1',
        'C1', 'C2', 'C5', 'C9', 'C13', 'C14', 'D1', 'D4', 'D10'
    ]
    tx = pd.read_csv(RAW_TX_PATH, usecols=cols)
    print(f"Loaded {len(tx):,} transactions.")

    global_fraud_rate = tx['isFraud'].mean()

    # ============================================================
    # NB02: Temporal Analysis
    # ============================================================
    print("Processing temporal artifacts...")
    tx['hour'] = (tx['TransactionDT'] % 86400) // 3600
    tx['day_num'] = tx['TransactionDT'] // 86400
    tx['week_num'] = tx['day_num'] // 7
    tx['day_of_week'] = tx['day_num'] % 7
    tx['is_night'] = ((tx['hour'] >= 0) & (tx['hour'] < 6)).astype(int)

    # fraud_by_hour
    hourly = tx.groupby('hour').agg(
        n_total=('isFraud', 'count'),
        n_fraud=('isFraud', 'sum'),
        fraud_rate=('isFraud', 'mean'),
        avg_amt=('TransactionAmt', 'mean')
    ).reset_index()
    hourly.to_csv(os.path.join(PROCESSED_DIR, 'fraud_by_hour.csv'), index=False)

    # fraud_by_week
    weekly = tx.groupby('week_num').agg(
        n_total=('isFraud', 'count'),
        n_fraud=('isFraud', 'sum'),
        fraud_rate=('isFraud', 'mean'),
        total_amt=('TransactionAmt', 'sum'),
        fraud_amt=('TransactionAmt', lambda x: x[tx.loc[x.index, 'isFraud'] == 1].sum())
    ).reset_index()
    weekly.to_csv(os.path.join(PROCESSED_DIR, 'fraud_by_week.csv'), index=False)

    # ============================================================
    # NB03: Segment Analysis
    # ============================================================
    print("Processing segment artifacts...")
    
    # fraud_by_product
    prod = tx.groupby('ProductCD').agg(
        n_total=('isFraud', 'count'),
        n_fraud=('isFraud', 'sum'),
        fraud_rate=('isFraud', 'mean'),
        avg_amt=('TransactionAmt', 'mean'),
        total_amt=('TransactionAmt', 'sum'),
        fraud_amt=('TransactionAmt', lambda x: x[tx.loc[x.index, 'isFraud'] == 1].sum())
    ).reset_index().sort_values('fraud_rate', ascending=False)
    prod.to_csv(os.path.join(PROCESSED_DIR, 'fraud_by_product.csv'), index=False)

    # fraud_by_email
    email = tx.groupby('P_emaildomain').agg(
        n_total=('isFraud', 'count'),
        n_fraud=('isFraud', 'sum'),
        fraud_rate=('isFraud', 'mean')
    ).reset_index().sort_values('fraud_rate', ascending=False)
    email.to_csv(os.path.join(PROCESSED_DIR, 'fraud_by_email.csv'), index=False)

    # fraud_by_region
    region = tx.groupby('addr1').agg(
        n_total=('isFraud', 'count'),
        n_fraud=('isFraud', 'sum'),
        fraud_rate=('isFraud', 'mean'),
        avg_amt=('TransactionAmt', 'mean')
    ).reset_index().sort_values('fraud_rate', ascending=False)
    region.to_csv(os.path.join(PROCESSED_DIR, 'fraud_by_region.csv'), index=False)

    # fraud_by_card
    for var in ['card4', 'card6']:
        card = tx.groupby(var).agg(
            n_total=('isFraud', 'count'),
            fraud_rate=('isFraud', 'mean')
        ).reset_index().sort_values('fraud_rate', ascending=False)
        card.to_csv(os.path.join(PROCESSED_DIR, f'fraud_by_{var}.csv'), index=False)

    # ============================================================
    # NB04: Cost Analysis & Model Proxy
    # ============================================================
    print("Processing cost and model artifacts (this may take a minute)...")
    
    # Feature Engineering for model
    df = tx.copy()
    df['log_amt'] = np.log1p(df['TransactionAmt'])
    df['amt_decimal'] = df['TransactionAmt'] % 1
    df['amt_round'] = (df['TransactionAmt'] % 1 == 0).astype(int)
    
    for col in ['ProductCD', 'card4', 'card6']:
        df[col + '_enc'] = df[col].astype('category').cat.codes
        
    df['product_credit'] = ((df['ProductCD'].isin(['C', 'R'])) & (df['card6'].fillna('') == 'credit')).astype(int)
    
    # Target encoding
    email_rate = df.groupby('P_emaildomain')['isFraud'].mean()
    df['email_fraud_rate'] = df['P_emaildomain'].map(email_rate).fillna(global_fraud_rate)
    
    addr_rate = df.groupby('addr1')['isFraud'].mean()
    df['addr_fraud_rate'] = df['addr1'].map(addr_rate).fillna(global_fraud_rate)
    
    features = [
        'log_amt', 'amt_decimal', 'amt_round', 'hour', 'is_night', 'day_of_week',
        'ProductCD_enc', 'card4_enc', 'card6_enc', 'product_credit',
        'C1', 'C2', 'C5', 'C9', 'C13', 'C14', 'D1', 'D4', 'D10',
        'email_fraud_rate', 'addr_fraud_rate', 'dist1'
    ]
    
    X = df[features].fillna(df[features].median())
    y = df['isFraud']
    amt = df['TransactionAmt']
    
    X_train, X_test, y_train, y_test, amt_train, amt_test = train_test_split(
        X, y, amt, test_size=0.3, random_state=42, stratify=y
    )
    
    model = RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=-1, random_state=42)
    model.fit(X_train, y_train)
    
    y_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    
    # Cost Curve
    thresholds = np.linspace(0.01, 0.99, 100)
    cost_results = []
    y_test_arr = y_test.values
    amt_test_arr = amt_test.values
    
    for thresh in thresholds:
        y_pred = (y_prob >= thresh).astype(int)
        
        # FNs: Predicted 0 but actually 1
        fn_mask = (y_pred == 0) & (y_test_arr == 1)
        cost_fn = amt_test_arr[fn_mask].sum() * COST_FN_RATIO
        
        # FPs: Predicted 1 but actually 0
        fp_mask = (y_pred == 1) & (y_test_arr == 0)
        cost_fp = amt_test_arr[fp_mask].sum() * COST_FP_RATIO
        
        tp = ((y_pred == 1) & (y_test_arr == 1)).sum()
        fp = (y_pred == 1).sum() - tp
        fn = (y_test_arr == 1).sum() - tp
        
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        
        cost_results.append({
            'threshold': thresh,
            'cost_fn': cost_fn,
            'cost_fp': cost_fp,
            'total_cost': cost_fn + cost_fp,
            'recall': recall,
            'precision': precision
        })
        
    cost_df = pd.DataFrame(cost_results)
    cost_df.to_csv(os.path.join(PROCESSED_DIR, 'cost_by_threshold.csv'), index=False)
    
    # Cumulative Gains
    sorted_idx = np.argsort(y_prob)[::-1]
    y_sorted = y_test_arr[sorted_idx]
    amt_sorted = amt_test_arr[sorted_idx]
    
    n = len(y_sorted)
    pct_pop = np.arange(1, n + 1) / n * 100
    cum_fraud_pct = np.cumsum(y_sorted) / y_sorted.sum() * 100
    cum_fraud_amt_pct = np.cumsum(amt_sorted * y_sorted) / (amt_sorted * y_sorted).sum() * 100
    
    gains_df = pd.DataFrame({
        'pct_population': pct_pop,
        'cum_fraud_pct': cum_fraud_pct,
        'cum_fraud_amt_pct': cum_fraud_amt_pct,
        'baseline': pct_pop
    })
    # Downsample for dashboard performance
    gains_df.iloc[::100].to_csv(os.path.join(PROCESSED_DIR, 'cumulative_gains.csv'), index=False)
    
    # Scenarios
    opt_idx = cost_df['total_cost'].idxmin()
    opt_thresh = cost_df.loc[opt_idx, 'threshold']
    
    def get_scenario_cost(thresh):
        y_pred = (y_prob >= thresh).astype(int)
        fn_cost = amt_test_arr[(y_pred == 0) & (y_test_arr == 1)].sum() * COST_FN_RATIO
        fp_cost = amt_test_arr[(y_pred == 1) & (y_test_arr == 0)].sum() * COST_FP_RATIO
        return fn_cost, fp_cost, fn_cost + fp_cost

    s1_fn, s1_fp, s1_tot = (amt_test_arr[y_test_arr == 1].sum() * COST_FN_RATIO), 0, (amt_test_arr[y_test_arr == 1].sum() * COST_FN_RATIO)
    s2_fn, s2_fp, s2_tot = get_scenario_cost(0.5)
    s3_fn, s3_fp, s3_tot = get_scenario_cost(opt_thresh)
    
    scenarios_df = pd.DataFrame([
        {'escenario': 'Sin sistema', 'costo_fn': s1_fn, 'costo_fp': s1_fp, 'total': s1_tot, 'recall': 0, 'precision': 0},
        {'escenario': 'Umbral 0.5', 'costo_fn': s2_fn, 'costo_fp': s2_fp, 'total': s2_tot, 
         'recall': cost_df.loc[(cost_df['threshold'] - 0.5).abs().idxmin(), 'recall'], 
         'precision': cost_df.loc[(cost_df['threshold'] - 0.5).abs().idxmin(), 'precision']},
        {'escenario': f'Umbral optimo ({opt_thresh:.2f})', 'costo_fn': s3_fn, 'costo_fp': s3_fp, 'total': s3_tot, 
         'recall': cost_df.loc[opt_idx, 'recall'], 'precision': cost_df.loc[opt_idx, 'precision']},
    ])
    scenarios_df.to_csv(os.path.join(PROCESSED_DIR, 'cost_scenarios.csv'), index=False)
    
    # KPIs
    kpis = {
        'auc_roc': auc,
        'opt_threshold': opt_thresh,
        'opt_recall': cost_df.loc[opt_idx, 'recall'],
        'opt_precision': cost_df.loc[opt_idx, 'precision'],
        'total_fraud_amt': tx.loc[tx['isFraud'] == 1, 'TransactionAmt'].sum(),
        'fraud_rate_global': global_fraud_rate,
        'cost_fn_ratio': COST_FN_RATIO,
        'cost_fp_ratio': COST_FP_RATIO,
    }
    pd.DataFrame([kpis]).to_csv(os.path.join(PROCESSED_DIR, 'model_kpis.csv'), index=False)
    
    print("All artifacts regenerated successfully in data/processed/")

if __name__ == "__main__":
    main()
