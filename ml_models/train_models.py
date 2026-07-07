"""
AI Supply Chain Management - Full Model Training Script
Trains ALL models: Delivery Status, Demand Forecast, Fraud Detection, Risk Analysis
Run once: python ml_models/train_models.py
"""
import pandas as pd
import numpy as np
import joblib, json, os, warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                               RandomForestRegressor)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                              confusion_matrix, r2_score, mean_absolute_error, mean_squared_error)
warnings.filterwarnings('ignore')

try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("XGBoost not found - skipping XGB models (install with: pip install xgboost)")

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, '..', 'datasets', 'AI_Supply_Chain_Management_Dataset_50000.csv')
STATIC_DIR   = os.path.join(BASE_DIR, '..', 'static', 'ml_outputs')
os.makedirs(STATIC_DIR, exist_ok=True)

# ─── Preprocessing ────────────────────────────────────────────────────────────
def load_and_preprocess():
    print("  Reading CSV...")
    df = pd.read_csv(DATASET_PATH)
    df.dropna(inplace=True)

    le_category  = LabelEncoder()
    le_transport = LabelEncoder()
    le_status    = LabelEncoder()

    df['product_category_enc'] = le_category.fit_transform(df['product_category'])
    df['transport_mode_enc']   = le_transport.fit_transform(df['transport_mode'])
    df['delivery_status_enc']  = le_status.fit_transform(df['delivery_status'])

    # Risk level: 0=Low  1=Medium  2=High
    df['risk_level_enc'] = pd.cut(df['risk_score'],
                                   bins=[0, 0.33, 0.66, 1.0],
                                   labels=[0, 1, 2],
                                   include_lowest=True).astype(int)

    FEATURES = ['supplier_rating', 'lead_time_days', 'inventory_level',
                'distance_km',     'shipping_cost',  'warehouse_utilization',
                'delay_hours',     'product_category_enc', 'transport_mode_enc']

    X        = df[FEATURES].values
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    joblib.dump(scaler,       os.path.join(BASE_DIR, 'scaler.pkl'))
    joblib.dump(le_category,  os.path.join(BASE_DIR, 'le_category.pkl'))
    joblib.dump(le_transport, os.path.join(BASE_DIR, 'le_transport.pkl'))
    joblib.dump(le_status,    os.path.join(BASE_DIR, 'le_status.pkl'))

    class_names = list(le_status.classes_)
    with open(os.path.join(BASE_DIR, 'class_names.json'), 'w') as f:
        json.dump(class_names, f)

    return X_scaled, df, class_names

# ─── Metric helpers ───────────────────────────────────────────────────────────
def eval_clf(model, X_te, y_te):
    yp = model.predict(X_te)
    return dict(accuracy=round(accuracy_score(y_te,yp)*100,2),
                precision=round(precision_score(y_te,yp,average='weighted',zero_division=0)*100,2),
                recall=round(recall_score(y_te,yp,average='weighted',zero_division=0)*100,2),
                f1=round(f1_score(y_te,yp,average='weighted',zero_division=0)*100,2),
                cm=confusion_matrix(y_te,yp).tolist())

def eval_bin(model, X_te, y_te):
    yp = model.predict(X_te)
    return dict(accuracy=round(accuracy_score(y_te,yp)*100,2),
                precision=round(precision_score(y_te,yp,average='binary',zero_division=0)*100,2),
                recall=round(recall_score(y_te,yp,average='binary',zero_division=0)*100,2),
                f1=round(f1_score(y_te,yp,average='binary',zero_division=0)*100,2))

def eval_reg(model, X_te, y_te):
    yp = model.predict(X_te)
    return dict(r2=round(r2_score(y_te,yp),4),
                mae=round(mean_absolute_error(y_te,yp),2),
                rmse=round(np.sqrt(mean_squared_error(y_te,yp)),2))

def save_cm(cm, classes, name):
    fig, ax = plt.subplots(figsize=(7,5))
    sns.heatmap(np.array(cm), annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes, ax=ax,
                linewidths=0.5, linecolor='#e0e0e0')
    ax.set_title(f'Confusion Matrix — {name}', fontsize=13, fontweight='bold', pad=10)
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
    plt.tight_layout()
    fname = f'cm_{name.lower().replace(" ","_")}.png'
    plt.savefig(os.path.join(STATIC_DIR, fname), dpi=110, bbox_inches='tight')
    plt.close()
    return fname

# ─── Comparison chart ─────────────────────────────────────────────────────────
def save_comparison_charts(results):
    models  = list(results.keys())
    metrics = ['accuracy','precision','recall','f1']
    labels  = ['Accuracy','Precision','Recall','F1-Score']
    colors  = ['#6366f1','#8b5cf6','#10b981','#f59e0b']
    x, w    = np.arange(len(models)), 0.18

    fig, ax = plt.subplots(figsize=(13,6))
    for i,(metric,label,color) in enumerate(zip(metrics,labels,colors)):
        vals = [results[m][metric] for m in models]
        bars = ax.bar(x+i*w, vals, w, label=label, color=color, alpha=0.88)
        for bar,val in zip(bars,vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.4,
                    f'{val:.1f}', ha='center', va='bottom', fontsize=8)
    ax.set_xticks(x+w*1.5); ax.set_xticklabels(models, rotation=15, ha='right')
    ax.set_ylim(0,115); ax.set_ylabel('Score (%)'); ax.legend(loc='upper right')
    ax.set_title('Model Comparison — All Metrics', fontsize=14, fontweight='bold')
    ax.grid(axis='y', linestyle='--', alpha=0.4); plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR,'model_comparison_bar.png'), dpi=110, bbox_inches='tight')
    plt.close()

    fig, ax = plt.subplots(figsize=(11,5))
    for metric,label,color in zip(metrics,labels,colors):
        vals = [results[m][metric] for m in models]
        ax.plot(models, vals, marker='o', label=label, color=color, linewidth=2, markersize=7)
    ax.set_title('Model Performance Trends', fontsize=14, fontweight='bold')
    ax.set_ylim(0,110); ax.set_ylabel('Score (%)'); ax.legend()
    ax.grid(linestyle='--', alpha=0.4); plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR,'model_comparison_line.png'), dpi=110, bbox_inches='tight')
    plt.close()

# ─── Data visualisation charts ────────────────────────────────────────────────
def save_data_charts(df):
    # 1. Delivery status pie
    fig,ax = plt.subplots(figsize=(7,5))
    vc = df['delivery_status'].value_counts()
    ax.pie(vc.values, labels=vc.index, autopct='%1.1f%%',
           colors=['#6366f1','#f59e0b','#ef4444'], startangle=140,
           wedgeprops={'edgecolor':'white','linewidth':1.5})
    ax.set_title('Delivery Status Distribution', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR,'pie_delivery_status.png'), dpi=110, bbox_inches='tight')
    plt.close()

    # 2. Product category bar
    fig,ax = plt.subplots(figsize=(10,5))
    vc = df['product_category'].value_counts()
    ax.bar(vc.index, vc.values, color='#6366f1', alpha=0.85)
    ax.set_title('Shipments by Product Category', fontsize=13, fontweight='bold')
    ax.set_ylabel('Count'); plt.xticks(rotation=30, ha='right')
    ax.grid(axis='y', linestyle='--', alpha=0.4); plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR,'bar_product_category.png'), dpi=110, bbox_inches='tight')
    plt.close()

    # 3. Supplier rating line
    fig,ax = plt.subplots(figsize=(9,5))
    avg = df.groupby('transport_mode')['supplier_rating'].mean().sort_values()
    ax.plot(avg.index, avg.values, marker='s', color='#10b981', linewidth=2.5, markersize=9)
    ax.set_title('Avg Supplier Rating by Transport Mode', fontsize=13, fontweight='bold')
    ax.set_ylabel('Rating'); ax.grid(linestyle='--', alpha=0.4); plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR,'line_supplier_rating.png'), dpi=110, bbox_inches='tight')
    plt.close()

    # 4. Risk distribution
    fig,ax = plt.subplots(figsize=(8,5))
    df['risk_level'] = pd.cut(df['risk_score'], bins=[0,0.33,0.66,1.0],
                               labels=['Low','Medium','High'], include_lowest=True)
    vc = df['risk_level'].value_counts().reindex(['Low','Medium','High'])
    ax.bar(['Low','Medium','High'], vc.values, color=['#10b981','#f59e0b','#ef4444'], alpha=0.88)
    ax.set_title('Risk Level Distribution', fontsize=13, fontweight='bold')
    ax.set_ylabel('Count'); ax.grid(axis='y', linestyle='--', alpha=0.4); plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR,'bar_risk_levels.png'), dpi=110, bbox_inches='tight')
    plt.close()

    # 5. Demand trend (sample 500)
    fig,ax = plt.subplots(figsize=(10,5))
    sample = df.sample(500, random_state=42).sort_index()
    ax.plot(range(len(sample)), sample['demand_forecast'].values,
            color='#6366f1', alpha=0.75, linewidth=1.2, label='Demand Forecast')
    ax.plot(range(len(sample)), sample['actual_demand'].values,
            color='#10b981', alpha=0.75, linewidth=1.2, label='Actual Demand')
    ax.set_title('Demand Forecast vs Actual (Sample 500)', fontsize=13, fontweight='bold')
    ax.set_xlabel('Sample Index'); ax.set_ylabel('Units')
    ax.legend(); ax.grid(linestyle='--', alpha=0.4); plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR,'line_demand_trend.png'), dpi=110, bbox_inches='tight')
    plt.close()

    # 6. Fraud pie
    fig,ax = plt.subplots(figsize=(7,5))
    fvc = df['fraud_flag'].value_counts()
    ax.pie(fvc.values,
           labels=[{0:'Non-Fraud',1:'Fraud'}.get(i,str(i)) for i in fvc.index],
           autopct='%1.1f%%', colors=['#10b981','#ef4444'], startangle=140,
           wedgeprops={'edgecolor':'white','linewidth':1.5})
    ax.set_title('Fraud Distribution', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(STATIC_DIR,'pie_fraud.png'), dpi=110, bbox_inches='tight')
    plt.close()

# ─── Main ─────────────────────────────────────────────────────────────────────
def train():
    print("=" * 60)
    print("  AI SCM - Full Model Training Pipeline")
    print("=" * 60)

    X, df, class_names = load_and_preprocess()

    y_status = df['delivery_status_enc'].values
    y_demand = df['demand_forecast'].values
    y_fraud  = df['fraud_flag'].values
    y_risk   = df['risk_level_enc'].values

    X_tr, X_te, ys_tr, ys_te = train_test_split(X, y_status, test_size=0.2, random_state=42, stratify=y_status)
    _,    _,    yd_tr, yd_te = train_test_split(X, y_demand,  test_size=0.2, random_state=42)
    _,    _,    yf_tr, yf_te = train_test_split(X, y_fraud,   test_size=0.2, random_state=42, stratify=y_fraud)
    _,    _,    yr_tr, yr_te = train_test_split(X, y_risk,    test_size=0.2, random_state=42, stratify=y_risk)

    # ── 1. Delivery Status Classifiers ────────────────────────────────────────
    print("\n[1/4] Delivery Status Classifiers")
    status_models = {
        'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'Logistic Regression': LogisticRegression(max_iter=500, random_state=42),
        'Decision Tree':       DecisionTreeClassifier(max_depth=8, random_state=42),
        'Gradient Boosting':   GradientBoostingClassifier(n_estimators=100, random_state=42),
        'KNN':                 KNeighborsClassifier(n_neighbors=7, n_jobs=-1),
    }
    if HAS_XGB:
        status_models['XGBoost'] = XGBClassifier(n_estimators=100, random_state=42,
                                                  use_label_encoder=False, eval_metric='mlogloss',
                                                  verbosity=0, n_jobs=-1)
    status_results = {}
    for name, model in status_models.items():
        print(f"  Training {name}...", end=' ', flush=True)
        model.fit(X_tr, ys_tr)
        m = eval_clf(model, X_te, ys_te)
        m['cm_image'] = save_cm(m['cm'], class_names, name)
        status_results[name] = m
        pkl = name.lower().replace(' ','_') + '_model.pkl'
        joblib.dump(model, os.path.join(BASE_DIR, pkl))
        print(f"Acc={m['accuracy']}%  F1={m['f1']}%")

    # Also save best delay model as delay_model.pkl
    best_name = max(status_results, key=lambda k: status_results[k]['accuracy'])
    best_mdl  = joblib.load(os.path.join(BASE_DIR, best_name.lower().replace(' ','_')+'_model.pkl'))
    joblib.dump(best_mdl, os.path.join(BASE_DIR, 'delay_model.pkl'))
    print(f"  -> delay_model.pkl = {best_name}")

    # ── 2. Demand Forecast Regressors ─────────────────────────────────────────
    print("\n[2/4] Demand Forecast Regressors")
    demand_results = {}

    rf_dem = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    print("  Training RF Demand...", end=' ', flush=True)
    rf_dem.fit(X_tr, yd_tr)
    m = eval_reg(rf_dem, X_te, yd_te)
    demand_results['Random Forest'] = m
    joblib.dump(rf_dem, os.path.join(BASE_DIR, 'demand_model.pkl'))
    print(f"R^2={m['r2']}  MAE={m['mae']}")

    if HAS_XGB:
        xgb_dem = XGBRegressor(n_estimators=100, random_state=42, verbosity=0, n_jobs=-1)
        print("  Training XGB Demand...", end=' ', flush=True)
        xgb_dem.fit(X_tr, yd_tr)
        m = eval_reg(xgb_dem, X_te, yd_te)
        demand_results['XGBoost'] = m
        joblib.dump(xgb_dem, os.path.join(BASE_DIR, 'demand_xgb_model.pkl'))
        print(f"R^2={m['r2']}  MAE={m['mae']}")

    # ── 3. Fraud Detection Classifiers ────────────────────────────────────────
    print("\n[3/4] Fraud Detection Classifiers")
    fraud_results = {}

    lr_fr = LogisticRegression(max_iter=500, random_state=42)
    print("  Training LR Fraud...", end=' ', flush=True)
    lr_fr.fit(X_tr, yf_tr)
    m = eval_bin(lr_fr, X_te, yf_te)
    fraud_results['Logistic Regression'] = m
    joblib.dump(lr_fr, os.path.join(BASE_DIR, 'fraud_model.pkl'))
    print(f"Acc={m['accuracy']}%  F1={m['f1']}%")

    rf_fr = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    print("  Training RF Fraud...", end=' ', flush=True)
    rf_fr.fit(X_tr, yf_tr)
    m = eval_bin(rf_fr, X_te, yf_te)
    fraud_results['Random Forest'] = m
    joblib.dump(rf_fr, os.path.join(BASE_DIR, 'fraud_rf_model.pkl'))
    print(f"Acc={m['accuracy']}%  F1={m['f1']}%")

    # ── 4. Risk Analysis Classifier ───────────────────────────────────────────
    print("\n[4/4] Risk Analysis Classifier")
    risk_results = {}

    if HAS_XGB:
        xgb_risk = XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False,
                                  eval_metric='mlogloss', verbosity=0, n_jobs=-1)
        print("  Training XGB Risk...", end=' ', flush=True)
        xgb_risk.fit(X_tr, yr_tr)
        m = eval_clf(xgb_risk, X_te, yr_te)
        risk_results['XGBoost'] = m
        joblib.dump(xgb_risk, os.path.join(BASE_DIR, 'risk_model.pkl'))
        print(f"Acc={m['accuracy']}%  F1={m['f1']}%")
    else:
        rf_risk = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        print("  Training RF Risk...", end=' ', flush=True)
        rf_risk.fit(X_tr, yr_tr)
        m = eval_clf(rf_risk, X_te, yr_te)
        risk_results['Random Forest'] = m
        joblib.dump(rf_risk, os.path.join(BASE_DIR, 'risk_model.pkl'))
        print(f"Acc={m['accuracy']}%  F1={m['f1']}%")

    # ── Charts ────────────────────────────────────────────────────────────────
    print("\nGenerating charts...")
    save_comparison_charts(status_results)
    save_data_charts(df)

    # ── Save JSON metrics ─────────────────────────────────────────────────────
    def strip(d): return {k:{mk:mv for mk,mv in v.items() if mk!='y_pred'} for k,v in d.items()}
    with open(os.path.join(BASE_DIR,'model_metrics.json'),'w') as f:
        json.dump(strip(status_results), f, indent=2)
    with open(os.path.join(BASE_DIR,'demand_metrics.json'),'w') as f:
        json.dump(demand_results, f, indent=2)
    with open(os.path.join(BASE_DIR,'fraud_metrics.json'),'w') as f:
        json.dump(fraud_results, f, indent=2)
    with open(os.path.join(BASE_DIR,'risk_metrics.json'),'w') as f:
        json.dump(strip(risk_results), f, indent=2)

    print("\n[OK] All models trained and saved!")
    print("=" * 60)

if __name__ == '__main__':
    train()
