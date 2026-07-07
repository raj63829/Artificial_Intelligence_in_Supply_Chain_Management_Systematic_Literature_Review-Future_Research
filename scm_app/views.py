import os, json, joblib, io
import numpy as np
import pandas as pd
from django.shortcuts import render, redirect
from django.contrib.auth import login, logout
from django.contrib.auth.forms import AuthenticationForm, UserCreationForm
from django.contrib.auth.decorators import login_required
from django.conf import settings
from .models import Shipment

BASE_DIR     = settings.BASE_DIR
ML_DIR       = os.path.join(BASE_DIR, 'ml_models')
DATASET_PATH = os.path.join(BASE_DIR, 'datasets', 'AI_Supply_Chain_Management_Dataset_50000.csv')

def _json(fname):
    p = os.path.join(ML_DIR, fname)
    if os.path.exists(p):
        with open(p) as f: return json.load(f)
    return {}

def _model(name):
    p = os.path.join(ML_DIR, name)
    return joblib.load(p) if os.path.exists(p) else None

def _base_features(post, le_cat, le_tm):
    cat_enc = le_cat.transform([post['product_category']])[0]
    tm_enc  = le_tm.transform([post['transport_mode']])[0]
    return np.array([[
        float(post['supplier_rating']),
        int(post['lead_time_days']),
        int(post['inventory_level']),
        int(post['distance_km']),
        float(post['shipping_cost']),
        float(post['warehouse_utilization']),
        int(post['delay_hours']),
        cat_enc, tm_enc,
    ]])

def _load_choices():
    df = pd.read_csv(DATASET_PATH)
    return sorted(df['product_category'].unique()), sorted(df['transport_mode'].unique()), df

# ── Auth ──────────────────────────────────────────────────────────────────────
def login_view(request):
    form = AuthenticationForm(request, data=request.POST or None)
    if request.method == 'POST' and form.is_valid():
        login(request, form.get_user())
        return redirect('dashboard')
    return render(request, 'scm_app/login.html', {'form': form})

def register_view(request):
    form = UserCreationForm(request.POST or None)
    if request.method == 'POST' and form.is_valid():
        login(request, form.save())
        return redirect('dashboard')
    return render(request, 'scm_app/register.html', {'form': form})

def logout_view(request):
    logout(request)
    return redirect('login')

# ── Dashboard ─────────────────────────────────────────────────────────────────
@login_required
def dashboard(request):
    metrics = _json('model_metrics.json')
    best    = max(metrics, key=lambda m: metrics[m]['accuracy']) if metrics else None
    df      = pd.read_csv(DATASET_PATH)
    total   = len(df)

    on_time_pct  = round(len(df[df['delivery_status']=='On Time'])/total*100, 1)
    avg_rating   = round(df['supplier_rating'].mean(), 2)
    fraud_count  = int(df['fraud_flag'].sum())
    delayed_pct  = round(len(df[df['delivery_status']=='Delayed'])/total*100, 1)
    avg_risk     = round(df['risk_score'].mean(), 3)
    avg_sat      = round(df['customer_satisfaction'].mean(), 2)

    ds   = df['delivery_status'].value_counts()
    cat  = df['product_category'].value_counts()
    tm   = df['transport_mode'].value_counts()
    df['risk_level'] = pd.cut(df['risk_score'], bins=[0,0.33,0.66,1.0],
                               labels=['Low','Medium','High'], include_lowest=True)
    risk = df['risk_level'].value_counts().reindex(['Low','Medium','High']).fillna(0)

    ctx = {
        'metrics': metrics, 'best_model': best,
        'total': f'{total:,}', 'on_time_pct': on_time_pct,
        'avg_rating': avg_rating, 'fraud_count': f'{fraud_count:,}',
        'delayed_pct': delayed_pct, 'avg_risk': avg_risk, 'avg_sat': avg_sat,
        'ds_labels':   json.dumps(ds.index.tolist()),
        'ds_values':   json.dumps(ds.values.tolist()),
        'cat_labels':  json.dumps(cat.index.tolist()),
        'cat_values':  json.dumps(cat.values.tolist()),
        'tm_labels':   json.dumps(tm.index.tolist()),
        'tm_values':   json.dumps(tm.values.tolist()),
        'risk_labels': json.dumps(['Low','Medium','High']),
        'risk_values': json.dumps([int(v) for v in risk.values.tolist()]),
    }
    return render(request, 'scm_app/dashboard.html', ctx)

# ── Shipments ─────────────────────────────────────────────────────────────────
@login_required
def shipments(request):
    if Shipment.objects.count() == 0:
        df = pd.read_csv(DATASET_PATH).head(500)
        objs = [Shipment(
            shipment_id=r['shipment_id'], product_category=r['product_category'],
            supplier_rating=r['supplier_rating'], lead_time_days=int(r['lead_time_days']),
            inventory_level=int(r['inventory_level']), demand_forecast=int(r['demand_forecast']),
            actual_demand=int(r['actual_demand']), transport_mode=r['transport_mode'],
            distance_km=int(r['distance_km']), shipping_cost=r['shipping_cost'],
            warehouse_utilization=r['warehouse_utilization'], delay_hours=int(r['delay_hours']),
            risk_score=r['risk_score'], fraud_flag=int(r['fraud_flag']),
            delivery_status=r['delivery_status'], customer_satisfaction=r['customer_satisfaction'],
        ) for _, r in df.iterrows()]
        Shipment.objects.bulk_create(objs)

    search = request.GET.get('q', '')
    status = request.GET.get('status', '')
    risk_f = request.GET.get('risk', '')
    qs = Shipment.objects.all()
    if search:
        qs = qs.filter(shipment_id__icontains=search) | qs.filter(product_category__icontains=search)
    if status:
        qs = qs.filter(delivery_status=status)

    ctx = {
        'shipments': qs[:200], 'search': search, 'status': status,
        'statuses':  ['On Time','Delayed','Cancelled'],
        'total_db':  Shipment.objects.count(),
    }
    return render(request, 'scm_app/shipments.html', ctx)

# ── Upload Dataset ────────────────────────────────────────────────────────────
@login_required
def upload_dataset(request):
    message = None
    if request.method == 'POST' and request.FILES.get('csv_file'):
        try:
            f  = request.FILES['csv_file']
            df = pd.read_csv(io.StringIO(f.read().decode('utf-8')))
            required = ['shipment_id','product_category','supplier_rating','lead_time_days',
                        'inventory_level','demand_forecast','actual_demand','transport_mode',
                        'distance_km','shipping_cost','warehouse_utilization','delay_hours',
                        'risk_score','fraud_flag','delivery_status','customer_satisfaction']
            missing = [c for c in required if c not in df.columns]
            if missing:
                message = {'type':'error','text':f"Missing columns: {', '.join(missing)}"}
            else:
                Shipment.objects.all().delete()
                objs = [Shipment(
                    shipment_id=r['shipment_id'], product_category=r['product_category'],
                    supplier_rating=r['supplier_rating'], lead_time_days=int(r['lead_time_days']),
                    inventory_level=int(r['inventory_level']), demand_forecast=int(r['demand_forecast']),
                    actual_demand=int(r['actual_demand']), transport_mode=r['transport_mode'],
                    distance_km=int(r['distance_km']), shipping_cost=r['shipping_cost'],
                    warehouse_utilization=r['warehouse_utilization'], delay_hours=int(r['delay_hours']),
                    risk_score=r['risk_score'], fraud_flag=int(r['fraud_flag']),
                    delivery_status=r['delivery_status'], customer_satisfaction=r['customer_satisfaction'],
                ) for _, r in df.iterrows()]
                Shipment.objects.bulk_create(objs, batch_size=500)
                message = {'type':'success','text':f"✓ {len(df):,} records imported into database."}
        except Exception as e:
            message = {'type':'error','text':str(e)}

    ctx = {'message': message, 'db_count': Shipment.objects.count()}
    return render(request, 'scm_app/upload.html', ctx)

# ── Delivery Delay Prediction ─────────────────────────────────────────────────
@login_required
def prediction(request):
    result = error = None
    cats, tms, df = _load_choices()

    if request.method == 'POST':
        try:
            scaler    = _model('scaler.pkl')
            le_cat    = _model('le_category.pkl')
            le_tm     = _model('le_transport.pkl')
            le_status = _model('le_status.pkl')
            mname     = request.POST.get('model_name','random_forest')
            model     = _model(f'{mname}_model.pkl')
            if model is None: raise ValueError(f"Model '{mname}_model.pkl' not found.")
            feat   = _base_features(request.POST, le_cat, le_tm)
            scaled = scaler.transform(feat)
            pred   = model.predict(scaled)[0]
            proba  = model.predict_proba(scaled)[0] if hasattr(model,'predict_proba') else None
            label  = le_status.inverse_transform([pred])[0]
            result = {
                'label':  label,
                'classes':le_status.classes_.tolist(),
                'proba':  [round(p*100,1) for p in proba] if proba is not None else None,
                'model':  mname.replace('_',' ').title(),
            }
        except Exception as e:
            error = str(e)

    ctx = {
        'result':result,'error':error,'categories':cats,'transports':tms,
        'model_list':['random_forest','logistic_regression','decision_tree','gradient_boosting','knn'],
    }
    return render(request, 'scm_app/prediction.html', ctx)

# ── Demand Forecast ───────────────────────────────────────────────────────────
@login_required
def demand_forecast(request):
    result = error = None
    cats, tms, df  = _load_choices()
    metrics        = _json('demand_metrics.json')

    if request.method == 'POST':
        try:
            scaler = _model('scaler.pkl')
            le_cat = _model('le_category.pkl')
            le_tm  = _model('le_transport.pkl')
            mname  = request.POST.get('model_name','demand')
            model  = _model(f'{mname}_model.pkl')
            if model is None: raise ValueError(f"'{mname}_model.pkl' not found. Run train_models.py first.")
            feat   = _base_features(request.POST, le_cat, le_tm)
            scaled = scaler.transform(feat)
            val    = float(model.predict(scaled)[0])
            q33    = df['demand_forecast'].quantile(0.33)
            q66    = df['demand_forecast'].quantile(0.66)
            level  = 'High' if val > q66 else ('Low' if val < q33 else 'Medium')
            result = {'demand':round(val),'level':level,'model':mname.replace('_',' ').title()}
        except Exception as e:
            error = str(e)

    model_choices = [('demand','Random Forest')]
    if os.path.exists(os.path.join(ML_DIR,'demand_xgb_model.pkl')):
        model_choices.append(('demand_xgb','XGBoost'))

    ctx = {'result':result,'error':error,'categories':cats,'transports':tms,
           'metrics':metrics,'model_list':model_choices}
    return render(request, 'scm_app/demand_forecast.html', ctx)

# ── Fraud Detection ───────────────────────────────────────────────────────────
@login_required
def fraud_detection(request):
    result = error = None
    cats, tms, _ = _load_choices()
    metrics      = _json('fraud_metrics.json')

    if request.method == 'POST':
        try:
            scaler = _model('scaler.pkl')
            le_cat = _model('le_category.pkl')
            le_tm  = _model('le_transport.pkl')
            mname  = request.POST.get('model_name','fraud')
            model  = _model(f'{mname}_model.pkl')
            if model is None: raise ValueError(f"'{mname}_model.pkl' not found. Run train_models.py first.")
            feat   = _base_features(request.POST, le_cat, le_tm)
            scaled = scaler.transform(feat)
            pred   = int(model.predict(scaled)[0])
            proba  = model.predict_proba(scaled)[0] if hasattr(model,'predict_proba') else None
            result = {
                'label': 'Fraud' if pred==1 else 'Non-Fraud',
                'flag':  pred,
                'proba': [round(p*100,1) for p in proba] if proba is not None else None,
                'model': mname.replace('_',' ').title(),
            }
        except Exception as e:
            error = str(e)

    ctx = {'result':result,'error':error,'categories':cats,'transports':tms,
           'metrics':metrics,
           'model_list':[('fraud','Logistic Regression'),('fraud_rf','Random Forest')]}
    return render(request, 'scm_app/fraud_detection.html', ctx)

# ── Risk Analysis ─────────────────────────────────────────────────────────────
@login_required
def risk_analysis(request):
    result = error = None
    cats, tms, _ = _load_choices()
    metrics      = _json('risk_metrics.json')

    if request.method == 'POST':
        try:
            scaler = _model('scaler.pkl')
            le_cat = _model('le_category.pkl')
            le_tm  = _model('le_transport.pkl')
            model  = _model('risk_model.pkl')
            if model is None: raise ValueError("'risk_model.pkl' not found. Run train_models.py first.")
            feat   = _base_features(request.POST, le_cat, le_tm)
            scaled = scaler.transform(feat)
            pred   = int(model.predict(scaled)[0])
            proba  = model.predict_proba(scaled)[0] if hasattr(model,'predict_proba') else None
            risk_map = {0:'Low',1:'Medium',2:'High'}
            result = {
                'level': risk_map.get(pred,'Unknown'),
                'code':  pred,
                'proba': [round(p*100,1) for p in proba] if proba is not None else None,
                'model': 'XGBoost Risk Classifier',
            }
        except Exception as e:
            error = str(e)

    ctx = {'result':result,'error':error,'categories':cats,'transports':tms,'metrics':metrics}
    return render(request, 'scm_app/risk_analysis.html', ctx)

# ── Supplier Performance ──────────────────────────────────────────────────────
@login_required
def supplier_performance(request):
    df = pd.read_csv(DATASET_PATH)
    by_cat = df.groupby('product_category').agg(
        avg_rating    =('supplier_rating','mean'),
        avg_lead      =('lead_time_days','mean'),
        avg_cost      =('shipping_cost','mean'),
        count         =('shipment_id','count'),
        on_time_rate  =('delivery_status', lambda x:(x=='On Time').mean()*100),
        fraud_rate    =('fraud_flag','mean'),
    ).round(2).reset_index()

    by_tm = df.groupby('transport_mode').agg(
        avg_rating   =('supplier_rating','mean'),
        avg_cost     =('shipping_cost','mean'),
        count        =('shipment_id','count'),
        on_time_rate =('delivery_status', lambda x:(x=='On Time').mean()*100),
    ).round(2).reset_index()

    ctx = {
        'by_category':  by_cat.to_dict('records'),
        'by_transport': by_tm.to_dict('records'),
        'cat_labels':   json.dumps(by_cat['product_category'].tolist()),
        'cat_ratings':  json.dumps(by_cat['avg_rating'].tolist()),
        'cat_on_time':  json.dumps(by_cat['on_time_rate'].tolist()),
        'cat_costs':    json.dumps(by_cat['avg_cost'].tolist()),
        'tm_labels':    json.dumps(by_tm['transport_mode'].tolist()),
        'tm_ratings':   json.dumps(by_tm['avg_rating'].tolist()),
        'tm_on_time':   json.dumps(by_tm['on_time_rate'].tolist()),
    }
    return render(request, 'scm_app/supplier_performance.html', ctx)

# ── Model Metrics ─────────────────────────────────────────────────────────────
@login_required
def model_metrics(request):
    metrics     = _json('model_metrics.json')
    class_names = _json('class_names.json')
    selected    = request.GET.get('model', list(metrics.keys())[0] if metrics else None)
    ctx = {'metrics':metrics,'selected':selected,
           'detail':metrics.get(selected,{}),'class_names':class_names}
    return render(request, 'scm_app/model_metrics.html', ctx)

# ── Model Comparison ──────────────────────────────────────────────────────────
@login_required
def comparison(request):
    metrics = _json('model_metrics.json')
    labels  = list(metrics.keys())
    ctx = {
        'metrics': metrics,
        'labels':  json.dumps(labels),
        'acc':     json.dumps([metrics[m]['accuracy']  for m in labels]),
        'prec':    json.dumps([metrics[m]['precision'] for m in labels]),
        'rec':     json.dumps([metrics[m]['recall']    for m in labels]),
        'f1':      json.dumps([metrics[m]['f1']        for m in labels]),
    }
    return render(request, 'scm_app/comparison.html', ctx)

# ── Visualizations ────────────────────────────────────────────────────────────
@login_required
def visualizations(request):
    df  = pd.read_csv(DATASET_PATH)
    ds  = df['delivery_status'].value_counts()
    cat = df['product_category'].value_counts()
    tm  = df['transport_mode'].value_counts()
    df['risk_level'] = pd.cut(df['risk_score'], bins=[0,0.33,0.66,1.0],
                               labels=['Low','Medium','High'], include_lowest=True)
    risk     = df['risk_level'].value_counts().reindex(['Low','Medium','High']).fillna(0)
    avg_cost = df.groupby('transport_mode')['shipping_cost'].mean().round(2)
    fraud_vc = df['fraud_flag'].value_counts()
    avg_sat  = df.groupby('product_category')['customer_satisfaction'].mean().round(2)

    ctx = {
        'ds_labels':    json.dumps(ds.index.tolist()),
        'ds_values':    json.dumps(ds.values.tolist()),
        'cat_labels':   json.dumps(cat.index.tolist()),
        'cat_values':   json.dumps(cat.values.tolist()),
        'tm_labels':    json.dumps(tm.index.tolist()),
        'tm_values':    json.dumps(tm.values.tolist()),
        'risk_labels':  json.dumps(['Low','Medium','High']),
        'risk_values':  json.dumps([int(v) for v in risk.values.tolist()]),
        'cost_labels':  json.dumps(avg_cost.index.tolist()),
        'cost_values':  json.dumps(avg_cost.values.tolist()),
        'fraud_labels': json.dumps(['Non-Fraud','Fraud']),
        'fraud_values': json.dumps([int(fraud_vc.get(0,0)),int(fraud_vc.get(1,0))]),
        'sat_labels':   json.dumps(avg_sat.index.tolist()),
        'sat_values':   json.dumps(avg_sat.values.tolist()),
    }
    return render(request, 'scm_app/visualizations.html', ctx)

# ── Model Training ────────────────────────────────────────────────────────────
_training_process = None

@login_required
def train_view(request):
    metrics = _json('model_metrics.json')
    ctx = {
        'metrics': metrics,
        'has_metrics': bool(metrics),
    }
    return render(request, 'scm_app/train.html', ctx)

@login_required
def start_training_api(request):
    global _training_process
    from django.http import JsonResponse
    if request.method == 'POST':
        if _training_process is not None and _training_process.poll() is None:
            return JsonResponse({'status': 'error', 'message': 'Training is already in progress.'})
        
        log_path = os.path.join(ML_DIR, 'training.log')
        try:
            import sys, subprocess
            log_file = open(log_path, 'w', encoding='utf-8')
            script_path = os.path.join(ML_DIR, 'train_models.py')
            _training_process = subprocess.Popen(
                [sys.executable, script_path],
                stdout=log_file,
                stderr=subprocess.STDOUT,
                cwd=BASE_DIR
            )
            return JsonResponse({'status': 'success', 'message': 'Training pipeline started.'})
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)})
    return JsonResponse({'status': 'error', 'message': 'Invalid request method.'})

@login_required
def training_status_api(request):
    global _training_process
    is_running = False
    if _training_process is not None:
        if _training_process.poll() is None:
            is_running = True
        else:
            _training_process = None

    log_path = os.path.join(ML_DIR, 'training.log')
    logs = ""
    if os.path.exists(log_path):
        try:
            with open(log_path, 'r', encoding='utf-8', errors='replace') as f:
                logs = f.read()
        except Exception as e:
            logs = f"Error reading logs: {str(e)}"
    
    from django.http import JsonResponse
    return JsonResponse({
        'status': 'running' if is_running else 'idle',
        'logs': logs,
        'metrics': _json('model_metrics.json') if not is_running else {}
    })
