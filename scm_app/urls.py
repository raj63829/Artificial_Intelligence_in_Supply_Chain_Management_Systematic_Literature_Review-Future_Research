from django.urls import path
from . import views

urlpatterns = [
    # Auth
    path('login/',    views.login_view,    name='login'),
    path('register/', views.register_view, name='register'),
    path('logout/',   views.logout_view,   name='logout'),

    # Core
    path('',           views.dashboard,    name='dashboard'),
    path('shipments/', views.shipments,    name='shipments'),
    path('upload/',    views.upload_dataset, name='upload'),

    # AI Predictions
    path('prediction/', views.prediction,     name='prediction'),
    path('demand/',     views.demand_forecast, name='demand_forecast'),
    path('fraud/',      views.fraud_detection, name='fraud_detection'),
    path('risk/',       views.risk_analysis,   name='risk_analysis'),

    # Analytics
    path('visualizations/', views.visualizations,      name='visualizations'),
    path('supplier/',       views.supplier_performance, name='supplier_performance'),

    # ML Model Evaluation
    path('metrics/',    views.model_metrics, name='model_metrics'),
    path('comparison/', views.comparison,    name='comparison'),
    path('train/',      views.train_view,    name='train_view'),
    path('train/start/', views.start_training_api, name='start_training'),
    path('train/status/', views.training_status_api, name='training_status'),
]
