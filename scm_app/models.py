from django.db import models

class Shipment(models.Model):
    shipment_id           = models.CharField(max_length=20)
    product_category      = models.CharField(max_length=50)
    supplier_rating       = models.FloatField()
    lead_time_days        = models.IntegerField()
    inventory_level       = models.IntegerField()
    demand_forecast       = models.IntegerField()
    actual_demand         = models.IntegerField()
    transport_mode        = models.CharField(max_length=20)
    distance_km           = models.IntegerField()
    shipping_cost         = models.FloatField()
    warehouse_utilization = models.FloatField()
    delay_hours           = models.IntegerField()
    risk_score            = models.FloatField()
    fraud_flag            = models.IntegerField()
    delivery_status       = models.CharField(max_length=20)
    customer_satisfaction = models.FloatField()

    class Meta:
        ordering = ['shipment_id']

    def __str__(self):
        return f"{self.shipment_id} - {self.delivery_status}"

    def risk_level(self):
        if self.risk_score < 0.33:
            return 'Low'
        elif self.risk_score < 0.66:
            return 'Medium'
        return 'High'
