from django.http import JsonResponse
from rest_framework.decorators import api_view
import joblib
import numpy as np
import pandas as pd
import os

# Load the trained model once
model_path = os.path.join(os.path.dirname(__file__), 'reversible_capacity_model.pkl')
model = joblib.load(model_path)

# Load biomass priority mapping
biomass_csv_path = os.path.join(os.path.dirname(__file__), 'biomass_priority_mapping.csv')
biomass_df = pd.read_csv(biomass_csv_path)
BIOMASS_PRIORITY = dict(zip(biomass_df['Biomass'], biomass_df['BiomassPriority']))

@api_view(['POST'])
def predict_capacity(request):
    try:
        data = request.data

        # Map biomass to priority number
        biomass_name = data.get("Biomass")
        if biomass_name not in BIOMASS_PRIORITY:
            return JsonResponse({"error": f"Invalid biomass name: {biomass_name}"}, status=400)
        biomass_number = BIOMASS_PRIORITY[biomass_name]

        # Collect features in the same order as model trained
        feature_order = [
            "pyrolusis", "BET", "ICE", "Rch", "Cycle N",
            "Retention ratio", "H charge", "H capacity"
        ]

        features = [float(data[feat]) for feat in feature_order]
        features.insert(0, biomass_number)  # biomass as first feature

        features_array = np.array(features).reshape(1, -1)

        # Predict
        pred = model.predict(features_array)[0]

        return JsonResponse({"Reversible_capacity": float(pred)})

    except Exception as e:
        return JsonResponse({"error": str(e)}, status=500)
