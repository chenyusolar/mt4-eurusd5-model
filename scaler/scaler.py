import json

scaler_data = {
    "mean": scaler.mean_.tolist(),
    "scale": scaler.scale_.tolist()
}

with open("scaler.json", "w") as f:
    json.dump(scaler_data, f)
