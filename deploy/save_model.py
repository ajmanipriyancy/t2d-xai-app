# PASTE THIS AS A NEW CELL AT THE VERY END OF YOUR COLAB NOTEBOOK (after Step 36/45).
# It saves the SAME XGBoost model (trained on X_fit) that you used for threshold + SHAP.
import json
xgb_model.get_booster().save_model("xgb_model.json")
meta = {"threshold": 0.666, "features": list(X_fit.columns)}
json.dump(meta, open("meta.json", "w"))
print(meta)
from google.colab import files
files.download("xgb_model.json"); files.download("meta.json")
