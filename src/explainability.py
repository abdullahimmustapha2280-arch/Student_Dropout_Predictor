import shap
import joblib
import matplotlib.pyplot as plt

model = joblib.load("models/student_dropout_pipeline.pkl")

explainer = shap.Explainer(model.named_steps["classifier"])

# Use transformed training data if available
# Example:
# transformed = model.named_steps["preprocessor"].transform(X_train)

# shap_values = explainer(transformed)
# shap.plots.waterfall(shap_values[0])

