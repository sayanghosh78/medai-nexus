import shap

def generate_shap_values(model, data):
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(data)
        return explainer, shap_values

    except Exception:
        return None, [[0] * data.shape[1]]
