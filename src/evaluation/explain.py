import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from src.evaluation.metrics import LEVELS, draws
from src.features.build_features import get_xy
from src.models import tree_models

LABELS = {"educ": "Education level", "reg": "Region", "dskill_score": "Digital skill score",
          "work_type_major": "Type of work", "age": "Age", "internet": "Internet use", "sex": "Sex",
          "drink_water": "Drinking water source", "toilet": "Toilet facility", "tenure": "Housing tenure",
          "work_class": "Class of worker", "work": "Has job or business", "urbanity": "Urban / rural",
          "roof": "Roof material", "wall": "Wall material", "floor_main": "Floor material",
          "building": "Building type", "electricity": "Electricity", "beneficiary_4ps": "4Ps beneficiary",
          "hh_pc": "Household PC", "hh_smartphone": "Household smartphone", "hh_tablet": "Household tablet",
          "hh_ref": "Household refrigerator", "hh_motor": "Household motorcycle",
          "hh_washing": "Household washing machine", "hh_aircon": "Household air conditioner",
          "hh_car": "Household car", "hh_oven": "Household oven", "hh_audio": "Household audio system",
          "hh_radio": "Household radio", "hh_anatv": "Household analog TV", "hh_digitv": "Household digital TV",
          "hh_landline": "Household landline", "hh_basicphone": "Household basic phone",
          "hh_cabnet": "Internet with cable", "hh_nocabnet": "Internet without cable",
          "hh_mobsub": "Mobile subscription", "hh_vstream": "Video streaming", "hh_mstream": "Music streaming"}

def xgb_shap(model, X, n=5000, seed=0):
    """Mean |SHAP| per feature from XGBoost's built-in TreeSHAP (one column per class if multiclass)."""
    Xs = X.sample(min(n, len(X)), random_state=seed)
    contrib = model.get_booster().predict(xgb.DMatrix(Xs, enable_categorical=True), pred_contribs=True)
    mean = np.abs(contrib).mean(axis=0)[..., :-1]          # drop the bias term
    if mean.ndim == 2:
        imp = pd.DataFrame(mean.T, index=X.columns, columns=LEVELS)
        imp["overall"] = imp.mean(axis=1)
    else:
        imp = pd.DataFrame({"overall": mean}, index=X.columns)
    return imp.sort_values("overall", ascending=False)


def plot_importance(imp, path, top=15):
    t = imp.head(top)[::-1].rename(index=lambda c: LABELS.get(c, c))
    cols = [c for c in t.columns if c != "overall"]
    ax = (t[cols] if cols else t[["overall"]]).plot.barh(stacked=True, figsize=(7, 5.5))
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_ylabel("")
    if cols:
        ax.legend(title="Literacy level", fontsize=8)
    else:
        ax.get_legend().remove()
    plt.tight_layout()
    plt.savefig(path, dpi=200)


def basic_vs_functional(df, params, reps=100):
    """XGBoost on levels 2 vs 3 only: test AUC (household bootstrap CI) and SHAP importance."""
    data = {}
    for name in ["train", "val", "test"]:
        X, y, _ = get_xy(df, "C", name)
        keep = (y >= 2).to_numpy()
        data[name] = (X[keep], (y[keep] == 3).astype(int), df.loc[X.index[keep], "hhid"].to_numpy())
    model = tree_models.xgb(**params).set_params(objective="binary:logistic")
    model.fit(data["train"][0], data["train"][1], eval_set=[data["val"][:2]], verbose=False)
    Xte, yte, hh = data["test"]
    p = model.predict_proba(Xte)[:, 1]
    auc = roc_auc_score(yte, p)
    boot = [roc_auc_score(yte.to_numpy()[i], p[i]) for i in draws(hh, reps)]
    summary = pd.Series({"auc": auc, "auc_lo": np.quantile(boot, 0.025), "auc_hi": np.quantile(boot, 0.975),
                         "n_test": len(yte)})
    return summary, xgb_shap(model, Xte)