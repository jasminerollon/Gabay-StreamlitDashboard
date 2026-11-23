from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def rf(max_depth=16, min_samples_leaf=20, max_features="sqrt", n_estimators=150):
    return RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                  min_samples_leaf=min_samples_leaf, max_features=max_features,
                                  class_weight="balanced_subsample", n_jobs=-1, random_state=0)


def xgb(learning_rate=0.1, max_depth=6, subsample=0.8, colsample_bytree=0.8, min_child_weight=1,
        reg_lambda=1, gamma=0):
    return XGBClassifier(objective="multi:softprob", tree_method="hist", enable_categorical=True,
                         n_estimators=600, early_stopping_rounds=30, learning_rate=learning_rate,
                         max_depth=max_depth, subsample=subsample, colsample_bytree=colsample_bytree,
                         min_child_weight=min_child_weight, reg_lambda=reg_lambda, gamma=gamma,
                         n_jobs=-1, random_state=0)