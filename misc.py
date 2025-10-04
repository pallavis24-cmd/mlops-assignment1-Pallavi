import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from typing import Tuple, Dict, Any, List

LOCAL_CSV = os.path.join("data", "data_boston.csv")
RESULTS_CSV = "results_summary.csv"

def load_boston() -> pd.DataFrame:
    if os.path.exists(LOCAL_CSV):
        df = pd.read_csv(LOCAL_CSV)
        if "MEDV" not in df.columns and "target" in df.columns:
            df = df.rename(columns={"target": "MEDV"})
        return df
    # fallback: use sklearn's openml access
    try:
        from sklearn.datasets import fetch_openml
        data = fetch_openml(name="boston", version=1, as_frame=True)
        df = data.frame.copy()
        if "MEDV" not in df.columns and "target" in df.columns:
            df = df.rename(columns={"target": "MEDV"})
        return df
    except Exception as e:
        raise RuntimeError("Unable to load Boston dataset locally or via OpenML.") from e

def get_X_y(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    X = df.drop(columns=["MEDV"]).values
    y = df["MEDV"].values
    return X, y

def robust_scale(X_train: np.ndarray, X_test: np.ndarray):
    scaler = RobustScaler()
    Xtr = scaler.fit_transform(X_train)
    Xte = scaler.transform(X_test)
    return Xtr, Xte, scaler

def repeated_evaluate(model_factory, X: np.ndarray, y: np.ndarray,
                      repeats: int = 5, test_size: float = 0.2, random_seed: int = 0) -> Dict[str, Any]:
    mses: List[float] = []
    rmses: List[float] = []
    r2s: List[float] = []
    last_preds = None
    last_ytest = None
    rng = np.random.RandomState(random_seed)
    for i in range(repeats):
        rs = int(rng.randint(0, 1_000_000))
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=rs)
        Xtr_s, Xte_s, _ = robust_scale(Xtr, Xte)
        model = model_factory()
        model.fit(Xtr_s, ytr)
        preds = model.predict(Xte_s)
        mse = float(mean_squared_error(yte, preds))
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(yte, preds))
        mses.append(mse)
        rmses.append(rmse)
        r2s.append(r2)
        last_preds = preds
        last_ytest = yte
    summary = {
        "mse_list": mses,
        "rmse_list": rmses,
        "r2_list": r2s,
        "mse_mean": float(np.mean(mses)),
        "mse_std": float(np.std(mses, ddof=1)) if len(mses) > 1 else 0.0,
        "rmse_mean": float(np.mean(rmses)),
        "r2_mean": float(np.mean(r2s)),
        "last_preds": last_preds,
        "last_ytest": last_ytest
    }
    return summary

def save_results_csv(model_name: str, stats: Dict[str, Any], filename: str = RESULTS_CSV):
    out = {
        "model": model_name,
        "mse_mean": stats["mse_mean"],
        "mse_std": stats["mse_std"],
        "rmse_mean": stats["rmse_mean"],
        "r2_mean": stats["r2_mean"]
    }
    df = pd.DataFrame([out])
    header = not os.path.exists(filename)
    df.to_csv(filename, mode='a', header=header, index=False)

def pretty_print(model_name: str, stats: Dict[str, Any], n_show: int = 8):
    print("="*64)
    print(f" Model report: {model_name}")
    print("="*64)
    print(f"MSE (mean ± std): {stats['mse_mean']:.4f} ± {stats['mse_std']:.4f}")
    print(f"RMSE (mean)     : {stats['rmse_mean']:.4f}")
    print(f"R²  (mean)      : {stats['r2_mean']:.4f}")
    print("-"*64)
    if stats.get("last_ytest") is not None:
        actual = np.array(stats["last_ytest"]).flatten()
        pred = np.array(stats["last_preds"]).flatten()
        n = min(n_show, len(actual))
        print(f" First {n} actual vs predicted (from last repeat):")
        for i in range(n):
            print(f"  actual={actual[i]:6.3f}   predicted={pred[i]:6.3f}")
    print("="*64)

