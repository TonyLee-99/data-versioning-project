"""
train.py — Random Forest training.
"""
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from src.config import SEED, TEST_SIZE, N_ESTIMATORS


def split_data(X, y, test_size: float = TEST_SIZE, seed: int = SEED):
    """Fixed 80/20 train/test split."""
    return train_test_split(X, y, test_size=test_size, random_state=seed)


def train_rf(X_train, y_train, n_estimators: int = N_ESTIMATORS, seed: int = SEED):
    """Fit a Random Forest Regressor and return the trained model."""
    print(f"Training RandomForestRegressor (n_estimators={n_estimators}) ...")
    model = RandomForestRegressor(n_estimators=n_estimators, random_state=seed, n_jobs=-1)
    model.fit(X_train, y_train)
    print("  Done.")
    return model
