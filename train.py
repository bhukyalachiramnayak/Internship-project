import os
import gc
import joblib
import optuna
import numpy as np
import pandas as pd
import psutil
import lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.preprocessing import OrdinalEncoder
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor
from configs import Config
from preprocessing import prepare_data_for_training


def print_memory(label):
    mem = psutil.Process(os.getpid()).memory_info().rss / 1024 ** 2
    print(f"[Memory] {label}: {mem:.2f} MB")

def safe_mape(y_true, y_pred):
    # Inverse transform if the target was log-transformed
    if Config.LOG_TARGET:
        y_true_original_scale = np.expm1(y_true)
        y_pred_original_scale = np.expm1(y_pred)
    else:
        y_true_original_scale = y_true
        y_pred_original_scale = y_pred

    # Create a mask for non-zero (or above a very small threshold) actual values
    # We use a threshold (Config.MIN_TARGET) to avoid division by values extremely close to zero
    non_zero_mask = y_true_original_scale > Config.MIN_TARGET

    # If there are no non-zero actuals, MAPE is undefined or indicates a severe problem
    if np.sum(non_zero_mask) == 0:
        return Config.MAX_MAPE # Return max possible MAPE if all true values are zero/near-zero

    # Filter y_true and y_pred to only include points where y_true is not zero
    y_true_filtered = y_true_original_scale[non_zero_mask]
    y_pred_filtered = y_pred_original_scale[non_zero_mask]

    # Calculate percentage errors, ignoring division by zero warnings for robustness
    with np.errstate(divide='ignore', invalid='ignore'):
        errors = np.abs((y_true_filtered - y_pred_filtered) / y_true_filtered)
    
    # Calculate the mean, ignoring any NaNs that might still arise (e.g., if y_true_filtered itself had NaNs)
    mape_score = np.nanmean(errors) * 100
    
    # If the result is NaN (e.g., if errors array became empty), return MAX_MAPE
    if np.isnan(mape_score):
        return Config.MAX_MAPE

    return mape_score


def objective(trial, X, y, cat_cols, num_cols):
    try:
        print(f"\n--- Trial {trial.number}: Starting data preparation ---")
        # X, y, cat_cols, num_cols = prepare_data_for_training(Config.DATA_PATH) # This line is removed
        print_memory("After data loading & initial preprocessing")
        print(f"DEBUG: X shape: {X.shape}, y shape: {y.shape}")
        print(f"DEBUG: Number of numerical features: {len(num_cols)}, categorical features: {len(cat_cols)}")

        params = {
            'n_estimators': trial.suggest_int('n_estimators', 500, 2000),
            'max_depth': trial.suggest_int('max_depth', 4, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.1, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 0.95, step=0.05),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0, step=0.05),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-5, 1.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-5, 1.0, log=True),
            'random_state': Config.RANDOM_STATE,
            'n_jobs': -1,
            'model_type': trial.suggest_categorical('model_type', ['xgb', 'lgbm'])
        }
        print(f"DEBUG: Trial parameters: {params}")

        kf = KFold(n_splits=Config.N_SPLITS, shuffle=True, random_state=Config.RANDOM_STATE)
        fold_scores = []

        for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
            print(f"--- Trial {trial.number} Fold {fold}: Starting fold processing ---")
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            print(f"DEBUG: Fold {fold} train shape: {X_train.shape}, val shape: {X_val.shape}")

            # All columns are now numeric (categoricals pre-encoded)
            imputer = SimpleImputer(strategy='constant', fill_value=-1)
            X_train_imputed = imputer.fit_transform(X_train)
            X_val_imputed = imputer.transform(X_val)

            X_train_processed = X_train_imputed.astype(np.float32)
            X_val_processed = X_val_imputed.astype(np.float32)

            print(f"DEBUG: Fold {fold} Final processed train shape: {X_train_processed.shape}, val shape: {X_val_processed.shape}")
            print(f"DEBUG: Fold {fold} X_train_processed total NaNs: {np.sum(np.isnan(X_train_processed))}")
            print(f"DEBUG: Fold {fold} X_val_processed total NaNs: {np.sum(np.isnan(X_val_processed))}")


            if X_train_processed.shape[0] == 0 or X_train_processed.shape[1] == 0:
                raise ValueError(f"Fold {fold} training data is empty or has no features after preprocessing.")
            if X_val_processed.shape[0] == 0 or X_val_processed.shape[1] == 0:
                raise ValueError(f"Fold {fold} validation data is empty or has no features after preprocessing.")

            print(f"DEBUG: Fold {fold} y_train stats (min, max, mean, std): {y_train.min()}, {y_train.max()}, {y_train.mean()}, {y_train.std()}")
            print(f"DEBUG: Fold {fold} y_val stats (min, max, mean, std): {y_val.min()}, {y_val.max()}, {y_val.mean()}, {y_val.std()}")


            # --- Model Training ---
            model_type = params['model_type']
            model_params = {k:v for k,v in params.items() if k != 'model_type'}

            if model_type == 'xgb':
                model = XGBRegressor(
                    tree_method='hist',
                    enable_categorical=False,
                    verbosity=0,
                    **model_params
                )
                fit_params = {
                    'eval_set': [(X_val_processed, y_val)],
                    'early_stopping_rounds': Config.EARLY_STOPPING,
                    'verbose': False
                }
            else: # LightGBM
                cat_feature_indices = list(range(X_train_num.shape[1], X_train_num.shape[1] + X_train_cat_encoded.shape[1]))
                model = lgb.LGBMRegressor(
                    categorical_feature=cat_feature_indices if cat_feature_indices else 'auto',
                    **model_params
                )
                fit_params = {
                    'eval_set': [(X_val_processed, y_val)],
                    'callbacks': [lgb.early_stopping(Config.EARLY_STOPPING)],
                    'verbose': -1
                }
            print(f"DEBUG: Fold {fold} Fitting {model_type} model.")
            model.fit(X_train_processed, y_train, **fit_params)
            print(f"DEBUG: Fold {fold} Making predictions.")
            y_pred = model.predict(X_val_processed)
            print(f"DEBUG: Fold {fold} y_pred stats (min, max, mean, std): {np.min(y_pred)}, {np.max(y_pred)}, {np.mean(y_pred)}, {np.std(y_pred)}")
            print(f"DEBUG: Fold {fold} y_pred first 5 values: {y_pred[:5]}")
            print(f"DEBUG: Fold {fold} y_val first 5 values: {y_val.values[:5]}")


            score = safe_mape(y_val.values, y_pred)

            score = np.clip(score, 0.01, Config.MAX_MAPE)
            
            trial.report(score, fold)
            fold_scores.append(score)
            print(f"Trial {trial.number} Fold {fold} | MAPE: {score:.4f}%")

            del model, X_train, X_val, y_train, y_val, X_train_processed, X_val_processed
            gc.collect()

        valid_scores = [s for s in fold_scores if s < Config.MAX_MAPE]
        return np.mean(valid_scores) if valid_scores else Config.MAX_MAPE

    except Exception as e:
        print(f"ERROR: Trial {trial.number} failed with exception: {type(e).__name__}: {str(e)[:500]}") # Print first 500 chars of error
        return Config.MAX_MAPE


if __name__ == '__main__':
    print_memory("Initial")

    from xgboost import __version__ as xgb_ver
    from lightgbm import __version__ as lgb_ver
    print(f"XGBoost version: {xgb_ver}")
    print(f"LightGBM version: {lgb_ver}")

    os.makedirs('data', exist_ok=True)
    if not os.path.exists(Config.DATA_PATH):
        raise FileNotFoundError(f"Training data not found at {Config.DATA_PATH}. Please place train.csv there.")

    # Preprocess data ONCE before Optuna loop
    X, y, cat_cols, num_cols = prepare_data_for_training(Config.DATA_PATH)
    print_memory("After data loading & initial preprocessing")
    print(f"DEBUG: X shape: {X.shape}, y shape: {y.shape}")
    print(f"DEBUG: Number of numerical features: {len(num_cols)}, categorical features: {len(cat_cols)}")

    study = optuna.create_study(
        direction='minimize',
        sampler=optuna.samplers.TPESampler(seed=Config.RANDOM_STATE),
        pruner=optuna.pruners.HyperbandPruner()
    )

    # Use lambda to pass preprocessed data to objective
    study.optimize(lambda trial: objective(trial, X, y, cat_cols, num_cols),
                   n_trials=Config.N_TRIALS,
                   timeout=21600,
                   callbacks=[lambda study, trial: gc.collect()],
                   show_progress_bar=True)

    print("\n--- Retraining best model on full dataset and saving preprocessors ---")
    best_params = study.best_params
    final_model_type = best_params.pop("model_type")

    # Ensure these variables are defined
    X_full, y_full, cat_cols_full, num_cols_full = prepare_data_for_training(Config.DATA_PATH)

    # Use a single numeric imputer for all columns
    final_imputer = SimpleImputer(strategy='constant', fill_value=-1)
    X_full_imputed = final_imputer.fit_transform(X_full)

    processed_full_features = []
    if X_full_imputed.size > 0: processed_full_features.append(X_full_imputed.astype(np.float32).reshape(X_full.shape[0], -1))
    X_full_processed = np.hstack(processed_full_features) if processed_full_features else np.array([])

    if final_model_type == 'xgb':
        final_model = XGBRegressor(
            tree_method='hist', enable_categorical=False, verbosity=0, n_jobs=-1,
            random_state=Config.RANDOM_STATE, **best_params
        )
    else:
        cat_feature_indices_final = list(range(X_full_imputed.shape[1])) # All columns are now numeric
        final_model = lgb.LGBMRegressor(
            categorical_feature=cat_feature_indices_final if cat_feature_indices_final else 'auto',
            n_jobs=-1, random_state=Config.RANDOM_STATE, **best_params
        )

    final_model.fit(X_full_processed, y_full)

    joblib.dump({
        'model': final_model,
        'num_imputer': final_imputer,
        'num_cols': num_cols_full,
        'cat_cols': cat_cols_full,
        'log_target': Config.LOG_TARGET,
        'min_target': Config.MIN_TARGET
    }, Config.MODEL_PATH)

    print(f"Best MAPE: {study.best_value:.4f}%")
    print(f"Best parameters: {study.best_params}")
    print(f"Model and preprocessors saved to {Config.MODEL_PATH}")
    print_memory("Final")
    gc.collect()