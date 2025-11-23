import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from configs import Config
from sklearn.decomposition import PCA
import shap
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OrdinalEncoder

# Feature registry: maps features to their required source columns
FEATURE_REGISTRY = {
    'soil_score': ['k008_soil_type_for_agriculture_1_2_3_4_5_', 'k009_soil_fertility_1_2_3_4_5_', 'k010_soil_ph_level_1_2_3_4_5_', 'kharif_seasons_type_of_soil_in_2022', 'rabi_seasons_type_of_soil_in_2022', 'rabi_seasons_type_of_soil_in_2021', 'kharif_seasons_type_of_soil_in_2021', 'kharif_seasons_type_of_soil_in_2020', 'rabi_seasons_type_of_soil_in_2020'],
    'land_productivity': ['total_land_for_agriculture', 'k022_net_agri_area_in_ha_'],
    'profit_margin': ['total_revenue_from_crops_computed', 'total_input_cost_computed'],
    'cost_per_area': ['total_input_cost_computed', 'k022_net_agri_area_in_ha_'],
    'pca_ratio_score': ['expert_ratio_score', 'land_productivity', 'profit_margin', 'cost_per_area', 'profit_per_area', 'cultivation_intensity', 'rainfall_temp_interaction', 'credit_risk_score', 'irrigation_ratio', 'fertilizer_per_area', 'pesticide_per_area', 'livestock_per_family', 'water_access_score'],
    # Add more as needed
}

def _standardize_single_string(s):
    s = pd.Series([s]).str.replace('[^A-Za-z0-9_]+', '_', regex=True).iloc[0]
    s = pd.Series([s]).str.replace('^([0-9])', r'X_\1', regex=True).iloc[0]
    s = s.lower()
    return s

def load_data(file_path):
    print(f"DEBUG: Loading data from {file_path}")
    if file_path.endswith('.xlsx'):
        df = pd.read_excel(file_path, engine='openpyxl')
    elif file_path.endswith('.csv'):
        df = pd.read_csv(file_path)
    else:
        raise ValueError("Unsupported file format. Use .xlsx or .csv")
    print(f"DEBUG: Data loaded. Shape: {df.shape}")
    return df

def standardize_column_names(df):
    print("DEBUG: Standardizing column names.")
    df.columns = df.columns.str.replace('[^A-Za-z0-9_]+', '_', regex=True)
    df.columns = df.columns.str.replace('^([0-9])', r'X_\1', regex=True)
    df.columns = df.columns.str.lower()
    print(f"DEBUG: Columns after standardization (first 5): {df.columns.tolist()[:5]}")
    return df

def get_expert_weights():
    """
    Returns a dictionary of expert weights for each key ratio/domain-specific feature.
    These weights should be set based on domain knowledge and can be tuned later.
    """
    # Example weights (sum to 1.0 for interpretability, but not required)
    return {
        'soil_score': 0.08,
        'land_productivity': 0.10,
        'profit_margin': 0.12,
        'cost_per_area': 0.08,
        'profit_per_area': 0.10,
        'cultivation_intensity': 0.08,
        'rainfall_temp_interaction': 0.07,
        'credit_risk_score': 0.08,
        'irrigation_ratio': 0.08,
        'fertilizer_per_area': 0.07,
        'pesticide_per_area': 0.07,
        'livestock_per_family': 0.07,
        'water_access_score': 0.10
    }

def create_features(df):
    print("DEBUG: Starting feature creation.")
    cfg = Config()

    standardized_soil_features = [
        _standardize_single_string(col) for col in cfg.SOIL_FEATURES
    ]
    print(f"DEBUG: Standardized soil features from config: {standardized_soil_features}")

    soil_features_present = [col for col in standardized_soil_features if col in df.columns]

    # Soil health score (vectorized)
    if soil_features_present and len(soil_features_present) > 0:
        soil_df_subset = df[soil_features_present].astype(str).fillna('')
        soil_keywords = ['alluvial', 'black', 'loam', 'sandy', 'clay', 'silt', 'high', 'medium', 'low', 'neutral', 'acidic', 'alkaline']
        # Create a boolean DataFrame for keyword presence
        keyword_mask = soil_df_subset.apply(lambda col: col.str.lower().apply(lambda x: any(kw in x for kw in soil_keywords)))
        df['soil_score'] = keyword_mask.sum(axis=1) / len(soil_df_subset.columns)
        print(f"DEBUG: 'soil_score' created (vectorized). Missing: {df['soil_score'].isnull().sum()}")
    else:
        df['soil_score'] = 0.0
        print(f"DEBUG: 'soil_score' skipped. Missing source columns: {[col for col in standardized_soil_features if col not in df.columns]}")

    # Land productivity
    if 'total_land_for_agriculture' in df.columns and 'k022_net_agri_area_in_ha_' in df.columns:
        total_land = pd.to_numeric(df['total_land_for_agriculture'], errors='coerce')
        net_agri_area = pd.to_numeric(df['k022_net_agri_area_in_ha_'], errors='coerce')
        df['land_productivity'] = total_land / net_agri_area.replace(0, np.nan)
        print(f"DEBUG: 'land_productivity' created. Missing: {df['land_productivity'].isnull().sum()}")
    else:
        df['land_productivity'] = np.nan
        print("DEBUG: 'land_productivity' skipped. Missing source columns: total_land_for_agriculture or k022_net_agri_area_in_ha_")

    # Ownership encoding
    if 'ownership' in df.columns:
        df['ownership_code'] = df['ownership'].map({'Owned': 2, 'Leased': 1}).fillna(0)
        print(f"DEBUG: 'ownership_code' created. Missing: {df['ownership_code'].isnull().sum()}")
    else:
        df['ownership_code'] = 0
        print("DEBUG: 'ownership_code' skipped. Missing source column: ownership")

    # Financial Ratios - Total Input Cost & Total Revenue from Crops
    if 'k012_total_cost_of_cultivation' in df.columns:
        df['total_input_cost_computed'] = pd.to_numeric(df['k012_total_cost_of_cultivation'], errors='coerce').fillna(0)
    else:
        cost_cols_regex = r'(cost|expenditure)'
        potential_cost_cols = [col for col in df.columns if pd.Series(col).str.contains(cost_cols_regex, regex=True).any()]
        if potential_cost_cols:
            df['total_input_cost_computed'] = df[potential_cost_cols].apply(pd.to_numeric, errors='coerce').sum(axis=1).fillna(0)
        else:
            df['total_input_cost_computed'] = 0.0
    print(f"DEBUG: 'total_input_cost_computed' created. Missing: {df['total_input_cost_computed'].isnull().sum()}")


    if 'k005_total_income_from_agriculture' in df.columns:
        df['total_revenue_from_crops_computed'] = pd.to_numeric(df['k005_total_income_from_agriculture'], errors='coerce').fillna(0)
    else:
        revenue_cols_regex = r'(revenue|income|sale)'
        potential_revenue_cols = [col for col in df.columns if pd.Series(col).str.contains(revenue_cols_regex, regex=True).any()]
        if potential_revenue_cols:
            df['total_revenue_from_crops_computed'] = df[potential_revenue_cols].apply(pd.to_numeric, errors='coerce').sum(axis=1).fillna(0)
        else:
            df['total_revenue_from_crops_computed'] = 0.0
    print(f"DEBUG: 'total_revenue_from_crops_computed' created. Missing: {df['total_revenue_from_crops_computed'].isnull().sum()}")


    if 'total_revenue_from_crops_computed' in df.columns and 'total_input_cost_computed' in df.columns and 'k022_net_agri_area_in_ha_' in df.columns:
        revenue_computed = df['total_revenue_from_crops_computed']
        cost_computed = df['total_input_cost_computed']
        net_agri_area = pd.to_numeric(df['k022_net_agri_area_in_ha_'], errors='coerce')

        df['profit_margin'] = (revenue_computed - cost_computed) / revenue_computed.replace(0, np.nan)
        df['cost_per_area'] = cost_computed / net_agri_area.replace(0, np.nan)
        df['profit_per_area'] = df['profit_margin'] * net_agri_area
        print(f"DEBUG: Financial ratios created. Missing: profit_margin={df['profit_margin'].isnull().sum()}, cost_per_area={df['cost_per_area'].isnull().sum()}")
    else:
        df['profit_margin'] = np.nan
        df['cost_per_area'] = np.nan
        df['profit_per_area'] = np.nan
        print("DEBUG: Financial ratios skipped. Missing source columns or computed columns.")

    # Cultivation Intensity
    if 'k022_net_agri_area_in_ha_' in df.columns and 'total_land_for_agriculture' in df.columns:
        net_agri_area = pd.to_numeric(df['k022_net_agri_area_in_ha_'], errors='coerce')
        total_land = pd.to_numeric(df['total_land_for_agriculture'], errors='coerce')
        df['cultivation_intensity'] = net_agri_area / total_land.replace(0, np.nan)
        print(f"DEBUG: 'cultivation_intensity' created. Missing: {df['cultivation_intensity'].isnull().sum()}")
    else:
        df['cultivation_intensity'] = np.nan
        print("DEBUG: 'cultivation_intensity' skipped. Missing source columns: k022_net_agri_area_in_ha_ or total_land_for_agriculture")

    # Categorical Interactions (Major Crop & District)
    if 'k004_major_crop_grown_e_g_rice_wheat_maize_etc_' in df.columns and 'district' in df.columns:
        df['major_crop_district'] = df['k004_major_crop_grown_e_g_rice_wheat_maize_etc_'].astype(str) + '_' + df['district'].astype(str)
        print(f"DEBUG: 'major_crop_district' created. Missing: {df['major_crop_district'].isnull().sum()}")
    else:
        df['major_crop_district'] = 'unknown_major_crop_district'
        print("DEBUG: 'major_crop_district' skipped. Missing source columns: k004_major_crop_grown_e_g_rice_wheat_maize_etc_ or district")

    # Socio-Economic Status (Education & Family Size)
    if 'k003_education_level_' in df.columns and 'k002_family_size_' in df.columns:
        education_map = {
            'no education': 0, 'primary': 1, 'secondary': 2,
            'higher secondary': 3, 'graduation': 4, 'post graduation': 5
        }
        df['education_numeric'] = df['k003_education_level_'].astype(str).str.lower().map(education_map).fillna(0)
        print(f"DEBUG: 'education_numeric' created. Missing: {df['education_numeric'].isnull().sum()}")
    else:
        df['education_numeric'] = 0
        print("DEBUG: 'education_numeric' skipped. Missing source columns: k003_education_level_ or k002_family_size_")

    # Weather-related features (Avg Rainfall & Avg Temperature)
    if 'k022_seasonal_average_rainfall_mm_' in df.columns and 'k022_ambient_temperature_min_max_' in df.columns:
        rainfall = pd.to_numeric(df['k022_seasonal_average_rainfall_mm_'], errors='coerce')
        temperature = pd.to_numeric(df['k022_ambient_temperature_min_max_'], errors='coerce')
        df['rainfall_temp_interaction'] = rainfall * temperature
        print(f"DEBUG: 'rainfall_temp_interaction' created. Missing: {df['rainfall_temp_interaction'].isnull().sum()}")
    else:
        df['rainfall_temp_interaction'] = np.nan
        print("DEBUG: 'rainfall_temp_interaction' skipped. Missing source columns: k022_seasonal_average_rainfall_mm_ or k022_ambient_temperature_min_max_")

    # Credit History features (Num Previous Loans & Default Rate)
    if 'no_of_active_loan_in_bureau' in df.columns:
        num_loans = pd.to_numeric(df['no_of_active_loan_in_bureau'], errors='coerce')
        # Ensure default_rate_previous_loans is treated as a Series, even if it's not present
        default_rate_col = df.get('default_rate_previous_loans')
        if default_rate_col is None: # If column not found, create a Series of zeros
            default_rate_proxy = pd.Series(0.0, index=df.index)
        else:
            default_rate_proxy = pd.to_numeric(default_rate_col, errors='coerce')
        
        df['credit_risk_score'] = num_loans * (1 - default_rate_proxy.fillna(0)) # .fillna(0) on the Series
        print(f"DEBUG: 'credit_risk_score' created. Missing: {df['credit_risk_score'].isnull().sum()}")
    else:
        df['credit_risk_score'] = np.nan
        print("DEBUG: 'credit_risk_score' skipped. Missing source column: no_of_active_loan_in_bureau")

    # Irrigation Ratio
    if 'kharif_seasons_irrigated_area_in_2022' in df.columns and 'k022_net_agri_area_in_ha_' in df.columns:
        irrigated_area = pd.to_numeric(df['kharif_seasons_irrigated_area_in_2022'], errors='coerce')
        net_agri_area = pd.to_numeric(df['k022_net_agri_area_in_ha_'], errors='coerce')
        df['irrigation_ratio'] = irrigated_area / net_agri_area.replace(0, np.nan)
        print(f"DEBUG: 'irrigation_ratio' created. Missing: {df['irrigation_ratio'].isnull().sum()}")
    else:
        df['irrigation_ratio'] = np.nan
        print("DEBUG: 'irrigation_ratio' skipped. Missing source columns: kharif_seasons_irrigated_area_in_2022 or k022_net_agri_area_in_ha_")

    # Fertilizer & Pesticide per Area
    if 'k018_fertilizer_usage_in_kg_' in df.columns and 'k022_net_agri_area_in_ha_' in df.columns:
        fertilizer_usage = pd.to_numeric(df['k018_fertilizer_usage_in_kg_'], errors='coerce')
        net_agri_area = pd.to_numeric(df['k022_net_agri_area_in_ha_'], errors='coerce')
        df['fertilizer_per_area'] = fertilizer_usage / net_agri_area.replace(0, np.nan)
        print(f"DEBUG: 'fertilizer_per_area' created. Missing: {df['fertilizer_per_area'].isnull().sum()}")
    else:
        df['fertilizer_per_area'] = np.nan
        print("DEBUG: 'fertilizer_per_area' skipped. Missing source columns: k018_fertilizer_usage_in_kg_ or k022_net_agri_area_in_ha_")

    if 'k019_pesticide_usage_in_liters_' in df.columns and 'k022_net_agri_area_in_ha_' in df.columns:
        pesticide_usage = pd.to_numeric(df['k019_pesticide_usage_in_liters_'], errors='coerce')
        net_agri_area = pd.to_numeric(df['k022_net_agri_area_in_ha_'], errors='coerce')
        df['pesticide_per_area'] = pesticide_usage / net_agri_area.replace(0, np.nan)
        print(f"DEBUG: 'pesticide_per_area' created. Missing: {df['pesticide_per_area'].isnull().sum()}")
    else:
        df['pesticide_per_area'] = np.nan
        print("DEBUG: 'pesticide_per_area' skipped. Missing source columns: k019_pesticide_usage_in_liters_ or k022_net_agri_area_in_ha_")

    # Livestock per Family
    if 'k016_number_of_livestock_animals_' in df.columns and 'k002_family_size_' in df.columns:
        num_livestock = pd.to_numeric(df['k016_number_of_livestock_animals_'], errors='coerce')
        family_size = pd.to_numeric(df['k002_family_size_'], errors='coerce')
        df['livestock_per_family'] = num_livestock / family_size.replace(0, np.nan)
        print(f"DEBUG: 'livestock_per_family' created. Missing: {df['livestock_per_family'].isnull().sum()}")
    else:
        df['livestock_per_family'] = np.nan
        print("DEBUG: 'livestock_per_family' skipped. Missing source columns: k016_number_of_livestock_animals_ or k002_family_size_")

    # Water Access Score (Inverse of proximity)
    if 'k011_proximity_to_water_source_in_km_' in df.columns:
        proximity = pd.to_numeric(df['k011_proximity_to_water_source_in_km_'], errors='coerce')
        df['water_access_score'] = 1 / proximity.replace(0, np.nan)
        print(f"DEBUG: 'water_access_score' created. Missing: {df['water_access_score'].isnull().sum()}")
    else:
        df['water_access_score'] = np.nan
        print("DEBUG: 'water_access_score' skipped. Missing source column: k011_proximity_to_water_source_in_km_")

    # Missing Value Indicators
    for col_name in cfg.CREATE_MISSING_INDICATORS_FOR:
        standardized_col_name = _standardize_single_string(col_name)
        if standardized_col_name in df.columns:
            df[f'{standardized_col_name}_is_missing'] = df[standardized_col_name].isnull().astype(int)
            print(f"DEBUG: Missing indicator '{standardized_col_name}_is_missing' created.")
        else:
            print(f"DEBUG: Skipping missing indicator for '{standardized_col_name}' as column not found.")

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    print(f"DEBUG: Replaced inf/-inf with NaN. Total NaNs: {df.isnull().sum().sum()}")

    # --- Expert-Weighted Ratio Calculation ---
    expert_weights = get_expert_weights()
    expert_score = np.zeros(len(df))
    print(f"DEBUG: Calculating expert-weighted score using features: {list(expert_weights.keys())}")
    for feat, weight in expert_weights.items():
        if feat in df.columns:
            feat_values = pd.to_numeric(df[feat], errors='coerce').fillna(0)
            expert_score += weight * feat_values
            print(f"DEBUG: Feature '{feat}' used in expert score. Weight: {weight}. NaNs: {df[feat].isnull().sum()}")
        else:
            print(f"WARNING: Feature '{feat}' not found in DataFrame for expert score. Filling with 0.")
    df['expert_ratio_score'] = expert_score
    print(f"DEBUG: 'expert_ratio_score' created. Min: {df['expert_ratio_score'].min()}, Max: {df['expert_ratio_score'].max()}, NaNs: {df['expert_ratio_score'].isnull().sum()}")

    # --- PCA-Derived Ratio Calculation ---
    if hasattr(cfg, 'ENABLE_PCA_FEATURE') and cfg.ENABLE_PCA_FEATURE:
        pca_features = list(expert_weights.keys())
        pca_input = df[pca_features].apply(pd.to_numeric, errors='coerce').fillna(0)
        try:
            pca = PCA(n_components=1)
            pca_score = pca.fit_transform(pca_input)
            df['pca_ratio_score'] = pca_score[:, 0]
            print(f"DEBUG: 'pca_ratio_score' created. Explained variance ratio: {pca.explained_variance_ratio_[0]:.4f}")
        except Exception as e:
            df['pca_ratio_score'] = 0.0
            print(f"ERROR: PCA ratio score calculation failed: {e}")
    else:
        df['pca_ratio_score'] = 0.0
        print("DEBUG: PCA feature creation skipped by config.")

    # --- SHAP-Based Importance Calculation ---
    # REMOVED: SHAP-based feature creation due to data leakage risk
    # --- Ensemble Integration ---
    try:
        alpha, beta, gamma = 0.4, 0.3, 0.3
        for col in ['expert_ratio_score', 'pca_ratio_score', 'shap_ratio_score']:
            if col not in df.columns:
                print(f"WARNING: '{col}' missing for ensemble score. Filling with 0.")
                df[col] = 0.0
        # Remove 'shap_ratio_score' from ensemble calculation
        df['final_ratio_ensemble_score'] = (
            alpha * df['expert_ratio_score'] +
            beta * df['pca_ratio_score']
            # gamma * df['shap_ratio_score']  # Removed
        )
        print(f"DEBUG: 'final_ratio_ensemble_score' created. Min: {df['final_ratio_ensemble_score'].min()}, Max: {df['final_ratio_ensemble_score'].max()}, NaNs: {df['final_ratio_ensemble_score'].isnull().sum()}")
    except Exception as e:
        df['final_ratio_ensemble_score'] = 0.0
        print(f"ERROR: Ensemble score calculation failed: {e}")

    return df

# Custom error classes
class PreprocessingError(Exception): pass
class ConfigValidationError(Exception): pass

def prepare_data_for_training(file_path):
    cfg = Config()
    # Config parameter validation
    if not isinstance(cfg.LOG_TARGET, bool):
        raise ConfigValidationError('LOG_TARGET must be a boolean')
    if not isinstance(cfg.USE_ENSEMBLE_SCORE_AS_TARGET, bool):
        raise ConfigValidationError('USE_ENSEMBLE_SCORE_AS_TARGET must be a boolean')
    if not isinstance(cfg.ENABLE_PCA_FEATURE, bool):
        raise ConfigValidationError('ENABLE_PCA_FEATURE must be a boolean')

    print(f"DEBUG: Starting prepare_data_for_training for {file_path}")

    df = load_data(file_path)
    df = standardize_column_names(df)

    cfg.TARGET_COL_STANDARDIZED = _standardize_single_string(cfg.TARGET_COL)
    print(f"DEBUG: Standardized target column name: '{cfg.TARGET_COL_STANDARDIZED}'")

    if cfg.TARGET_COL_STANDARDIZED not in df.columns:
        raise PreprocessingError(f"Target column '{cfg.TARGET_COL_STANDARDIZED}' not found in the dataset after standardization. Available columns: {df.columns.tolist()}")

    print(f"DEBUG: Target column '{cfg.TARGET_COL_STANDARDIZED}' found.")
    print(f"DEBUG: Initial target column NaNs: {df[cfg.TARGET_COL_STANDARDIZED].isnull().sum()}")
    print(f"DEBUG: Initial target column min value: {df[cfg.TARGET_COL_STANDARDIZED].min()}")
    
    df = create_features(df)
    print(f"DEBUG: After create_features. DataFrame shape: {df.shape}")

    # --- Use ensemble score as target if specified ---
    if hasattr(cfg, 'USE_ENSEMBLE_SCORE_AS_TARGET') and cfg.USE_ENSEMBLE_SCORE_AS_TARGET:
        if 'final_ratio_ensemble_score' not in df.columns:
            raise PreprocessingError("'final_ratio_ensemble_score' not found in DataFrame after feature creation.")
        target_col = 'final_ratio_ensemble_score'
        print("DEBUG: Using 'final_ratio_ensemble_score' as the target for training.")
    else:
        target_col = cfg.TARGET_COL_STANDARDIZED

    df[target_col] = pd.to_numeric(df[target_col], errors='coerce')
    print(f"DEBUG: Target column NaNs after to_numeric: {df[target_col].isnull().sum()}")
    
    initial_rows = df.shape[0]
    df = df.dropna(subset=[target_col])
    print(f"DEBUG: Rows after dropping NaN target: {df.shape[0]} (dropped {initial_rows - df.shape[0]} rows)")
    
    initial_rows = df.shape[0]
    df = df[df[target_col] >= 0]
    print(f"DEBUG: Rows after filtering non-negative target: {df.shape[0]} (dropped {initial_rows - df.shape[0]} rows)")

    if df.empty:
        raise PreprocessingError("DataFrame is empty after target cleaning. No valid samples for training.")

    if cfg.LOG_TARGET and not (hasattr(cfg, 'USE_ENSEMBLE_SCORE_AS_TARGET') and cfg.USE_ENSEMBLE_SCORE_AS_TARGET):
        df[target_col] = np.log1p(df[target_col])
        print(f"DEBUG: Target column log-transformed. Min value: {df[target_col].min()}")

    y = df[target_col]
    
    standardized_id_cols = [_standardize_single_string(col) for col in cfg.ID_COLS]
    print(f"DEBUG: Standardized ID columns: {standardized_id_cols}")

    X = df.drop(columns=[target_col] + standardized_id_cols, errors='ignore')
    print(f"DEBUG: X shape after dropping target/ID: {X.shape}")

    initial_cols = X.shape[1]
    X = X.dropna(axis=1, how='all')
    print(f"DEBUG: X shape after dropping all-NaN columns: {X.shape} (dropped {initial_cols - X.shape[1]} columns)")

    if X.empty:
        raise PreprocessingError("Feature DataFrame (X) is empty after column cleaning. No valid features for training.")

    num_cols = X.select_dtypes(include=np.number).columns.tolist()
    cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

    print(f"DEBUG: Identified {len(num_cols)} numerical columns and {len(cat_cols)} categorical columns.")
    print(f"DEBUG: First 5 numerical cols: {num_cols[:5]}")
    print(f"DEBUG: First 5 categorical cols: {cat_cols[:5]}")

    initial_cat_count = len(cat_cols)
    cat_cols = [col for col in cat_cols if not X[col].isnull().all() and len(X[col].unique()) < 500]
    print(f"DEBUG: Filtered categorical columns. Remaining: {len(cat_cols)} (filtered {initial_cat_count - len(cat_cols)} high-cardinality/all-NaN cat cols)")

    if not num_cols and not cat_cols:
        raise PreprocessingError("No valid numerical or categorical features remaining after preprocessing.")

    # Impute and encode categoricals before returning X
    if cat_cols:
        cat_imputer = SimpleImputer(strategy='constant', fill_value='missing')
        X_cat_imputed = cat_imputer.fit_transform(X[cat_cols])
        encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1, dtype=np.int32)
        X_cat_encoded = encoder.fit_transform(X_cat_imputed)
        # Replace original categorical columns with encoded values
        for i, col in enumerate(cat_cols):
            X[col] = X_cat_encoded[:, i]
        print(f"DEBUG: Categorical columns pre-encoded. Shape: {X[cat_cols].shape}")

    # Drop any remaining non-numeric columns
    non_numeric_cols = X.select_dtypes(include=['object', 'string']).columns.tolist()
    if non_numeric_cols:
        print(f"WARNING: Dropping non-numeric columns: {non_numeric_cols}")
        X = X.drop(columns=non_numeric_cols)

    print("DEBUG: prepare_data_for_training completed successfully.")
    return X, y, cat_cols, num_cols