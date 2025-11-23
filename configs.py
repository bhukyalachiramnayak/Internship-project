class Config:
    N_SPLITS = 5
    N_TRIALS = 150
    EARLY_STOPPING = 100
    RANDOM_STATE = 42
    MODEL_PATH = 'optimized_model.pkl'
    TARGET_COL = 'Target_Variable/Total Income' # Keep original name here, it will be standardized internally
    MAX_MAPE = 1000.0
    LOG_TARGET = True
    MIN_TARGET = 1e-6
    DATA_PATH = 'data/train.csv'
    ID_COLS = ['FarmerID', 'CITY', 'Zipcode', 'DISTRICT', 'VILLAGE', 'Location', 'Address type'] # Keep original names here
    USE_ENSEMBLE_SCORE_AS_TARGET = False

    # --- Feature Engineering Specifics ---
    # These are the ORIGINAL column names from your CSV that relate to soil.
    # The preprocessing.py will standardize them.
    SOIL_FEATURES = [
        'K008-Soil type for agriculture (1,2,3,4,5)',
        'K009-Soil fertility (1,2,3,4,5)',
        'K010-Soil pH level (1,2,3,4,5)',
        'Kharif Seasons  Type of soil in 2022',
        'Rabi Seasons Type of soil in 2022',
        'Rabi Seasons Type of soil in 2021',
        'Kharif Seasons Type of soil in 2021',
        'Kharif Seasons Type of soil in 2020',
        'Rabi Seasons Type of soil in 2020'
    ]
    
    # These are the ORIGINAL column names from your CSV for which to create missing indicators.
    CREATE_MISSING_INDICATORS_FOR = [
        'No_of_Active_Loan_In_Bureau',
        'Avg_Disbursement_Amount_Bureau',
        'Non_Agriculture_Income',
        'Total_Land_For_Agriculture',
        'K022-Net Agri area (in Ha)-',
        'Kharif Seasons  Irrigated area in 2022',
        'Kharif Seasons  Cropping density in 2022',
        'Rabi Seasons  Season Irrigated area in 2022',
        'Rabi Seasons Cropping density in 2022',
        'K022-Seasonal Average Rainfall (mm)',
        'R022-Seasonal Average Rainfall (mm)',
        'K021-Seasonal Average Rainfall (mm)',
        'R021-Seasonal Average Rainfall (mm)',
        'R020-Seasonal Average Rainfall (mm)',
        'K012-Total_Cost_of_cultivation',
        'K014-Existing Debt (in INR)-',
        'K020-Market Price of Major Crop (in INR/kg)-',
    ]

    # Feature toggles for expensive features
    ENABLE_PCA_FEATURE = True
    ENABLE_SHAP_FEATURE = False  # SHAP is removed, but keep for future toggling