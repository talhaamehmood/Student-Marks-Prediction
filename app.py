import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.utils import resample


file_path = "marks_dataset.xlsx"  
xls = pd.ExcelFile(file_path)



dfs = {}  

for sheet in xls.sheet_names:
    dfs[sheet] = pd.read_excel(file_path, sheet_name=sheet)

def clean_sheet(df):
    
    df = df.copy()

    # STEP 1 — Remove top 3 metadata rows
    df = df.iloc[3:].reset_index(drop=True)

    # STEP 2 — Fix Student ID
    first_col = df.columns[0]
    df.rename(columns={first_col: 'Student_ID'}, inplace=True)
    df['Student_ID'] = pd.to_numeric(df['Student_ID'], errors='coerce')
    df = df[df['Student_ID'].notna()].reset_index(drop=True)

    # STEP 3 — Merge Final parts ONLY IF no Final column exists
    if 'Final' not in df.columns:
        final_parts = [c for c in df.columns if c.startswith("Final:")]
        if len(final_parts) > 0:
            df['Final'] = df[final_parts].sum(axis=1)
            df.drop(columns=final_parts, inplace=True)

    # STEP 4 — Merge S-I (Midterm I)
    if 'S-I' not in df.columns:
        si_parts = [c for c in df.columns if c.startswith("S-I:")]
        if len(si_parts) > 0:
            df['S-I'] = df[si_parts].sum(axis=1)
            df.drop(columns=si_parts, inplace=True)

    # STEP 5 — Merge S-II (Midterm II)
    if 'S-II' not in df.columns:
        sii_parts = [c for c in df.columns if c.startswith("S-II:")]
        if len(sii_parts) > 0:
            df['S-II'] = df[sii_parts].sum(axis=1)
            df.drop(columns=sii_parts, inplace=True)

    # STEP 6 — Drop fully empty columns
    df = df.dropna(axis=1, how='all')

    return df

cleaned_dfs = []

for name, sheet in dfs.items():
    cleaned = clean_sheet(sheet)
    cleaned['Sheet'] = name   # optional for debugging
    cleaned_dfs.append(cleaned)

# Merge all
combined = pd.concat(cleaned_dfs, ignore_index=True)


def analyze_correlations(combined, target):
  
    if target == 'S-I':
        # Only use features before S-I
        valid_features = [c for c in combined.columns 
                         if (c.startswith('Qz') or c.startswith('As')) 
                         and c not in ['S-I', 'S-II', 'Final', 'Student_ID', 'Sheet']]
    elif target == 'S-II':
        # Use S-I and features before S-II
        valid_features = ['S-I'] + [c for c in combined.columns 
                                    if (c.startswith('Qz') or c.startswith('As')) 
                                    and c not in ['S-I', 'S-II', 'Final', 'Student_ID', 'Sheet']]
    elif target == 'Final':
        # Use S-I, S-II, and all other features
        valid_features = ['S-I', 'S-II'] + [c for c in combined.columns 
                                             if (c.startswith('Qz') or c.startswith('As') or c.startswith('Proj')) 
                                             and c not in ['S-I', 'S-II', 'Final', 'Student_ID', 'Sheet']]
        
         # Filter data
    df = combined[combined[target].notna()].copy()
    valid_features = [c for c in valid_features if c in df.columns]
    
    # Calculate correlations
    correlations = {}
    for feat in valid_features:
        if df[feat].notna().sum() > 0:  # Check if feature has data
            corr = df[feat].corr(df[target])
            if not pd.isna(corr):
                correlations[feat] = abs(corr)
    
    # Sort by correlation
    sorted_corr = sorted(correlations.items(), key=lambda x: x[1], reverse=True)
    
    

    
    best_feature = sorted_corr[0][0] if sorted_corr else valid_features[0]
    
    return best_feature, valid_features

def prepare_data_for_rq(combined, target, model_type='multiple'):
   
    
    # Remove rows where target is missing
    df = combined[combined[target].notna()].copy()
    
    if target == 'S-I':
        # For Midterm I: Use only Quizzes and Assignments
        feature_cols = [c for c in df.columns 
                       if (c.startswith('Qz') or c.startswith('As')) 
                       and c not in ['S-I', 'S-II', 'Final', 'Student_ID', 'Sheet']]
        
    elif target == 'S-II':
        # For Midterm II: Use S-I, Quizzes, and Assignments
        feature_cols = ['S-I'] + [c for c in df.columns 
                                  if (c.startswith('Qz') or c.startswith('As')) 
                                  and c not in ['S-II', 'Final', 'Student_ID', 'Sheet']]
        
    elif target == 'Final':
        # For Final: Use S-I, S-II, Quizzes, Assignments, and Projects
        feature_cols = ['S-I', 'S-II'] + [c for c in df.columns 
                                          if (c.startswith('Qz') or c.startswith('As') or c.startswith('Proj')) 
                                          and c not in ['Final', 'Student_ID', 'Sheet']]
    
    # Ensure all feature columns exist
    feature_cols = [c for c in feature_cols if c in df.columns]
    
    if model_type == 'simple':
        # For simple regression, find best correlated feature
        best_feature, _ = analyze_correlations(df, target)
        X = df[[best_feature]].copy()
        feature_name = best_feature
    else:
        # For multiple regression, use all valid features
        X = df[feature_cols].copy()
        feature_name = None
    
    y = df[target].copy()
    
    # Handle any remaining NaN in features (fill with 0)
    X = X.fillna(0)
    
    return X, y, feature_name

def bootstrap_mae(model, X_train, y_train, n_iterations=500):
 
    mae_scores = []
    
    for i in range(n_iterations):
        # Resample with replacement
        X_boot, y_boot = resample(X_train, y_train, random_state=i)
        
        # Predict on bootstrap sample
        y_pred = model.predict(X_boot)
        
        # Calculate MAE
        mae = mean_absolute_error(y_boot, y_pred)
        mae_scores.append(mae)
    
    # Calculate 95% confidence interval
    ci_lower = np.percentile(mae_scores, 2.5)
    ci_upper = np.percentile(mae_scores, 97.5)
    
    return mae_scores, ci_lower, ci_upper

def train_and_evaluate_models(combined, target_name, test_size=0.2, random_state=42,disable_print=False):


    
    
    results = []
    models_dict = {}
    
    # ========== MODEL 1: Simple Linear Regression ==========
    X_simple, y_simple, best_feature = prepare_data_for_rq(combined, target_name, model_type='simple')
    
    # Split data
    X_train_simple, X_test_simple, y_train_simple, y_test_simple = train_test_split(
        X_simple, y_simple, test_size=test_size, random_state=random_state
    )
    
  
    lr_simple = LinearRegression()
    lr_simple.fit(X_train_simple, y_train_simple)
    
    # Predictions
    y_train_pred_simple = lr_simple.predict(X_train_simple)
    y_test_pred_simple = lr_simple.predict(X_test_simple)
    
    # Metrics
    train_mae_simple = mean_absolute_error(y_train_simple, y_train_pred_simple)
    test_mae_simple = mean_absolute_error(y_test_simple, y_test_pred_simple)
    train_rmse_simple = np.sqrt(mean_squared_error(y_train_simple, y_train_pred_simple))
    test_rmse_simple = np.sqrt(mean_squared_error(y_test_simple, y_test_pred_simple))
    train_r2_simple = r2_score(y_train_simple, y_train_pred_simple)
    test_r2_simple = r2_score(y_test_simple, y_test_pred_simple)
    
    # Bootstrapping
    mae_boot_simple, ci_lower_simple, ci_upper_simple = bootstrap_mae(
        lr_simple, X_train_simple, y_train_simple, n_iterations=500
    )
    
    results.append({
        'Model': f'Simple Linear ({best_feature})',
        'Train MAE': train_mae_simple,
        'Test MAE': test_mae_simple,
        'Train RMSE': train_rmse_simple,
        'Test RMSE': test_rmse_simple,
        'Train R²': train_r2_simple,
        'Test R²': test_r2_simple,
        'Bootstrap CI Lower': ci_lower_simple,
        'Bootstrap CI Upper': ci_upper_simple
    })
    
    models_dict['Simple'] = {
        'model': lr_simple, 
        'X_train': X_train_simple, 
        'X_test': X_test_simple,
        'y_train': y_train_simple,
        'y_test': y_test_simple,
        'feature': best_feature
    }
    
    # ========== MODEL 2: Multiple Linear Regression ==========
    X_multiple, y_multiple, _ = prepare_data_for_rq(combined, target_name, model_type='multiple')
    
    # Split data
    X_train_mult, X_test_mult, y_train_mult, y_test_mult = train_test_split(
        X_multiple, y_multiple, test_size=test_size, random_state=random_state
    )
    
    
    
    lr_multiple = LinearRegression()
    lr_multiple.fit(X_train_mult, y_train_mult)
    
    # Predictions
    y_train_pred_mult = lr_multiple.predict(X_train_mult)
    y_test_pred_mult = lr_multiple.predict(X_test_mult)
    
    # Metrics
    train_mae_mult = mean_absolute_error(y_train_mult, y_train_pred_mult)
    test_mae_mult = mean_absolute_error(y_test_mult, y_test_pred_mult)
    train_rmse_mult = np.sqrt(mean_squared_error(y_train_mult, y_train_pred_mult))
    test_rmse_mult = np.sqrt(mean_squared_error(y_test_mult, y_test_pred_mult))
    train_r2_mult = r2_score(y_train_mult, y_train_pred_mult)
    test_r2_mult = r2_score(y_test_mult, y_test_pred_mult)
    
    # Bootstrapping
    mae_boot_mult, ci_lower_mult, ci_upper_mult = bootstrap_mae(
        lr_multiple, X_train_mult, y_train_mult, n_iterations=500
    )
    
    results.append({
        'Model': 'Multiple Linear Regression',
        'Train MAE': train_mae_mult,
        'Test MAE': test_mae_mult,
        'Train RMSE': train_rmse_mult,
        'Test RMSE': test_rmse_mult,
        'Train R²': train_r2_mult,
        'Test R²': test_r2_mult,
        'Bootstrap CI Lower': ci_lower_mult,
        'Bootstrap CI Upper': ci_upper_mult
    })
    
    models_dict['Multiple'] = {
        'model': lr_multiple,
        'X_train': X_train_mult,
        'X_test': X_test_mult,
        'y_train': y_train_mult,
        'y_test': y_test_mult
    }
    
    # ========== MODEL 3: Dummy Regressor (Baseline) ==========
    
    dummy = DummyRegressor(strategy='mean')
    dummy.fit(X_train_mult, y_train_mult)
    
    # Predictions
    y_train_pred_dummy = dummy.predict(X_train_mult)
    y_test_pred_dummy = dummy.predict(X_test_mult)
    
    # Metrics
    train_mae_dummy = mean_absolute_error(y_train_mult, y_train_pred_dummy)
    test_mae_dummy = mean_absolute_error(y_test_mult, y_test_pred_dummy)
    train_rmse_dummy = np.sqrt(mean_squared_error(y_train_mult, y_train_pred_dummy))
    test_rmse_dummy = np.sqrt(mean_squared_error(y_test_mult, y_test_pred_dummy))
    train_r2_dummy = r2_score(y_train_mult, y_train_pred_dummy)
    test_r2_dummy = r2_score(y_test_mult, y_test_pred_dummy)
    
    # Bootstrapping
    mae_boot_dummy, ci_lower_dummy, ci_upper_dummy = bootstrap_mae(
        dummy, X_train_mult, y_train_mult, n_iterations=500
    )
    
    results.append({
        'Model': 'Dummy Regressor (Mean)',
        'Train MAE': train_mae_dummy,
        'Test MAE': test_mae_dummy,
        'Train RMSE': train_rmse_dummy,
        'Test RMSE': test_rmse_dummy,
        'Train R²': train_r2_dummy,
        'Test R²': test_r2_dummy,
        'Bootstrap CI Lower': ci_lower_dummy,
        'Bootstrap CI Upper': ci_upper_dummy
    })
    
    models_dict['Dummy'] = {
        'model': dummy,
        'X_train': X_train_mult,
        'X_test': X_test_mult,
        'y_train': y_train_mult,
        'y_test': y_test_mult
    }
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    
    

   
    results_df.to_string(index=False)
    
    # Determine best model based on Test MAE
    best_idx = results_df['Test MAE'].idxmin()
    best_model_name = results_df.loc[best_idx, 'Model']
    

    
    # Check for overfitting/underfitting
    best_train_mae = results_df.loc[best_idx, 'Train MAE']
    best_test_mae = results_df.loc[best_idx, 'Test MAE']
    mae_diff = best_test_mae - best_train_mae

    
    return {
        'results_df': results_df,
        'models': models_dict,
        'best_model': best_model_name,
        'target': target_name
    }

# ============================================
# STEP 5: RUN ALL MODELS
# ============================================



# RQ1: Predict S-I
rq1_results = train_and_evaluate_models(combined, 'S-I')

# RQ2: Predict S-II
rq2_results = train_and_evaluate_models(combined, 'S-II')

# RQ3: Predict Final
rq3_results = train_and_evaluate_models(combined, 'Final')

# ============================================
# STEP 6: CREATE COMPREHENSIVE COMPARISON TABLES
# ============================================



# ============================================
# STEP 7: VISUALIZATION
# ============================================

def plot_all_predictions(results_dict):
    """Plot actual vs predicted for all three models and return figure"""
    
    target_name = results_dict['target']
    models = results_dict['models']
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for idx, (model_name, model_info) in enumerate(models.items()):
        ax = axes[idx]
        
        X_test = model_info['X_test']
        y_test = model_info['y_test']
        model = model_info['model']
        
        y_pred = model.predict(X_test)
        
        ax.scatter(y_test, y_pred, alpha=0.6, edgecolors='k', s=50)
        ax.plot([y_test.min(), y_test.max()],
                [y_test.min(), y_test.max()],
                'r--', lw=2)

        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        ax.set_xlabel('Actual')
        ax.set_ylabel('Predicted')
        ax.set_title(f'{model_name}\nMAE={mae:.2f}, R²={r2:.2f}')
        ax.grid(True, alpha=0.3)

    fig.suptitle(f'Prediction Comparison for {target_name}', fontsize=15)
    return fig



import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(page_title="Student Performance Dashboard", layout="wide")

st.title("📊 Student Performance Prediction Dashboard")
st.write("This dashboard automatically loads the marks dataset, cleans it, trains models, and displays results.")

# ---------------------------------------------------------
# 1️⃣ LOAD EXCEL AUTOMATICALLY
# ---------------------------------------------------------

@st.cache_data
def load_excel():
    xls = pd.ExcelFile("marks_dataset.xlsx")
    all_sheets = []
    for sheet in xls.sheet_names:
        df = pd.read_excel("marks_dataset.xlsx", sheet_name=sheet)
        cleaned = clean_sheet(df)        # uses your cleaning function
        all_sheets.append(cleaned)
    combined = pd.concat(all_sheets, ignore_index=True)
    return combined

combined = load_excel()

st.dataframe(combined.head())

# ---------------------------------------------------------
# 2️⃣ TRAIN MODELS FOR ALL RESEARCH QUESTIONS
# ---------------------------------------------------------

st.header("🔍 Model Training Results")



# Disable prints for Streamlit
rq1 = train_and_evaluate_models(combined, "S-I", disable_print=True)
rq2 = train_and_evaluate_models(combined, "S-II", disable_print=True)
rq3 = train_and_evaluate_models(combined, "Final", disable_print=True)

# ---------------------------------------------------------
# 3️⃣ DISPLAY RESULTS
# ---------------------------------------------------------

tab1, tab2, tab3 = st.tabs(["📘 Predict S-I", "📙 Predict S-II", "📗 Predict Final"])

with tab1:
    st.subheader("📘 Results for S-I")
    st.dataframe(rq1['results_df'])
    fig1 = plot_all_predictions(rq1)
    st.pyplot(fig1)

with tab2:
    st.subheader("📙 Results for S-II")
    st.dataframe(rq2['results_df'])
    fig2 = plot_all_predictions(rq2)
    st.pyplot(fig2)

with tab3:
    st.subheader("📗 Results for Final")
    st.dataframe(rq3['results_df'])
    fig3 = plot_all_predictions(rq3)
    st.pyplot(fig3)


from PIL import Image

st.title("Workflow Diagram")


image = Image.open("workflow_diagram.png") 

# Display it
st.image(image, caption=" ", use_column_width=True)

st.write("F23-0504 Talha Mehmood | F23-0619 Abrar Fazal | Assignment 04 | BCS-5B | Data Science (CS4048)")
