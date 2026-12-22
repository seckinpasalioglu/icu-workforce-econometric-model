import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

# 1. Load Empirical & Calibrated Dataset from Excel
file_path = "ICU_Workforce_Econometric_Dataset_Pasalioglu.xlsx"
df_ts = pd.read_excel(file_path, sheet_name="Time_Series_2016_2031")
df = pd.read_excel(file_path, sheet_name="Shift_Cycles_N500")

print("=== 1. TIME-SERIES CAPACITY & DEFICIT PROJECTION (2016-2031) ===")
print(df_ts.to_string(index=False))

# 2. Multi-Factor OLS Regression & HR-Laffer Parabolic Estimation
X = sm.add_constant(df[['Weekly_Hours_H', 'Weekly_Hours_Sq_H2', 'Fragmented_Sleep_S',
                        'Physical_Stress_E_phys', 'Org_Econ_Stress_O_org', 'Family_Strain_F_fam']])
y = df['Clinical_Performance_Y']
model = sm.OLS(y, X).fit()

print("\n=== 2. OLS REGRESSION & F/t DIAGNOSTICS ===")
print(model.summary())

# 3. Multicollinearity Check (VIF < 2.0)
X_vif = sm.add_constant(df[['Weekly_Hours_H', 'Fragmented_Sleep_S',
                            'Physical_Stress_E_phys', 'Org_Econ_Stress_O_org', 'Family_Strain_F_fam']])
vif_results = {col: round(variance_inflation_factor(X_vif.values, i), 2)
               for i, col in enumerate(X_vif.columns) if col != 'const'}
print("\n=== 3. VARIANCE INFLATION FACTORS (VIF < 2.0) ===")
print(vif_results)

# 4. First-Order Derivative Inflection Point (dY/dH = 0)
b1 = model.params['Weekly_Hours_H']
b2 = model.params['Weekly_Hours_Sq_H2']
toxic_threshold = -b1 / (2 * b2)
print(f"\n=== 4. HR-LAFFER TOXIC THRESHOLD (dY/dH = 0): {toxic_threshold:.1f} hours/week ===")
