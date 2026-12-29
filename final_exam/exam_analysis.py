import os
import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.power import TTestIndPower
from statsmodels.stats.stattools import durbin_watson
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
import matplotlib.pyplot as plt
import seaborn as sns

# Paths are relative to this file, so the script runs from any folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "Fall_26_Final_Exam_Datasets")
PLOT_DIR = os.path.join(BASE_DIR, "exam_plots")
os.makedirs(PLOT_DIR, exist_ok=True)
NA_VALS = [".", "n/a", "N/A", "NA", "na", "", " "]


def load_xls(filename):
    path = os.path.join(DATA_DIR, filename)
    try:
        return pd.read_excel(path, na_values=NA_VALS, engine="xlrd")
    except Exception:
        return pd.read_excel(path, na_values=NA_VALS)


def find_col(df, keywords):
    for col in df.columns:
        c = str(col).strip().lower()
        if any(k in c for k in keywords):
            return col
    return None


def to_binary(series):
    if pd.api.types.is_numeric_dtype(series):
        return series
    s = series.astype(str).str.strip().str.lower()
    mapping = {
        "yes": 1, "y": 1, "1": 1, "true": 1, "male": 1, "m": 1,
        "no": 0, "n": 0, "0": 0, "false": 0, "female": 0, "f": 0
    }
    return s.map(mapping)


# =============================================================================
# PROBLEM 2: PIZZA PRICES
# =============================================================================
print("\n" + "=" * 70)
print("PROBLEM 2: PIZZA PRICES")
print("=" * 70)
p2_raw = load_xls("Pizza Prices.xls")
print("Raw columns:", p2_raw.columns.tolist())
print("Raw shape:", p2_raw.shape)

# Reshape wide-to-long if cities are encoded in column headers
city_col = find_col(p2_raw, ["city", "market", "location"])
if city_col is not None:
    week_col = find_col(p2_raw, ["week", "date", "time"])
    price_col = find_col(p2_raw, ["price"])
    vol_col = find_col(p2_raw, ["vol", "sales", "unit"])
    p2 = p2_raw[[city_col, week_col, price_col, vol_col]].copy()
    p2.columns = ["City", "Week", "Price", "Volume"]
else:
    cities = ["Baltimore", "Dallas", "Chicago", "Denver"]
    records = []
    week_col = find_col(p2_raw, ["week", "date", "time"])
    weeks = p2_raw[week_col] if week_col else np.arange(1, len(p2_raw) + 1)
    for city in cities:
        c_low = city.lower()
        p_col = [c for c in p2_raw.columns if c_low in str(c).lower() and "price" in str(c).lower()]
        v_col = [c for c in p2_raw.columns if c_low in str(c).lower() and ("vol" in str(c).lower() or "sale" in str(c).lower())]
        if p_col and v_col:
            tmp = pd.DataFrame({
                "City": city,
                "Week": weeks,
                "Price": pd.to_numeric(p2_raw[p_col[0]], errors="coerce"),
                "Volume": pd.to_numeric(p2_raw[v_col[0]], errors="coerce")
            })
            records.append(tmp)
    p2 = pd.concat(records, ignore_index=True)

p2["Price"] = pd.to_numeric(p2["Price"], errors="coerce")
p2["Volume"] = pd.to_numeric(p2["Volume"], errors="coerce")
p2 = p2.dropna(subset=["Price", "Volume"]).copy()

# Create numeric week index (1..156) and Year (1, 2, 3) within each city
p2["WeekNum"] = p2.groupby("City").cumcount() + 1
p2["Year"] = pd.cut(p2["WeekNum"], bins=[0, 52, 104, 1000], labels=["Year 1", "Year 2", "Year 3"])

print("\nMissing values after parsing:\n", p2.isna().sum())
print("\nSummary by City:\n", p2.groupby("City")[["Price", "Volume"]].agg(["count", "mean", "std", "min", "max"]).round(2).to_string())

# Part 1: Plot Price and Volume over time (one panel per city)
fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
for ax, city in zip(axes.flat, sorted(p2["City"].unique())):
    sub = p2[p2["City"] == city]
    ax2 = ax.twinx()
    l1 = ax.plot(sub["WeekNum"], sub["Price"], color="tab:blue", label="Price ($)")
    l2 = ax2.plot(sub["WeekNum"], sub["Volume"], color="tab:orange", alpha=0.75, label="Volume")
    ax.set_title(city)
    ax.set_xlabel("Week")
    ax.set_ylabel("Price ($)", color="tab:blue")
    ax2.set_ylabel("Sales Volume", color="tab:orange")
lines = l1 + l2
fig.suptitle("Problem 2: Pizza Price and Sales Volume Over Time by City")
fig.legend(lines, [l.get_label() for l in lines], loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=2, fontsize=9)
plt.tight_layout(rect=(0, 0, 1, 0.95))
plt.savefig(os.path.join(PLOT_DIR, "p2_time_series.png"), dpi=200)
plt.close()

# Yearly averages and a simple check for a repeating yearly pattern
print("\nMean price and volume by city and year:\n", p2.groupby(["City", "Year"], observed=True)[["Price", "Volume"]].mean().round(2).to_string())
print("\nCorrelation with the same week one year earlier, and highest-volume week:")
for city, sub in p2.groupby("City"):
    top = sub.loc[sub["Volume"].idxmax()]
    print(f"  {city:10s}: volume r = {sub['Volume'].autocorr(52):.2f}, price r = {sub['Price'].autocorr(52):.2f}, "
          f"peak week {top['WeekNum']}: price = {top['Price']:.2f}, volume = {top['Volume']}")

# Part 2: Pooled correlation
r_pool, p_pool = stats.pearsonr(p2["Price"], p2["Volume"])
print(f"\n[Part 2] Pooled Pearson r = {r_pool:.4f}, p = {p_pool:.4e}, N = {len(p2)}")

# Part 3: Within-city and within-year correlations
print("\n[Part 3] Within-City Correlations:")
for city, sub in p2.groupby("City"):
    r, p = stats.pearsonr(sub["Price"], sub["Volume"])
    print(f"  {city:10s}: r = {r:.4f}, p = {p:.4e}, n = {len(sub)}")

print("\nWithin-Year Pooled and City-Year Correlations:")
for yr, sub in p2.groupby("Year", observed=False):
    r, p = stats.pearsonr(sub["Price"], sub["Volume"])
    print(f"  {yr} (pooled): r = {r:.4f}, p = {p:.4e}")
for (city, yr), sub in p2.groupby(["City", "Year"], observed=False):
    r, p = stats.pearsonr(sub["Price"], sub["Volume"])
    print(f"  {city:10s} - {yr}: r = {r:.4f}, p = {p:.4e}")

# Part 4: Pooled OLS vs City Fixed-Effects OLS
m2_pool = smf.ols("Volume ~ Price", data=p2).fit()
m2_fe = smf.ols("Volume ~ Price + C(City)", data=p2).fit()
print("\n[Part 4] Pooled OLS:\n", m2_pool.summary().tables[1])
print(f"Pooled R2 = {m2_pool.rsquared:.4f}, Adj R2 = {m2_pool.rsquared_adj:.4f}")
print("\n[Part 4] City Fixed-Effects OLS:\n", m2_fe.summary().tables[1])
print(f"City FE R2 = {m2_fe.rsquared:.4f}, Adj R2 = {m2_fe.rsquared_adj:.4f}")

print("\nVolume-on-price slope within each city:")
for city, sub in p2.groupby("City"):
    print(f"  {city:10s}: {smf.ols('Volume ~ Price', data=sub).fit().params['Price']:.0f}")

# Part 5: Elasticity (log-log model with city indicators)
p2_pos = p2[(p2["Price"] > 0) & (p2["Volume"] > 0)].copy()
p2_pos["log_Price"] = np.log(p2_pos["Price"])
p2_pos["log_Volume"] = np.log(p2_pos["Volume"])
m2_elast = smf.ols("log_Volume ~ log_Price + C(City)", data=p2_pos).fit()
m2_elast_pool = smf.ols("log_Volume ~ log_Price", data=p2_pos).fit()
print("\n[Part 5] Log-Log Elasticity Model (with City FE):\n", m2_elast.summary().tables[1])
b_elast = m2_elast.params["log_Price"]
pct_change_10 = ((1.10 ** b_elast) - 1) * 100
print(f"Elasticity (City FE) = {b_elast:.4f} | Exact % change for +10% price = {pct_change_10:.2f}% | Linear approx = {b_elast*10:.2f}%")
print(f"Elasticity (Pooled log-log, for reference) = {m2_elast_pool.params['log_Price']:.4f}")

# Time order: check residual autocorrelation, then allow for it in the standard errors
p2_pos = p2_pos.sort_values(["City", "WeekNum"]).reset_index(drop=True)
m2_elast = smf.ols("log_Volume ~ log_Price + C(City)", data=p2_pos).fit()
print("\nDurbin-Watson by city (2 = no autocorrelation):")
for city, idx in p2_pos.groupby("City").groups.items():
    print(f"  {city:10s}: DW = {durbin_watson(m2_elast.resid.loc[idx]):.2f}")
city_codes = p2_pos["City"].astype("category").cat.codes
HAC = {"cov_type": "hac-panel", "cov_kwds": {"groups": city_codes, "maxlags": 8}}  # Newey-West within city, 8 weekly lags
m2_hac = smf.ols("log_Volume ~ log_Price + C(City)", data=p2_pos).fit(**HAC)
for label, m in [("Ordinary", m2_elast), ("Newey-West", m2_hac)]:
    lo, hi = m.conf_int().loc["log_Price"]
    print(f"  {label:10s} SE = {m.bse['log_Price']:.4f}, 95% CI ({lo:.2f}, {hi:.2f})")

# Does the elasticity differ by city or by year?
m2_city = smf.ols("log_Volume ~ log_Price * C(City)", data=p2_pos).fit()
f_c, p_c, _ = m2_city.compare_f_test(m2_elast)
m2_yr0 = smf.ols("log_Volume ~ log_Price + C(City) + C(Year)", data=p2_pos).fit()
m2_yr1 = smf.ols("log_Volume ~ log_Price * C(Year) + C(City)", data=p2_pos).fit()
f_y, p_y, _ = m2_yr1.compare_f_test(m2_yr0)
print(f"\nElasticity differs by city?  F = {f_c:.2f}, p = {p_c:.4g}")
print(f"Elasticity differs by year?  F = {f_y:.2f}, p = {p_y:.4g}")
print("(These F tests use ordinary standard errors, so read borderline p-values with caution.)")
for city, sub in p2_pos.groupby("City"):
    b = smf.ols("log_Volume ~ log_Price", data=sub).fit().params["log_Price"]
    print(f"  {city:10s}: elasticity = {b:.2f}, +10% price -> {((1.10 ** b) - 1) * 100:.1f}% volume")


# =============================================================================
# PROBLEM 3: EFFICACY OF ANALGESIC DRUGS
# =============================================================================
print("\n" + "=" * 70)
print("PROBLEM 3: EFFICACY OF ANALGESIC DRUGS")
print("=" * 70)
p3_raw = load_xls("Analgesics.xls")
print("Raw columns:", p3_raw.columns.tolist())
print("Raw shape:", p3_raw.shape)

# Handle wide (A, B, C columns) or long (Drug, Pain)
if p3_raw.shape[1] >= 3 and len(p3_raw) <= 15:
    drug_cols = [c for c in p3_raw.columns if str(c).strip().upper() in ["A", "B", "C", "DRUG A", "DRUG B", "DRUG C"]]
    if not drug_cols:
        drug_cols = p3_raw.columns[:3].tolist()
    p3 = p3_raw[drug_cols].melt(var_name="Drug", value_name="Pain").dropna()
else:
    d_col = find_col(p3_raw, ["drug", "form", "group", "treat"])
    y_col = find_col(p3_raw, ["pain", "score", "level", "rating", "resp"])
    p3 = p3_raw[[d_col, y_col]].dropna().copy()
    p3.columns = ["Drug", "Pain"]

p3["Pain"] = pd.to_numeric(p3["Pain"], errors="coerce")
p3 = p3.dropna()
print("\nGroup Descriptives:\n", p3.groupby("Drug")["Pain"].agg(["count", "mean", "std", "median", "min", "max"]))

# Part 1: One-Way ANOVA & Post-hoc Tukey HSD
groups = [g["Pain"].values for _, g in p3.groupby("Drug")]
f_stat, p_val = stats.f_oneway(*groups)
m3 = smf.ols("Pain ~ C(Drug)", data=p3).fit()
anova_tbl = sm.stats.anova_lm(m3, typ=2)
eta_sq = anova_tbl.loc["C(Drug)", "sum_sq"] / anova_tbl["sum_sq"].sum()
print("\n[Part 1] ANOVA Table:\n", anova_tbl)
print(f"F = {f_stat:.4f}, p = {p_val:.4f}, Eta-squared = {eta_sq:.4f}")

tukey = pairwise_tukeyhsd(endog=p3["Pain"], groups=p3["Drug"], alpha=0.05)
print("\nTukey HSD Pairwise Comparisons:\n", tukey)

# Part 2: Assumption Checks + Diagnostic Plots
print("\n[Part 2] Assumption Diagnostics:")
for name, grp in p3.groupby("Drug"):
    w_stat, w_p = stats.shapiro(grp["Pain"])
    print(f"  Shapiro-Wilk ({name}): W = {w_stat:.4f}, p = {w_p:.4f}")
w_res, p_res = stats.shapiro(m3.resid)
lev_stat, lev_p = stats.levene(*groups)
kw_stat, kw_p = stats.kruskal(*groups)
print(f"  Shapiro-Wilk (ANOVA residuals): W = {w_res:.4f}, p = {p_res:.4f}")
print(f"  Levene's Test (equal variances): F = {lev_stat:.4f}, p = {lev_p:.4f}")
print(f"  Kruskal-Wallis (nonparametric check): H = {kw_stat:.4f}, p = {kw_p:.4f}")

# Power of the assumption tests at n = 9 per group (simulation)
rng = np.random.default_rng(71000)
N_SIM = 4000
pow_lev = np.mean([stats.levene(rng.normal(0, 1, 9), rng.normal(0, 1, 9), rng.normal(0, 2, 9)).pvalue < 0.05 for _ in range(N_SIM)])
pow_sw = np.mean([stats.shapiro(rng.exponential(size=9)).pvalue < 0.05 for _ in range(N_SIM)])
print(f"  Simulated power, Levene (one group has double the SD): {pow_lev:.2f}")
print(f"  Simulated power, Shapiro-Wilk (strongly skewed exponential data): {pow_sw:.2f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
sns.boxplot(data=p3, x="Drug", y="Pain", ax=axes[0], color="lightblue")
sns.stripplot(data=p3, x="Drug", y="Pain", ax=axes[0], color="black", size=6)
axes[0].set_title("Reported Pain by Formulation")
sm.qqplot(m3.resid, line="45", fit=True, ax=axes[1])
axes[1].set_title("Q-Q Plot of ANOVA Residuals")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "p3_diagnostics.png"), dpi=200)
plt.close()

# Part 3: Recommendation and follow-up sample size
means = p3.groupby("Drug")["Pain"].mean().sort_values()
pooled_sd = np.sqrt(anova_tbl.loc["Residual", "sum_sq"] / anova_tbl.loc["Residual", "df"])
print(f"\n[Part 3] Lowest mean pain: {means.index[0]} ({means.iloc[0]:.3f}). Pooled SD = {pooled_sd:.4f}")


def n_per_group(diff):
    """Volunteers per group: two-sided t-test, 80% power, alpha = 0.05."""
    n = TTestIndPower().solve_power(effect_size=diff / pooled_sd, alpha=0.05, power=0.80, alternative="two-sided")
    return int(np.ceil(n))


# Sample size matters for the pairs Tukey could not separate
tukey_df = pd.DataFrame(tukey.summary().data[1:], columns=tukey.summary().data[0])
for _, row in tukey_df[~tukey_df["reject"].astype(bool)].iterrows():
    diff = abs(means[row["group1"]] - means[row["group2"]])
    print(f"Not separated: {row['group1']} vs {row['group2']}, difference = {diff:.3f}, d = {diff / pooled_sd:.3f}")
    if diff > 0:
        print(f"  n per group to detect the observed difference: {n_per_group(diff)}")
for diff in [1.0, 1.5, 2.0]:
    print(f"  n per group to detect a {diff:.1f}-point difference: {n_per_group(diff)}")


# =============================================================================
# PROBLEM 4: PREDICTING CIGARETTE SMOKING
# =============================================================================
print("\n" + "=" * 70)
print("PROBLEM 4: PREDICTING CIGARETTE SMOKING")
print("=" * 70)
p4_raw = load_xls("Cig_Smoking Datafile.xls")
print("Raw columns:", p4_raw.columns.tolist())
print("Raw shape:", p4_raw.shape)

# Map columns
g4 = find_col(p4_raw, ["gen", "male", "sex"])
a4 = find_col(p4_raw, ["age"])
e4 = find_col(p4_raw, ["edu"])
c4 = find_col(p4_raw, ["cig"])
p4 = p4_raw[[g4, a4, e4, c4]].copy()
p4.columns = ["Gender", "Age", "Education", "CigsPerDay"]
for col in p4.columns:
    p4[col] = pd.to_numeric(p4[col], errors="coerce")

# Part 1: Screening (Missingness & Implausible values)
print("\n[Part 1] Missing Values per Variable:\n", p4.isna().sum())
print("\nMissingness Pattern (rows with any missing):")
miss_pat = p4.isna().astype(int).value_counts()
print(miss_pat)
print("\nValue Ranges and Unique Counts:")
for col in p4.columns:
    print(f"  {col:12s}: min={p4[col].min()}, max={p4[col].max()}, nunique={p4[col].nunique()}")
print("  Gender unique values:", sorted(p4["Gender"].dropna().unique().tolist()))
print("  Education unique values:", sorted(p4["Education"].dropna().unique().tolist()))
print("  Negative CigsPerDay count:", (p4["CigsPerDay"] < 0).sum())
print("  CigsPerDay > 60 count:", (p4["CigsPerDay"] > 60).sum())

# The Problem 6 file appears to list the same people in the same order, so use its
# smoker flag to see who is missing a cigarette count
p6_check = load_xls("Ten Year Heart Disease Study.xls")
same_people = (len(p6_check) == len(p4)
               and (p6_check["Gender"].to_numpy() == p4["Gender"].to_numpy()).all()
               and (p6_check["age"].to_numpy() == p4["Age"].to_numpy()).all())
print("  Gender and age match the Problem 6 file row by row:", same_people)
if same_people:
    miss_cigs = p4["CigsPerDay"].isna()
    print(f"  Missing CigsPerDay: {miss_cigs.sum()}, of whom current smokers: {int(p6_check.loc[miss_cigs, 'currentSmoker'].sum())}")

# Part 2: Outcome Distribution
cigs = p4["CigsPerDay"].dropna()
print("\n[Part 2] CigsPerDay Summary:")
print(f"  N={len(cigs)}, Mean={cigs.mean():.3f}, Median={cigs.median():.3f}, SD={cigs.std():.3f}, Min={cigs.min()}, Max={cigs.max()}")
print("  Top 6 Most Common Values (count and proportion):")
top_vals = cigs.value_counts().head(6)
for val, cnt in top_vals.items():
    print(f"    {val:5.1f}: {cnt:4d} ({cnt/len(cigs)*100:.2f}%)")

plt.figure(figsize=(8, 4.5))
plt.hist(cigs, bins=35, color="steelblue", edgecolor="black")
plt.title("Problem 4: Distribution of Cigarettes Smoked Per Day")
plt.xlabel("Cigarettes per Day")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "p4_histogram.png"), dpi=200)
plt.close()

# Part 4: OLS Fit & Negative Predictions
p4_clean = p4.dropna().copy()
m4_ols = smf.ols("CigsPerDay ~ Gender + Age + C(Education)", data=p4_clean).fit()
m4_ols_lin = smf.ols("CigsPerDay ~ Gender + Age + Education", data=p4_clean).fit()
print("\n[Part 4] OLS (Education categorical):\n", m4_ols.summary().tables[1])
print(f"OLS (cat edu) R2 = {m4_ols.rsquared:.4f}, Adj R2 = {m4_ols.rsquared_adj:.4f}")
neg_pct = (m4_ols.fittedvalues < 0).mean() * 100
print(f"Proportion fitted < 0: {neg_pct:.2f}%, Largest negative fitted value: {m4_ols.fittedvalues.min():.4f}")

print("\n[Part 4 Reference] OLS (Education continuous):\n", m4_ols_lin.summary().tables[1])
print(f"OLS (cont edu) R2 = {m4_ols_lin.rsquared:.4f}, Prop < 0 = {(m4_ols_lin.fittedvalues < 0).mean()*100:.2f}%, Min fitted = {m4_ols_lin.fittedvalues.min():.4f}")

plt.figure(figsize=(8, 4.5))
plt.scatter(m4_ols.fittedvalues, m4_ols.resid, alpha=0.25, s=12)
plt.axhline(0, color="red", linestyle="--")
plt.title("Problem 4: OLS Residuals vs Fitted Values")
plt.xlabel("Fitted Cigarettes per Day")
plt.ylabel("Residuals")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "p4_ols_residuals.png"), dpi=200)
plt.close()

# Part 5: Alternative Model (Two-Part / Hurdle Model)
p4_clean["IsSmoker"] = (p4_clean["CigsPerDay"] > 0).astype(int)
m4_part1 = smf.logit("IsSmoker ~ Gender + Age + C(Education)", data=p4_clean).fit(disp=False)
or_p1 = pd.DataFrame({
    "OR": np.exp(m4_part1.params),
    "CI_low": np.exp(m4_part1.conf_int()[0]),
    "CI_high": np.exp(m4_part1.conf_int()[1]),
    "p_val": m4_part1.pvalues
})
print("\n[Part 5] Hurdle Part 1 - Logistic Regression (Smoker vs Non-Smoker):\n", or_p1.round(4))
print(f"Part 1 Pseudo R2 = {m4_part1.prsquared:.4f}")

smokers = p4_clean[p4_clean["CigsPerDay"] > 0].copy()
m4_part2 = smf.ols("CigsPerDay ~ Gender + Age + C(Education)", data=smokers).fit()
print("\n[Part 5] Hurdle Part 2 - Cigarettes/Day Among Smokers (n =", len(smokers), "):\n", m4_part2.summary().tables[1])
print(f"Part 2 R2 = {m4_part2.rsquared:.4f}, Min fitted among smokers = {m4_part2.fittedvalues.min():.4f}")

# Compare the hurdle model with OLS: expected cigs = P(smoker) * E(cigs | smoker)
hurdle_pred = m4_part1.predict(p4_clean) * m4_part2.predict(p4_clean)
print("\n[Part 5] Overall predictions, OLS vs hurdle:")
for label, pred in [("OLS", m4_ols.fittedvalues), ("Hurdle", hurdle_pred)]:
    err = p4_clean["CigsPerDay"] - pred
    print(f"  {label:6s}: RMSE = {np.sqrt((err ** 2).mean()):.3f}, MAE = {err.abs().mean():.3f}, min prediction = {pred.min():.3f}")
profile = pd.DataFrame({"Gender": [0], "Age": [70], "Education": [4.0]})
print(f"  Woman aged 70, education 4 (not in the data): OLS = {m4_ols.predict(profile)[0]:.3f}, "
      f"hurdle = {(m4_part1.predict(profile) * m4_part2.predict(profile))[0]:.3f}")

print("\nDescriptive Rates for Public Health Summary (Part 6):")
print("  Overall smoking rate:", f"{p4_clean['IsSmoker'].mean()*100:.1f}%")
print("  Smoking rate by Gender (0=F, 1=M):\n", p4_clean.groupby("Gender")["IsSmoker"].mean().mul(100).round(1))
print("  Mean cigs/day among smokers by Gender:\n", smokers.groupby("Gender")["CigsPerDay"].mean().round(1))
print("  Smoking rate by Education:\n", p4_clean.groupby("Education")["IsSmoker"].mean().mul(100).round(1))
age_group = pd.cut(p4_clean["Age"], bins=[0, 49, 59, 100], labels=["Under 50", "50-59", "60 and over"])
print("  Smoking rate by Age group:\n", p4_clean.groupby(age_group, observed=True)["IsSmoker"].mean().mul(100).round(1))
print("  Mean cigs/day among smokers by Age group:\n", smokers.groupby(age_group.loc[smokers.index], observed=True)["CigsPerDay"].mean().round(1))
print("  Percent of smokers at 20+ per day by Gender:\n", (smokers["CigsPerDay"] >= 20).groupby(smokers["Gender"]).mean().mul(100).round(1))


# =============================================================================
# PROBLEM 6: TEN YEAR HEART DISEASE STUDY
# =============================================================================
print("\n" + "=" * 70)
print("PROBLEM 6: TEN YEAR HEART DISEASE STUDY")
print("=" * 70)
p6_raw = load_xls("Ten Year Heart Disease Study.xls")
print("Raw columns:", p6_raw.columns.tolist())
print("Raw shape:", p6_raw.shape)

print("\n[Step 1] Raw Missing Values:\n", p6_raw.isna().sum())

# Standardize columns and recode yes/no or Male/Female if needed
p6 = p6_raw.copy()
p6.columns = [str(c).strip().replace(" ", "_") for c in p6.columns]
target_col = find_col(p6, ["ten", "chd", "heart_disease", "heartdisease"])
for col in p6.columns:
    if p6[col].dtype == "object":
        p6[col] = to_binary(p6[col])
    else:
        p6[col] = pd.to_numeric(p6[col], errors="coerce")

print("\nSummary stats before dropping missing:\n", p6.describe().T[["count", "mean", "std", "min", "max"]])
p6_clean = p6.dropna().copy()
print(f"\nComplete cases: {len(p6_clean)} / {len(p6)} (dropped {len(p6) - len(p6_clean)} rows, {(1 - len(p6_clean)/len(p6))*100:.2f}%)")

predictors = [c for c in p6_clean.columns if c != target_col]
X = sm.add_constant(p6_clean[predictors])
y = p6_clean[target_col].astype(int)

# Part 1: Logistic Regression + Odds Ratios with 95% CIs
m6 = sm.Logit(y, X).fit(disp=False)
or_tbl = pd.DataFrame({
    "Beta": m6.params,
    "SE": m6.bse,
    "OR": np.exp(m6.params),
    "CI_2.5%": np.exp(m6.conf_int()[0]),
    "CI_97.5%": np.exp(m6.conf_int()[1]),
    "p_value": m6.pvalues
})
print("\n[Part 1] Logistic Regression Odds Ratios:\n", or_tbl.round(4))
print(f"Pseudo R2 (McFadden) = {m6.prsquared:.4f}, Log-Likelihood = {m6.llf:.2f}, AIC = {m6.aic:.2f}")

# Supporting checks: age per decade, a smaller model, and diabetes/glucose overlap
age_lo, age_hi = np.exp(10 * m6.conf_int().loc["age"])
print(f"Age, per 10 years: OR = {np.exp(10 * m6.params['age']):.2f} ({age_lo:.2f}, {age_hi:.2f})")
m6_small = sm.Logit(y, X.drop(columns=["diabetes", "heartRate"])).fit(disp=False)
lr_p = stats.chi2.sf(2 * (m6.llf - m6_small.llf), 2)
print(f"Without diabetes and heartRate: AIC = {m6_small.aic:.2f}, likelihood-ratio p = {lr_p:.2f}")
m6_nogluc = sm.Logit(y, X.drop(columns=["glucose"])).fit(disp=False)
print(f"Diabetes-glucose r = {p6_clean['diabetes'].corr(p6_clean['glucose']):.2f}; diabetes OR without glucose = {np.exp(m6_nogluc.params['diabetes']):.2f}")
dropped = p6.isna().any(axis=1)
print(f"CHD rate: dropped rows = {p6.loc[dropped, target_col].mean()*100:.1f}%, kept rows = {p6.loc[~dropped, target_col].mean()*100:.1f}%")

# Part 2 & Part 3: Confusion Matrix at 0.50 + Baseline Prevalence
probs = m6.predict(X)
prevalence = y.mean()
print(f"\n[Part 3] CHD Prevalence = {prevalence*100:.2f}% ({y.sum()} / {len(y)})")
print(f"All-Negative Baseline Accuracy = {(1 - prevalence)*100:.2f}%")

def eval_cutoff(y_true, y_prob, thresh):
    preds = (y_prob > thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    acc = (tp + tn) / (tp + tn + fp + fn)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    print(f"\nCutoff = {thresh:.2f}:")
    print(f"  Confusion Matrix (rows=True [0,1], cols=Pred [0,1]): TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"  Accuracy    = ({tp}+{tn})/{len(y_true)} = {acc:.4f} ({acc*100:.2f}%)")
    print(f"  Precision   = {tp}/({tp}+{fp}) = {prec:.4f} ({prec*100:.2f}%)")
    print(f"  Recall/Sens = {tp}/({tp}+{fn}) = {rec:.4f} ({rec*100:.2f}%)")
    print(f"  Specificity = {tn}/({tn}+{fp}) = {spec:.4f} ({spec*100:.2f}%)")

print("\n[Part 2] Evaluation at Standard 0.50 Cutoff:")
eval_cutoff(y, probs, 0.50)

print("\n[Part 4] Candidate Screening Cutoffs:")
for t in [0.10, 0.15, 0.20, 0.25]:
    eval_cutoff(y, probs, t)

# Chosen cutoff: a missed case costs far more than a call-back. Calling back when
# p > 0.10 is the cost-minimizing rule if one missed case is as costly as 9
# unnecessary call-backs: cutoff = cost_FP / (cost_FP + cost_FN) = 1 / (1 + 9).
CHOSEN_CUTOFF = 0.10
print("\n[Part 4] CHOSEN screening cutoff:")
eval_cutoff(y, probs, CHOSEN_CUTOFF)

# Check on unseen data: 10-fold cross-validation
cv_probs = pd.Series(0.0, index=y.index)
for train, test in StratifiedKFold(10, shuffle=True, random_state=1).split(X, y):
    cv_probs.iloc[test] = sm.Logit(y.iloc[train], X.iloc[train]).fit(disp=False).predict(X.iloc[test])
print(f"\nAUC: same data = {roc_auc_score(y, probs):.4f}, 10-fold cross-validated = {roc_auc_score(y, cv_probs):.4f}")
print("Cross-validated results at the chosen cutoff:")
eval_cutoff(y, cv_probs, CHOSEN_CUTOFF)