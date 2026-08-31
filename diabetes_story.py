from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_diabetes
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

BASE = Path(__file__).resolve().parent
FIG = BASE / "figures"
DATA = BASE / "data"
FIG.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)

dataset = load_diabetes(as_frame=True)
df = dataset.frame.copy()
df.columns = list(dataset.feature_names) + ["target"]
features = list(dataset.feature_names)
df.to_csv(DATA / "diabetes_dataset.csv", index=False)

df["target_group"] = pd.qcut(df["target"], 4,
    labels=["Lower progression", "Mid-low", "Mid-high", "Higher progression"])
df["bmi_group"] = pd.qcut(df["bmi"], 4,
    labels=["Lowest BMI quartile", "Q2", "Q3", "Highest BMI quartile"])

spearman = df[features + ["target"]].corr(method="spearman")["target"].drop("target").sort_values()

plt.figure(figsize=(10, 7))
sns.heatmap(df[features + ["target"]].corr(), annot=True, fmt=".2f", center=0, square=True)
plt.title("Correlation Map of Baseline Variables and One-Year Progression")
plt.tight_layout()
plt.savefig(FIG / "01_correlation_heatmap.png", dpi=220)
plt.close()

plt.figure(figsize=(9, 6))
plt.barh(spearman.index, spearman.values)
plt.axvline(0, linewidth=1)
plt.xlabel("Spearman correlation with progression target")
plt.title("Which Baseline Features Track Most Strongly with Progression?")
plt.tight_layout()
plt.savefig(FIG / "02_ranked_associations.png", dpi=220)
plt.close()

plt.figure(figsize=(9, 6))
sns.regplot(data=df, x="bmi", y="target",
            scatter_kws={"alpha": 0.55, "s": 35},
            line_kws={"linewidth": 2})
plt.xlabel("BMI (standardized)")
plt.ylabel("One-year progression measure")
plt.title("BMI and One-Year Progression: Direction and Spread")
plt.tight_layout()
plt.savefig(FIG / "03_bmi_vs_progression.png", dpi=220)
plt.close()

plt.figure(figsize=(10, 6))
sns.violinplot(data=df, x="bmi_group", y="target", inner="box", cut=0)
plt.xticks(rotation=15)
plt.title("Progression Distribution Across BMI Quartiles")
plt.tight_layout()
plt.savefig(FIG / "04_progression_by_bmi_quartile.png", dpi=220)
plt.close()

X = StandardScaler().fit_transform(df[features])
pca = PCA(n_components=2, random_state=42)
pcs = pca.fit_transform(X)
pca_df = pd.DataFrame({"PC1": pcs[:,0], "PC2": pcs[:,1],
                       "target_group": df["target_group"]})
plt.figure(figsize=(9, 7))
for group in pca_df["target_group"].cat.categories:
    sub = pca_df[pca_df["target_group"] == group]
    plt.scatter(sub["PC1"], sub["PC2"], alpha=0.75, s=35, label=str(group))
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
plt.title("Multivariate Profiles in a Two-Dimensional PCA Map")
plt.legend(title="Progression group", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig(FIG / "05_pca_profile_map.png", dpi=220)
plt.close()

low = df["target"] <= df["target"].quantile(0.25)
high = df["target"] >= df["target"].quantile(0.75)
profile = pd.DataFrame({
    "Lower progression quartile": df.loc[low, features].mean(),
    "Higher progression quartile": df.loc[high, features].mean()
})
profile = profile.subtract(df[features].mean(), axis=0).divide(df[features].std(), axis=0)
plt.figure(figsize=(10, 6))
sns.heatmap(profile.T, annot=True, fmt=".2f", center=0)
plt.title("Baseline Profile Contrast: Lower vs Higher Progression Quartiles")
plt.tight_layout()
plt.savefig(FIG / "06_profile_contrast.png", dpi=220)
plt.close()

print("Analysis complete. See figures/ for outputs.")
