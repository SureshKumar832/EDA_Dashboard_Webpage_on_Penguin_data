import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

st.set_page_config(page_title="Penguins EDA", layout="wide")

@st.cache_data
def load_data():
    df = sns.load_dataset("penguins")
    return df

df = load_data()

st.title("Penguins Dataset — EDA Dashboard")
st.markdown("Interactive EDA built with Streamlit. Use the sidebar to filter and explore the data.")

with st.sidebar:
    st.header("Filters")
    species = st.multiselect(
        "Species",
        options=df["species"].dropna().unique().tolist(),
        default=df["species"].dropna().unique().tolist()
    )
    island = st.multiselect(
        "Island",
        options=df["island"].dropna().unique().tolist(),
        default=df["island"].dropna().unique().tolist()
    )
    sex = st.multiselect(
        "Sex",
        options=df["sex"].dropna().unique().tolist(),
        default=df["sex"].dropna().unique().tolist()
    )
    show_raw = st.checkbox("Show raw data", value=False)

mask = df["species"].isin(species) & df["island"].isin(island) & df["sex"].isin(sex)
filtered = df[mask]

st.subheader("Penguin Dataset Details:")
st.write(
    "The Palmer Penguins dataset contains biological measurements for three penguin species found in Antarctica:\n\n"
    "1. Adelie\n"
    "2. Chinstrap\n"
    "3. Gentoo"
)

st.subheader("Quick Summary")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Rows (filtered)", len(filtered))
col2.metric("Columns", len(filtered.columns))
col3.metric("Species (unique)", filtered["species"].nunique())
col4.metric("Islands (unique)", filtered["island"].nunique())

# Null values
st.write("Total number of missing values in each column of the dataset:")
null_df = pd.DataFrame(
    list(zip(df.isnull().sum().keys().tolist(), df.isnull().sum().values.tolist())),
    columns=["Column Name", "Total Missing Values"]
)
st.table(null_df)

st.write(
    "Missing values are few and can be dropped for most analysis. "
    "For modelling, imputation might be required."
)

if show_raw:
    st.write("Filtered data (after applying sidebar selections):")
    st.dataframe(filtered)

st.markdown("---")
st.markdown("### Numeric summary")
st.dataframe(filtered.select_dtypes("number").describe().T)

# Analysis report
st.markdown("### Analysis report")
st.markdown("#### 1. Distribution of numeric columns (by species)")
st.subheader("i. With respect to 'species'")
for column in filtered.select_dtypes(include="number").columns:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_title(f"{column} distribution")
    sns.kdeplot(data=filtered, x=column, hue="species", fill=True, ax=ax)
    st.pyplot(fig)

st.write(
    "Insights:\n\n"
    "1. Bill length is roughly normal with slight right-skew in some species.\n"
    "2. Body mass shows clear separation between species (Gentoo largest).\n"
    "3. Flipper length differs strongly by species."
)

st.markdown("---")
st.subheader("ii. With respect to 'island'")
for column in filtered.select_dtypes(include="number").columns:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_title(f"{column} distribution by island")
    sns.kdeplot(data=filtered, x=column, hue="island", fill=True, ax=ax)
    st.pyplot(fig)

st.markdown("---")
st.markdown("### 2. Penguins size distribution (scatter plots)")
st.markdown("#### i. Penguin size distribution with respect to species")
fig, ax = plt.subplots(figsize=(10, 5))
ax.set_title("Flipper length vs Body mass (by species)")
sns.set_style("whitegrid")
sns.scatterplot(
    data=filtered,
    x="flipper_length_mm",
    y="body_mass_g",
    hue="species",
    palette="dark",
    style="sex",
    ax=ax
)
ax.set_xlabel("Flipper length (mm)")
ax.set_ylabel("Body mass (g)")
st.pyplot(fig)

st.markdown("#### ii. Penguin size distribution with respect to island")
fig, ax = plt.subplots(figsize=(10, 5))
ax.set_title("Flipper length vs Body mass (by island)")
sns.scatterplot(
    data=filtered,
    x="flipper_length_mm",
    y="body_mass_g",
    hue="island",
    palette="dark",
    style="sex",
    ax=ax
)
ax.set_xlabel("Flipper length (mm)")
ax.set_ylabel("Body mass (g)")
st.pyplot(fig)

st.markdown("#### iii. Penguin size distribution by island and species")
fig, ax = plt.subplots(figsize=(10, 5))
ax.set_title("Flipper length vs Body mass (species colored, island as style)")
sns.scatterplot(
    data=filtered,
    x="flipper_length_mm",
    y="body_mass_g",
    hue="species",
    palette="dark",
    style="island",
    ax=ax
)
ax.set_xlabel("Flipper length (mm)")
ax.set_ylabel("Body mass (g)")
st.pyplot(fig)

st.write(
    "Insights from the scatter plots:\n\n"
    "1. Male penguins generally have larger flipper length and higher body mass than females.\n"
    "2. Gentoo penguins are the largest of the three species.\n"
    "3. Most Gentoo penguins in this dataset are from Biscoe island."
)

st.markdown("---")
st.markdown("### 3. Species vs Island vs Sex distribution")
fig, ax = plt.subplots(figsize=(10, 5))
sns.countplot(data=filtered, x="species", hue="island", palette="dark", ax=ax)
st.pyplot(fig)

fig, ax = plt.subplots(figsize=(10, 5))
sns.countplot(data=filtered, x="species", hue="sex", palette="dark", ax=ax)
st.pyplot(fig)

st.write(
    "Insights from the bar plots:\n\n"
    "1. Adelie penguins appear on all three islands.\n"
    "2. Chinstrap penguins are primarily on Dream island.\n"
    "3. Gentoo penguins are primarily on Biscoe island.\n"
    "4. The dataset contains roughly similar numbers of male and female penguins for each species."
)

st.markdown("---")
st.markdown("### 4. Detecting outliers by species (boxplots)")
for column in filtered.select_dtypes(include="number").columns:
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=filtered, x="species", y=column, hue="sex", ax=ax)
    st.pyplot(fig)

st.write(
    "Insights from the box plots:\n\n"
    "1. Gentoo have the highest body mass and flipper length.\n"
    "2. Adelie have the shortest bills on average.\n"
    "3. Chinstrap have the longest bills on average.\n"
    "4. Some outliers are visible in bill depth and bill length.\n"
    "5. No extreme outliers are observed in body mass or flipper length."
)

st.markdown("---------")
st.markdown("### 5. Correlation heatmap")
fig, ax = plt.subplots(figsize=(8, 4))
sns.heatmap(filtered.select_dtypes("number").corr(), annot=True, fmt=".2f", ax=ax)
st.pyplot(fig)

st.write(
    "Insights from the correlation heatmap:\n\n"
    "1. Flipper length ↔ Body mass: strong positive correlation.\n"
    "2. Bill length ↔ Bill depth: moderate positive correlation.\n"
    "3. Species separates natural clusters but does not directly correlate with numeric columns."
)

st.header("📊 Penguins Dataset — Final Summary & Key Insights")

st.markdown(
    "The **Palmer Penguins dataset** contains biological measurements for three penguin species — "
    "**Adelie, Gentoo, and Chinstrap** — collected from islands in Antarctica. It includes variables such as "
    "bill length, bill depth, flipper length, body mass, sex, and year of observation."
)

st.subheader("⭐ High-Level Summary")
st.markdown(
    "- **Total Species:** 3 (Adelie, Gentoo, Chinstrap)  \n"
    "- **Islands Covered:** Biscoe, Dream, Torgersen  \n"
    "- **Key Measurements:** bill length, bill depth, flipper length, body mass  \n"
    "- **Use Cases:** EDA, classification, biological comparison"
)

st.subheader("💡 Most Important Insights")
st.markdown(
    "### A. Gentoo penguins are the largest species\n"
    "- Highest median body mass (~5000g)  \n"
    "- Longest flippers (~210 mm)  \n"
    "- Indicates strong swimming capability\n\n"
    "### B. Adelie penguins are the smallest\n"
    "- Lower median body mass (~3700g)  \n"
    "- Shorter flippers and bills  \n"
    "- More compact physical structure\n\n"
    "### C. Chinstrap penguins have the longest, sharpest bills\n"
    "- Highest average bill length  \n"
    "- Useful for species separation in ML models\n\n"
    "### D. Strong correlation between flipper length and body mass\n"
    "- Correlation is positive (larger penguins → longer flippers → heavier body mass)\n\n"
    "### E. Bill depth is a major species separator\n"
    "- Adelie penguins have deeper bills  \n"
    "- Helps significantly in classification tasks\n\n"
    "### F. Some missing values exist\n"
    "- Missing entries in **sex** and some measurements  \n"
    "- Requires imputation or cleaning for ML tasks\n\n"
    "### G. Island location helps predict species\n"
    "- **Biscoe:** Mostly Gentoo + Adelie  \n"
    "- **Dream:** Mainly Chinstrap  \n"
    "- **Torgersen:** Mostly Adelie"
)

st.subheader("📌 Overall Conclusion")
st.markdown(
    "The Palmer Penguins dataset is ideal for data exploration and machine learning. "
    "It shows clear biological separation across species, with strong predictive features like "
    "**flipper length**, **body mass**, **bill length**, and **bill depth**. "
    "Its simplicity and clean structure make it widely used for EDA and teaching ML concepts."
)
