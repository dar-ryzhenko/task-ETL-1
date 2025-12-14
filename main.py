import pandas as pd
import numpy as np

pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 90)

# 1. Імпорт та первинне дослідження
url = "https://s3-eu-west-1.amazonaws.com/shanebucket/downloads/uk-500.csv"
df_origin = pd.read_csv(url)

COLUMNS_TO_DROP = []

print("\n--- head ---")
print(df_origin.head())

print("\n--- info ---")
print(df_origin.info())

print("\n--- describe ---")
print(df_origin.describe())

print("\n--- describe for str ---")
print(df_origin.describe(include=[object]).T)

print("--- null ---")
print(df_origin.isna().sum().sort_values(ascending=False).head(20))

print("--- duplicated ---")
print(df_origin.duplicated().sum())

print("--- List columns ---")
for i, col in enumerate(df_origin.columns):
    print(f"{i:02d}. {col}")

# 2. Очищення даних
df = df_origin.copy()

if COLUMNS_TO_DROP:
    print("\n--- delete columns in list ---")
    df = df.drop(columns=[col for col in COLUMNS_TO_DROP if col in df.columns], errors="ignore")
else:
    print("\nCOLUMNS_TO_DROP = []")


def standardize_text(s):
    if pd.isna(s):
        return np.nan
    if not isinstance(s, str):
        s = str(s)
    s = s.strip()
    s = " ".join(s.split())
    return s


possible_email_cols = [c for c in df.columns if "email" in c.lower()]
possible_web_cols = [c for c in df.columns if ("web" in c.lower() or "website" in c.lower() or "url" in c.lower())]
possible_phone_cols = [c for c in df.columns if ("phone" in c.lower() or "telephone" in c.lower() or "tel" in c.lower())]
possible_fax_cols = [c for c in df.columns if "fax" in c.lower()]

print("\nPossible columns:")
print("Email cols:", possible_email_cols)
print("Web cols:", possible_web_cols)
print("Phone cols:", possible_phone_cols)
print("Fax cols:", possible_fax_cols)

# Стандартизація всіх текстових колонок
for col in df.select_dtypes(include=["object"]).columns:
    df[col] = df[col].apply(standardize_text)

# email/web -> lower
for col in possible_email_cols:
    df[col] = df[col].str.lower()

for col in possible_web_cols:
    df[col] = df[col].str.lower()


def clean_phone(x):
    if pd.isna(x):
        return np.nan
    s = str(x).strip()
    plus = "+" if s.startswith("+") else ""
    digits = "".join(ch for ch in s if ch.isdigit())
    if digits == "":
        return np.nan
    return plus + digits


for col in possible_phone_cols + possible_fax_cols:
    df[col] = df[col].apply(clean_phone)


def title_if_str(s):
    if pd.isna(s):
        return np.nan
    return str(s).title()


city_cols = [c for c in df.columns if c.lower() in ("city", "city_name", "town")]

# address_cols — правильна перевірка
address_cols = [c for c in df.columns if c.lower() == "address"]

name_cols = [c for c in df.columns if c.lower() in ("name", "first_name", "last_name", "company_name")]

name_title = city_cols + address_cols + name_cols

if name_title:
    for col in name_title:
        df[col] = df[col].apply(title_if_str)
    print("\n--- name of title ---")
else:
    print("\n--- haven`t name ---")


# 3. Створення нових колонок (Feature Engineering)

# full_name без NaN
df["full_name"] = (df["first_name"].fillna("") + " " + df["last_name"].fillna("")).str.strip()

#  city_length без падіння на NaN
df["city_length"] = df["city"].astype("string").str.len().fillna(0).astype(int)

# is_gmail векторно
df["is_gmail"] = df["email"].astype("string").str.contains(r"@gmail\.com$", case=False, na=False)

# domain безпечніше
df["domain"] = df["email"].astype("string").str.split("@").str[-1]
df.loc[df["email"].isna(), "domain"] = np.nan


# 4. Фільтрація даних
print("\n--- підвибірки ---")

gmail_users = df.loc[df["is_gmail"] == True].copy()
print("Gmail users:", len(gmail_users))

df["company_name"] = df["company_name"].fillna("")
mask_LLC_Ltd = df["company_name"].str.contains(r"\b(LLC|Ltd)\b", regex=True, case=False, na=False)
company_llc_ltd = df.loc[mask_LLC_Ltd].copy()
print("Company LLC and Ltd:", len(company_llc_ltd))


# 5. Позиційна вибірка (iloc)
try:
    first_10_cols_2_5 = df.iloc[:10, 2:6]
    print("\nПерші 10 рядків + колонки 2–5")
    print(first_10_cols_2_5)
except Exception as e:
    print("Can`t (Перші 10 рядків + колонки 2–5):", e)

every_10th = df.iloc[::10, :].copy()
print("\nevery_10th")
print(every_10th)

random_5 = df.sample(5, random_state=42)
print("\nrandom 5 row")
print(random_5)


# 6. Групування та статистика
print("\n--- Групування та статистика ---")
print(df["domain"].value_counts().head(5))

agg_by_city = (
    df.groupby("city")
    .agg(
        people_count=("city", "size"),
        uniq_dom=("domain", "nunique")
    )
    .sort_values("people_count", ascending=False)
    .head(10)
)

print("\nTop cities (agg_by_city):")
print(agg_by_city)

count_by_city = df.groupby("city").size().reset_index(name="count")
print("\ncount_by_city:")
print(count_by_city)


# 7. Експорт результатів (як у завданні)

# 1) Очищений датасет
df.to_csv("uk500_clean.csv", index=False, encoding="utf-8")

# 2) Gmail-користувачі
gmail_users.to_csv("gmail_users.csv", index=False, encoding="utf-8")

# 3) Статистика (TOP-міста і TOP-домени) в окремих вкладках
top_cities = (
    df.groupby("city")
    .size()
    .reset_index(name="users_count")
    .sort_values("users_count", ascending=False)
    .head(10)
)

top_domains = (
    df["domain"]
    .value_counts()
    .head(10)
    .reset_index()
)
top_domains.columns = ["domain", "users_count"]

with pd.ExcelWriter("stats.xlsx") as writer:
    top_cities.to_excel(writer, sheet_name="Top Cities", index=False)
    top_domains.to_excel(writer, sheet_name="Top Domains", index=False)

print("✔ Файли успішно збережено: uk500_clean.csv, gmail_users.csv, stats.xlsx")
