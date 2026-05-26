"""
Bajaj Finserv Health - Python Challenge
Candidate : Dev Gautam
Reg No    : 0827CS231075
Email     : devgautam230261@acropolis.in
"""

import requests
import pandas as pd
import pdfplumber
import io
import re
import time
from datetime import datetime

# ─────────────────────────────────────────────
#  CANDIDATE DETAILS
# ─────────────────────────────────────────────
REG_NO   = "0827CS231075"
NAME     = "Dev Gautam"
EMAIL_ID = "devgautam230261@acropolis.in"


# ═════════════════════════════════════════════
#  SECTION 1 : PYTHON  (Q1 – Q5)
# ═════════════════════════════════════════════

# ─── STEP 0 : Fetch PDF from API and build DataFrame ───────────────────────

def fetch_dataframe() -> pd.DataFrame:
    print("\n[STEP 0] Fetching dataset URL from API...")
    api_url = "https://bfhldevapigw.healthrx.co.in/memgraph-visualization/get-dataset"
    resp = requests.get(api_url, timeout=30)
    resp.raise_for_status()
    json_data = resp.json()
    drive_url = json_data["data"]["url"]
    print(f"  Drive URL: {drive_url}")

    # Convert Google Drive view link → direct download link
    file_id_match = re.search(r"/d/([a-zA-Z0-9_-]+)", drive_url)
    if not file_id_match:
        raise ValueError(f"Cannot extract file ID from: {drive_url}")
    file_id = file_id_match.group(1)
    download_url = f"https://drive.google.com/uc?export=download&id={file_id}"
    print(f"  Downloading PDF from: {download_url}")

    pdf_resp = requests.get(download_url, timeout=60)
    pdf_resp.raise_for_status()
    pdf_bytes = pdf_resp.content
    print(f"  PDF downloaded: {len(pdf_bytes)} bytes")

    # Extract tables from all PDF pages
    all_rows = []
    header = None
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page_num, page in enumerate(pdf.pages):
            tables = page.extract_tables()
            for table in tables:
                if not table:
                    continue
                if header is None:
                    header = [str(h).strip() if h else f"col_{i}"
                              for i, h in enumerate(table[0])]
                    data_rows = table[1:]
                else:
                    # Skip header row if it repeats
                    data_rows = table[1:] if table[0] == header or \
                        [str(c).strip() if c else "" for c in table[0]] == header \
                        else table
                for row in data_rows:
                    if any(cell for cell in row):
                        all_rows.append(row)

    if not all_rows or header is None:
        raise ValueError("No tabular data found in the PDF.")

    df = pd.DataFrame(all_rows, columns=header)
    print(f"  Extracted {len(df)} rows, columns: {list(df.columns)}")

    # ── Data Transformation ──────────────────────────────────────────────────
    # Normalise column names to lowercase/snake_case for safety
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Detect likely column names (flexible)
    col_map = {}
    for col in df.columns:
        if "order" in col and "date" in col:
            col_map["order_date"] = col
        elif "qty" in col or "quantity" in col:
            col_map["quantity"] = col
        elif "price" in col and "unit" in col:
            col_map["price_per_unit"] = col
        elif "category" in col:
            col_map["category"] = col
        elif "region" in col:
            col_map["region"] = col
        elif "status" in col:
            col_map["status"] = col
        elif "customer" in col and "id" in col:
            col_map["customer_id"] = col
        elif "product" in col:
            col_map["product"] = col

    df.rename(columns={v: k for k, v in col_map.items()}, inplace=True)

    # Convert types
    if "order_date" in df.columns:
        df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
    if "quantity" in df.columns:
        df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    if "price_per_unit" in df.columns:
        df["price_per_unit"] = pd.to_numeric(df["price_per_unit"], errors="coerce")

    df["total_sales"] = df["quantity"] * df["price_per_unit"]
    print("  DataFrame ready.\n")
    return df


df = fetch_dataframe()
print(df.head())
print()


# ─── Q1 ──────────────────────────────────────────────────────────────────────
# Difference: Electronics/North/Delivered  vs  Furniture/South/Delivered
delivered = df[df["status"].str.strip().str.lower() == "delivered"]

elec_north = delivered[
    (delivered["category"].str.strip().str.lower() == "electronics") &
    (delivered["region"].str.strip().str.lower() == "north")
]["total_sales"].sum()

furn_south = delivered[
    (delivered["category"].str.strip().str.lower() == "furniture") &
    (delivered["region"].str.strip().str.lower() == "south")
]["total_sales"].sum()

q1 = int(elec_north - furn_south)
print(f"Q1 = {q1}")


# ─── Q2 ──────────────────────────────────────────────────────────────────────
q2 = int((df["customer_id"].str.strip() == "C001").sum())
print(f"Q2 = {q2}")


# ─── Q3 ──────────────────────────────────────────────────────────────────────
electronics_df = df[df["category"].str.strip().str.lower() == "electronics"]
q3 = str(electronics_df.loc[electronics_df["price_per_unit"].idxmax(), "product"])
print(f"Q3 = {q3}")


# ─── Q4 ──────────────────────────────────────────────────────────────────────
may_2024 = df[
    (df["order_date"].dt.year == 2024) &
    (df["order_date"].dt.month == 5)
]
q4 = round(float(may_2024["quantity"].mean()), 2)
print(f"Q4 = {q4}")


# ─── Q5 ──────────────────────────────────────────────────────────────────────
# Longest subarray with sum == k  (prefix-sum + hash map approach)
# NOTE: The critical edge case is when the prefix_sum itself equals k
# (i.e., the subarray starts from index 0). We seed the map with {0: -1}
# so that prefix_sum - k == 0 is handled correctly.
def q5_function(nums, k):
    prefix_map = {0: -1}   # <-- critical edge-case: subarray starting at index 0
    prefix_sum = 0
    answer = 0
    for i, num in enumerate(nums):
        prefix_sum += num
        needed = prefix_sum - k
        if needed in prefix_map:
            length = i - prefix_map[needed]
            if length > answer:
                answer = length
        # Only store FIRST occurrence to maximise subarray length
        if prefix_sum not in prefix_map:
            prefix_map[prefix_sum] = i
    return int(answer)


# Verification
assert q5_function([1, -1, 5, -2, 3], 3)    == 4
assert q5_function([-2, -1, 2, 1], 1)        == 2
assert q5_function([1, 2, 3, -3, 4], 3)      == 2
assert q5_function([5, -1, 2, 3, -2, 2], 4)  == 2
print("Q5 test cases: all passed")

q5 = q5_function(
    nums=[1 if i * i == 0 or (i - (7 - 1)) ** 2 == 0 else 0 for i in range(7)],
    k=2
)
print(f"Q5 = {q5}")


# ═════════════════════════════════════════════
#  SECTION 2 : SQL / DATA CLEANING  (Q6 – Q10)
# ═════════════════════════════════════════════

raw_data = [
    [1,  "Alice",   "CSE",              "85",    "2024-03-01", "21"],
    [2,  "Bob",     "ECE",              "78",    "2024-03-02", "22"],
    [3,  "Charlie", "ece ",             "92*",   "2024-03-01", "twenty"],
    [4,  "David",   "ME",               "AB",    "2024/03/03", "23"],
    [5,  "Eva",     "ECE",              "-",     "2024-03-02", None],
    [6,  "Frank",   " CSE",             "75",    "03-04-2024", "24"],
    [7,  "Grace",   "Mechanical",       "90",    "2024-03-03", "25"],
    [8,  "Hannah",  "ECE",              "92",    "2024-03-02", "22"],
    [9,  "Ian",     "Computer Science", "105",   "2024-03-05", "21"],
    [10, "Julia",   "ME ",              "88 ",   "2024-03-03", " 23"],
    [11, "Kevin",   "IT",               "95",    "2024-03-06", "26"],
    [12, "Laura",   "IT",               None,    "2024-03-06", "27"],
    [13, "Mike",    "ECE",              "85abc", "2024-03-02", "twenty two"],
    [14, "Nina",    "IT",               "78",    "2024-13-06", "28"],
    [15, "Oscar",   "C.S.E",            "85",    "2024-03-01", "21"],
]

sdf = pd.DataFrame(
    raw_data,
    columns=["student_id", "name", "department", "marks", "exam_date", "age"]
)


# ── Cleaning helpers ──────────────────────────────────────────────────────────

def standardise_dept(d):
    if pd.isna(d):
        return None
    d = str(d).strip()
    if d in ("CSE", "C.S.E", "Computer Science"):
        return "CSE"
    if d.upper() == "ECE":        # handles 'ece', 'ece ', 'ECE'
        return "ECE"
    if d in ("ME", "Mechanical"):  # handles 'ME ', 'ME', 'Mechanical'
        return "ME"
    return d                       # 'IT' stays 'IT'


def clean_marks(m):
    if pd.isna(m):
        return None
    m = str(m).strip()
    match = re.match(r"^(\d+)", m)
    if not match:
        return None
    val = int(match.group(1))
    return None if val > 100 else val


def clean_age(a):
    if pd.isna(a):
        return None
    try:
        return int(str(a).strip())
    except (ValueError, TypeError):
        return None


def clean_date(d):
    if pd.isna(d):
        return None
    d = str(d).strip()
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", d):
        return None
    try:
        datetime.strptime(d, "%Y-%m-%d")
        return d
    except ValueError:
        return None


sdf["dept_std"]    = sdf["department"].apply(standardise_dept)
sdf["marks_clean"] = sdf["marks"].apply(clean_marks)
sdf["age_clean"]   = sdf["age"].apply(clean_age)
sdf["date_clean"]  = sdf["exam_date"].apply(clean_date)


# ─── Q6 ──────────────────────────────────────────────────────────────────────
q6_avg = sdf[sdf["marks_clean"].notna()].groupby("dept_std")["marks_clean"].mean()
q6 = str(q6_avg.idxmax())
print(f"Q6 = {q6}")


# ─── Q7 ──────────────────────────────────────────────────────────────────────
q7_sorted = (
    sdf[sdf["marks_clean"].notna()]
    .sort_values(["marks_clean", "student_id"], ascending=[False, True])
    .reset_index(drop=True)
)
q7 = str(q7_sorted.iloc[1]["name"])
print(f"Q7 = {q7}")


# ─── Q8 ──────────────────────────────────────────────────────────────────────
q8_grp = (
    sdf[sdf["age_clean"].notna()]
    .groupby("dept_std")
    .agg(avg_age=("age_clean", "mean"))
    .reset_index()
    .sort_values(["avg_age", "dept_std"], ascending=[False, True])
)
q8 = str(q8_grp.iloc[0]["dept_std"])
print(f"Q8 = {q8}")


# ─── Q9 ──────────────────────────────────────────────────────────────────────
error_count = 0
for val in sdf["marks"]:
    try:
        if val is None:
            raise ValueError
        int(val)
    except (ValueError, TypeError):
        error_count += 1

first_four_digits = int("0827")          # first 4 digits of reg no 0827CS231075
q9 = float(error_count + first_four_digits)
print(f"Q9 = {q9}  (errors={error_count} + {first_four_digits})")


# ─── Q10 ─────────────────────────────────────────────────────────────────────
q10_df = sdf[
    sdf["marks_clean"].notna() &
    sdf["age_clean"].notna() &
    sdf["date_clean"].notna() &
    (sdf["dept_std"] == "CSE")
]
q10 = str(len(q10_df))
print(f"Q10 = {q10}")


# ═════════════════════════════════════════════
#  SECTION 3 : API SUBMISSION
# ═════════════════════════════════════════════

python_ans   = {"q1": q1, "q2": q2, "q3": q3, "q4": q4, "q5": q5}
data_answers = {"q6": q6, "q7": q7, "q8": q8, "q9": q9, "q10": q10}

print("\n[SUBMISSION] Answers to submit:")
print("  Python :", python_ans)
print("  SQL    :", data_answers)

url     = "https://bfhldevapigw.healthrx.co.in/memgraph-visualization/get_linkage"
headers = {
    "Content-Type": "application/json",
    "Accept":       "application/json",
}
payload = {
    "reg_no":   REG_NO,
    "name":     NAME,
    "email_id": EMAIL_ID,
    "answer_1": str(python_ans),
    "answer_2": str(data_answers),
}

MAX_RETRIES = 4
RETRY_DELAY = 2   # seconds

for attempt in range(1, MAX_RETRIES + 2):   # 1 original + 4 retries
    print(f"\n[SUBMIT] Attempt {attempt}...")
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=30)
        print(f"  Status Code : {response.status_code}")
        try:
            print(f"  Response    : {response.json()}")
        except Exception:
            print(f"  Response    : {response.text}")

        if response.status_code == 200:
            print("\n✅ Submission successful!")
            break
        else:
            if attempt <= MAX_RETRIES:
                print(f"  Retrying in {RETRY_DELAY}s...")
                time.sleep(RETRY_DELAY)
            else:
                print("\n❌ All retry attempts exhausted.")
    except requests.exceptions.RequestException as e:
        print(f"  Network error: {e}")
        if attempt <= MAX_RETRIES:
            print(f"  Retrying in {RETRY_DELAY}s...")
            time.sleep(RETRY_DELAY)
        else:
            print("\n❌ All retry attempts exhausted.")
