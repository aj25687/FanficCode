import pandas as pd

FILE = "Library_Data_1.xlsx"   # change this to wherever your workbook is saved
WINDOWS = [12, 24, 36]         # compare books over their first 12 / 24 / 36 months

# name, words that must be in the title, words that must NOT be in the title, category, author group,
# and whether it came out recently enough for "months since release" to make sense (False for old books)
# Double-check the categories. I left "check" where I wasn't sure.
BOOKS = [
    ("Red, White & Royal Blue",   r"red,? white",           r"rojo",                    "M/M",   "McQuiston", True),
    ("One Last Stop",             r"one last stop",         None,                       "F/F",   "McQuiston", True),
    ("I Kissed Shara Wheeler",    r"shara wheeler",         None,                       "F/F",   "McQuiston", True),
    ("Boyfriend Material",        r"boyfriend material",    r"husband material",        "M/M",   "Hall", True),
    ("Mortal Follies",            r"mortal follies",        None,                       "check", "Hall", True),
    ("Simon vs. the Homo Sapiens Agenda", r"simon vs",      None,                       "M/M",   "Albertalli", True),
    ("Leah on the Offbeat",       r"leah on the offbeat",   None,                       "F/F",   "Albertalli", True),
    ("Imogen, Obviously",         r"imogen, obviously",     None,                       "check", "Albertalli", True),
    ("Heartstopper Vol. 1",       r"heartstopper\W+volume 1\b", r"yearbook",            "M/M",   "Oseman", True),
    ("Loveless",                  r"^loveless",             None,                       "check", "Oseman", True),
    ("Radio Silence",             r"radio silence",         None,                       "check", "Oseman", True),
    ("Heated Rivalry",            r"heated rivalry",        r"game changers collection", "M/M",  "Other", True),
    ("The Price of Salt",         r"price of salt|^carol",  None,                       "F/F",   "Other", False),
    ("The Love Hypothesis",       r"love hypothesis",       r"love on the brain",       "F/M",   "Other", True),
    ("Beach Read",                r"beach read",            None,                       "F/M",   "Other", True),
]

# ---- load and clean ----
df = pd.read_excel(FILE, sheet_name="Seattle")
df["MaterialType"] = df["MaterialType"].str.upper()                       # "Ebook" and "EBOOK" are the same thing
df = df[df["MaterialType"].isin(["BOOK", "EBOOK", "AUDIOBOOK"])]          # drop DVDs, soundtracks, music
df["month"] = df["CheckoutYear"].astype(int) * 12 + df["CheckoutMonth"].astype(int)  # one number per month
last_data_month = df["month"].max()

title = df["Title"].str.lower()
by_month = {}   # book -> checkouts per month since its first month (month 0 = first month)
by_year = {}    # book -> checkouts per calendar year
summary = []

for name, include, exclude, category, author, recent in BOOKS:
    match = title.str.contains(include, regex=True)
    if exclude:
        match &= ~title.str.contains(exclude, regex=True)
    book = df[match]

    # total checkouts per month, with 0 for months nobody checked it out
    monthly = book.groupby("month")["Checkouts"].sum()
    first = monthly.index.min()
    monthly = monthly.reindex(range(first, last_data_month + 1), fill_value=0)

    # old books (like The Price of Salt) are skipped here since "months since release" doesn't apply
    if recent:
        monthly.index = monthly.index - first
        by_month[name] = monthly

    by_year[name] = book.groupby("CheckoutYear")["Checkouts"].sum()

    row = {
        "Book": name,
        "Category": category,
        "Author group": author,
        "First month in data": f"{(first - 1) // 12}-{(first - 1) % 12 + 1:02d}",
        "Months of data": len(monthly),
        "Total checkouts": int(book["Checkouts"].sum()),
    }
    for n in WINDOWS:
        enough = len(monthly) >= n and recent
        row[f"First {n} months"] = int(monthly.iloc[:n].sum()) if enough else None
    summary.append(row)

# ---- save results ----
summary = pd.DataFrame(summary)
summary.to_csv("seattle_summary.csv", index=False)

pd.DataFrame(by_month).rename_axis("Months since first checkout").to_csv("seattle_months_since_release.csv")
pd.DataFrame(by_year).rename_axis("Year").to_csv("seattle_by_year.csv")

print(summary.to_string(index=False))
print("\nSaved: seattle_summary.csv, seattle_months_since_release.csv, seattle_by_year.csv")
