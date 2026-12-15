"""
Synthetic e-commerce dataset generator
--------------------------------------
WeIntern Data Science Internship - Week 1

NOTE: The dataset produced by this script is SYNTHETIC. No real customers,
orders or brands are involved (brand names are fictional, e-mails use the
reserved example.* domains). A fixed random seed makes the output reproducible.

The script first builds a clean "truth" table of orders and then deliberately
damages a copy of it (missing values, duplicates, inconsistent categories,
invalid numbers and dates) so that the cleaning task has realistic work to do.

Usage:
    python scripts/generate_synthetic_dataset.py
Output:
    data/raw/ecommerce_orders_raw.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2025
rng = np.random.default_rng(SEED)

ROOT = Path(__file__).resolve().parents[1]
OUT_FILE = ROOT / "data" / "raw" / "ecommerce_orders_raw.csv"

N_CUSTOMERS = 16000
N_ORDERS = 13800
START, END = pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31")
PIPELINE_FROM = pd.Timestamp("2025-12-26")   # orders after this date are still in the delivery pipeline

# ----------------------------------------------------------------------------
# Master data
# ----------------------------------------------------------------------------
# city, state, region, pincode prefix, relative weight
CITIES = [
    ("Mumbai", "Maharashtra", "West", "400", 11), ("Delhi", "Delhi", "North", "110", 11),
    ("Bengaluru", "Karnataka", "South", "560", 10), ("Hyderabad", "Telangana", "South", "500", 7),
    ("Chennai", "Tamil Nadu", "South", "600", 6.5), ("Kolkata", "West Bengal", "East", "700", 6),
    ("Pune", "Maharashtra", "West", "411", 5.5), ("Ahmedabad", "Gujarat", "West", "380", 4.5),
    ("Jaipur", "Rajasthan", "North", "302", 3.5), ("Lucknow", "Uttar Pradesh", "North", "226", 3.2),
    ("Chandigarh", "Chandigarh", "North", "160", 2.2), ("Bhubaneswar", "Odisha", "East", "751", 2.8),
    ("Patna", "Bihar", "East", "800", 2.5), ("Indore", "Madhya Pradesh", "Central", "452", 3),
    ("Bhopal", "Madhya Pradesh", "Central", "462", 2.2), ("Nagpur", "Maharashtra", "Central", "440", 2.2),
    ("Kochi", "Kerala", "South", "682", 2.6), ("Coimbatore", "Tamil Nadu", "South", "641", 2),
    ("Visakhapatnam", "Andhra Pradesh", "South", "530", 2), ("Surat", "Gujarat", "West", "395", 3),
    ("Vadodara", "Gujarat", "West", "390", 1.8), ("Guwahati", "Assam", "East", "781", 1.6),
    ("Ranchi", "Jharkhand", "East", "834", 1.5), ("Raipur", "Chhattisgarh", "Central", "492", 1.5),
    ("Dehradun", "Uttarakhand", "North", "248", 1.3), ("Noida", "Uttar Pradesh", "North", "201", 3),
    ("Gurugram", "Haryana", "North", "122", 3), ("Thiruvananthapuram", "Kerala", "South", "695", 1.4),
    ("Mysuru", "Karnataka", "South", "570", 1.3), ("Nashik", "Maharashtra", "West", "422", 1.5),
    ("Cuttack", "Odisha", "East", "753", 1.0),
]

# name, category, sub_category, brand (fictional), list price in INR
PRODUCTS = [
    ("Nova 5G Smartphone 128GB", "Electronics", "Mobiles", "Zenix", 18999),
    ("Nova Pro 5G Smartphone 256GB", "Electronics", "Mobiles", "Zenix", 34999),
    ("A10 Smartphone 64GB", "Electronics", "Mobiles", "Velo", 9499),
    ("Book 15 Laptop Core i5", "Electronics", "Laptops", "Aurora", 54999),
    ("Air 14 Student Laptop", "Electronics", "Laptops", "Aurora", 38999),
    ("Wireless Earbuds Pro", "Electronics", "Audio", "Boltix", 1999),
    ("Pulse Bluetooth Speaker", "Electronics", "Audio", "Boltix", 2499),
    ("S2 Fitness Smartwatch", "Electronics", "Wearables", "FitPulse", 3999),
    ("Power Bank 10000mAh", "Electronics", "Accessories", "ChargeMate", 1299),
    ("Tab 10 Android Tablet", "Electronics", "Tablets", "Aurora", 17999),
    ("Wireless Optical Mouse", "Electronics", "Accessories", "Clickr", 699),
    ("Mechanical Gaming Keyboard", "Electronics", "Accessories", "Clickr", 2499),
    ("43-inch 4K Smart TV", "Electronics", "Televisions", "Lumio", 24999),
    ("Dual-Band Wi-Fi Router", "Electronics", "Networking", "Linkra", 1799),
    ("1TB Portable SSD", "Electronics", "Storage", "DataVault", 7499),
    ("Cotton T-Shirt Pack of 3", "Fashion", "Men's Wear", "UrbanLoom", 899),
    ("Slim Fit Denim Jeans", "Fashion", "Men's Wear", "UrbanLoom", 1799),
    ("Formal Cotton Shirt", "Fashion", "Men's Wear", "Crestline", 1299),
    ("Printed Kurti Set", "Fashion", "Women's Wear", "Ethnica", 1499),
    ("Silk Blend Saree", "Fashion", "Women's Wear", "Ethnica", 2999),
    ("Stretch Leggings Pack of 2", "Fashion", "Women's Wear", "Crestline", 699),
    ("Running Shoes", "Fashion", "Footwear", "Stridex", 2799),
    ("Casual Sneakers", "Fashion", "Footwear", "Stridex", 2199),
    ("Genuine Leather Wallet", "Fashion", "Accessories", "Tanori", 799),
    ("Laptop Backpack 30L", "Fashion", "Accessories", "Tanori", 1599),
    ("UV Protection Sunglasses", "Fashion", "Accessories", "Glarely", 1199),
    ("Women's Tote Handbag", "Fashion", "Accessories", "Tanori", 1999),
    ("Non-Stick Cookware Set 5pc", "Home & Kitchen", "Cookware", "HearthPro", 2299),
    ("Digital Air Fryer 4.5L", "Home & Kitchen", "Appliances", "HearthPro", 5999),
    ("Mixer Grinder 750W", "Home & Kitchen", "Appliances", "Spinwell", 3499),
    ("Cotton Double Bedsheet Set", "Home & Kitchen", "Home Furnishing", "SleepNest", 999),
    ("LED Study Desk Lamp", "Home & Kitchen", "Lighting", "Lumio", 899),
    ("Steel Water Bottle 1L", "Home & Kitchen", "Kitchen Storage", "HearthPro", 499),
    ("Cordless Handheld Vacuum", "Home & Kitchen", "Appliances", "Spinwell", 3299),
    ("Electric Kettle 1.5L", "Home & Kitchen", "Appliances", "Spinwell", 1199),
    ("Storage Organizer Set", "Home & Kitchen", "Kitchen Storage", "NestEase", 799),
    ("Blackout Curtains Set of 2", "Home & Kitchen", "Home Furnishing", "SleepNest", 1399),
    ("Vitamin C Face Serum 30ml", "Beauty & Personal Care", "Skincare", "GlowLeaf", 599),
    ("SPF 50 Sunscreen Gel", "Beauty & Personal Care", "Skincare", "GlowLeaf", 449),
    ("Ionic Hair Dryer", "Beauty & Personal Care", "Grooming Appliances", "Sleeka", 1299),
    ("Cordless Beard Trimmer", "Beauty & Personal Care", "Grooming Appliances", "Sleeka", 1499),
    ("Eau de Parfum 100ml", "Beauty & Personal Care", "Fragrance", "Auric", 1299),
    ("Anti-Dandruff Shampoo 650ml", "Beauty & Personal Care", "Haircare", "GlowLeaf", 399),
    ("Gentle Face Wash 100ml", "Beauty & Personal Care", "Skincare", "GlowLeaf", 249),
    ("Electric Toothbrush", "Beauty & Personal Care", "Oral Care", "Sleeka", 1799),
    ("Python Programming for Beginners", "Books", "Technology", "Brightleaf Press", 499),
    ("Practical Data Analysis Handbook", "Books", "Technology", "Brightleaf Press", 699),
    ("Bestselling Fiction Paperback", "Books", "Fiction", "Inkwell House", 349),
    ("Self-Help Paperback", "Books", "Self-Help", "Inkwell House", 299),
    ("Competitive Exam Prep Guide", "Books", "Education", "Brightleaf Press", 899),
    ("Children's Story Book Set", "Books", "Children", "Inkwell House", 599),
    ("Anti-Slip Yoga Mat", "Sports & Fitness", "Yoga", "FlexiFit", 799),
    ("Adjustable Dumbbell Set 10kg", "Sports & Fitness", "Strength", "FlexiFit", 1799),
    ("Badminton Racket Pair", "Sports & Fitness", "Racquet Sports", "Stridex", 1299),
    ("Willow Cricket Bat", "Sports & Fitness", "Cricket", "Stridex", 2499),
    ("Resistance Bands Set", "Sports & Fitness", "Strength", "FlexiFit", 499),
    ("Size 5 Football", "Sports & Fitness", "Football", "Stridex", 899),
    ("Protein Shaker Bottle", "Sports & Fitness", "Accessories", "FlexiFit", 349),
    ("Premium Almonds 1kg", "Grocery & Gourmet", "Dry Fruits", "NutriHarvest", 899),
    ("Green Tea Pack of 100", "Grocery & Gourmet", "Beverages", "LeafCup", 349),
    ("Cold Pressed Olive Oil 1L", "Grocery & Gourmet", "Cooking Essentials", "NutriHarvest", 799),
    ("Dark Chocolate Gift Box", "Grocery & Gourmet", "Snacks", "Cocoa Lane", 499),
    ("Basmati Rice 5kg", "Grocery & Gourmet", "Staples", "NutriHarvest", 749),
    ("Instant Coffee 200g", "Grocery & Gourmet", "Beverages", "LeafCup", 449),
    ("Building Blocks 500 pcs", "Toys & Baby", "Toys", "PlayNest", 1499),
    ("Remote Control Racing Car", "Toys & Baby", "Toys", "PlayNest", 1299),
    ("Baby Diapers Pack of 72", "Toys & Baby", "Baby Care", "TinyTots", 899),
    ("Family Board Game", "Toys & Baby", "Games", "PlayNest", 799),
    ("Plush Teddy Bear", "Toys & Baby", "Toys", "TinyTots", 599),
    ("Kids Jigsaw Puzzle 200pc", "Toys & Baby", "Games", "PlayNest", 399),
]

CAT_WEIGHT = {"Electronics": 22, "Fashion": 24, "Home & Kitchen": 16, "Beauty & Personal Care": 12,
              "Books": 7, "Sports & Fitness": 7, "Grocery & Gourmet": 7, "Toys & Baby": 5}
CATS = list(CAT_WEIGHT)
QTY_DIST = {  # values, probabilities
    "Electronics": ([1, 2, 3], [.93, .06, .01]),
    "Fashion": ([1, 2, 3, 4], [.58, .30, .10, .02]),
    "Home & Kitchen": ([1, 2, 3, 4], [.78, .17, .04, .01]),
    "Beauty & Personal Care": ([1, 2, 3, 4], [.62, .28, .08, .02]),
    "Books": ([1, 2, 3, 4], [.60, .28, .10, .02]),
    "Sports & Fitness": ([1, 2, 3, 4], [.72, .20, .07, .01]),
    "Grocery & Gourmet": ([1, 2, 3, 4, 5], [.45, .30, .15, .08, .02]),
    "Toys & Baby": ([1, 2, 3, 4], [.72, .20, .07, .01]),
}
RETURN_PROB = {"Electronics": .05, "Fashion": .11, "Home & Kitchen": .045, "Beauty & Personal Care": .04,
               "Books": .02, "Sports & Fitness": .05, "Grocery & Gourmet": .02, "Toys & Baby": .04}
MAX_DISCOUNT = {"Grocery & Gourmet": 20, "Books": 25}

MALE_FIRST = ["Aarav", "Vivaan", "Aditya", "Arjun", "Rohan", "Karan", "Rahul", "Amit", "Sanjay", "Vikram",
              "Rajesh", "Suresh", "Manish", "Nikhil", "Siddharth", "Harsh", "Pranav", "Deepak", "Anil", "Gaurav",
              "Mohit", "Ankit", "Varun", "Kunal", "Yash", "Ritesh", "Sachin", "Naveen", "Tarun", "Abhishek"]
FEMALE_FIRST = ["Ananya", "Diya", "Isha", "Priya", "Neha", "Pooja", "Sneha", "Kavya", "Riya", "Meera",
                "Anjali", "Divya", "Shreya", "Nisha", "Swati", "Aditi", "Pallavi", "Rekha", "Sunita", "Lakshmi",
                "Radhika", "Tanvi", "Simran", "Komal", "Bhavna", "Preeti", "Shruti", "Megha", "Jyoti", "Nandini"]
LAST = ["Sharma", "Verma", "Gupta", "Singh", "Patel", "Reddy", "Nair", "Iyer", "Das", "Mishra", "Mehta", "Joshi",
        "Kulkarni", "Banerjee", "Chatterjee", "Rao", "Naidu", "Pillai", "Menon", "Yadav", "Jain", "Agarwal",
        "Bansal", "Kapoor", "Malhotra", "Sinha", "Mahapatra", "Panda", "Behera", "Patnaik", "Sahoo", "Nayak",
        "Rout", "Bhatt", "Desai", "Shah", "Thakur", "Chauhan", "Tiwari", "Pandey"]

# ----------------------------------------------------------------------------
# 1. Customers
# ----------------------------------------------------------------------------
city_df = pd.DataFrame(CITIES, columns=["city", "state", "region", "pin_prefix", "w"])
cust = pd.DataFrame({"cust_idx": np.arange(N_CUSTOMERS)})
cust["customer_id"] = [f"CUST{10001 + i}" for i in cust.cust_idx]
cust["gender"] = rng.choice(["Male", "Female", "Other"], size=N_CUSTOMERS, p=[.52, .47, .01])
firsts = []
for g in cust.gender:
    pool = MALE_FIRST if g == "Male" else FEMALE_FIRST if g == "Female" else MALE_FIRST + FEMALE_FIRST
    firsts.append(pool[rng.integers(len(pool))])
lasts = [LAST[i] for i in rng.integers(len(LAST), size=N_CUSTOMERS)]
cust["customer_name"] = [f"{f} {l}" for f, l in zip(firsts, lasts)]
domains = rng.choice(["example.com", "example.org", "example.net"], size=N_CUSTOMERS)
cust["customer_email"] = [f"{f.lower()}.{l.lower()}{i}@{d}" for i, (f, l, d) in enumerate(zip(firsts, lasts, domains))]
cust["customer_age"] = np.clip(rng.normal(34, 10, N_CUSTOMERS).round(), 18, 68).astype(int)
cust["customer_segment"] = rng.choice(["Standard", "Silver", "Gold", "Platinum"], size=N_CUSTOMERS,
                                      p=[.52, .26, .15, .07])
city_idx = rng.choice(len(city_df), size=N_CUSTOMERS, p=city_df.w / city_df.w.sum())
cust["city"] = city_df.city.to_numpy()[city_idx]
cust["state"] = city_df.state.to_numpy()[city_idx]
cust["region"] = city_df.region.to_numpy()[city_idx]
cust["pincode"] = [city_df.pin_prefix[i] + f"{rng.integers(0, 1000):03d}" for i in city_idx]
tier_factor = cust.customer_segment.map({"Standard": 1.0, "Silver": 1.3, "Gold": 1.7, "Platinum": 2.4}).to_numpy()
propensity = rng.lognormal(0, 0.9, N_CUSTOMERS) * tier_factor
cust_p = propensity / propensity.sum()

# ----------------------------------------------------------------------------
# 2. Orders (one row per order) - dates with trend, seasonality and sale windows
# ----------------------------------------------------------------------------
days = pd.date_range(START, END)
t = np.arange(len(days))
month_factor = {1: 1.05, 2: .90, 3: .95, 4: .95, 5: .98, 6: .95, 7: 1.10, 8: 1.05, 9: 1.00, 10: 1.35, 11: 1.30, 12: 1.10}
w = (1 + 0.35 * t / len(days)) * np.array([month_factor[d.month] for d in days])
w = w * np.where(days.dayofweek >= 5, 1.15, 1.0)
SALE_WINDOWS = [("2025-01-24", "2025-01-26", .35), ("2025-07-10", "2025-07-14", .45),
                ("2025-08-13", "2025-08-15", .25), ("2025-10-15", "2025-10-25", .60),
                ("2025-11-24", "2025-11-30", .45)]
is_sale_day = np.zeros(len(days), bool)
for a, b, bump in SALE_WINDOWS:
    m = (days >= a) & (days <= b)
    w = np.where(m, w * (1 + bump), w)
    is_sale_day |= m
sale_days = set(days[is_sale_day])

order_dates = pd.DatetimeIndex(np.sort(rng.choice(days.to_numpy(), size=N_ORDERS, p=w / w.sum())))
orders = pd.DataFrame({"order_no": np.arange(1, N_ORDERS + 1), "order_date": order_dates})
orders["order_id"] = [f"ORD-2025-{i:06d}" for i in orders.order_no]
orders["cust_idx"] = rng.choice(N_CUSTOMERS, size=N_ORDERS, p=cust_p)
orders["payment_mode"] = rng.choice(["UPI", "Credit Card", "Debit Card", "Net Banking", "Wallet", "Cash on Delivery"],
                                    size=N_ORDERS, p=[.38, .17, .13, .07, .07, .18])
orders["shipping_mode"] = rng.choice(["Standard", "Express", "Same Day"], size=N_ORDERS, p=[.62, .28, .10])
orders["order_channel"] = rng.choice(["Mobile App", "Website", "Mobile Web"], size=N_ORDERS, p=[.55, .30, .15])
n_lines = 1 + (rng.random(N_ORDERS) < 0.04).astype(int)      # ~4 % of orders carry two products

# ----------------------------------------------------------------------------
# 3. Order lines (one row per product in an order)
# ----------------------------------------------------------------------------
lines = orders.loc[orders.index.repeat(n_lines)].reset_index(drop=True)
lines["line_no"] = lines.groupby("order_no").cumcount()
lines = lines.merge(cust, on="cust_idx", how="left")

def category_probs(gender, age):
    wv = np.array([CAT_WEIGHT[c] for c in CATS], float)
    f = dict.fromkeys(CATS, 1.0)
    if gender == "Female":
        f.update({"Fashion": 1.35, "Beauty & Personal Care": 1.6, "Electronics": .85, "Sports & Fitness": .85, "Home & Kitchen": 1.1})
    elif gender == "Male":
        f.update({"Electronics": 1.15, "Sports & Fitness": 1.3, "Fashion": .85, "Beauty & Personal Care": .7})
    if age < 26:
        for k, v in {"Electronics": 1.2, "Books": 1.3, "Fashion": 1.1, "Home & Kitchen": .7, "Toys & Baby": .4}.items():
            f[k] *= v
    elif age <= 40:
        for k, v in {"Toys & Baby": 1.5, "Home & Kitchen": 1.1}.items():
            f[k] *= v
    else:
        for k, v in {"Home & Kitchen": 1.4, "Grocery & Gourmet": 1.5, "Books": 1.1, "Electronics": .9,
                     "Toys & Baby": .8, "Fashion": .9}.items():
            f[k] *= v
    wv = wv * np.array([f[c] for c in CATS])
    return wv / wv.sum()

age_band = pd.cut(lines.customer_age, [0, 25, 40, 100], labels=["a", "b", "c"]).astype(str)
lines["category"] = ""
for (g, ab), idx in lines.groupby([lines.gender, age_band]).groups.items():
    age_rep = {"a": 22, "b": 33, "c": 50}[ab]
    lines.loc[idx, "category"] = rng.choice(CATS, size=len(idx), p=category_probs(g, age_rep))

prod = pd.DataFrame(PRODUCTS, columns=["product_name", "category", "sub_category", "brand", "list_price"])
prod["product_id"] = [f"P{1001 + i}" for i in range(len(prod))]
prod["pop"] = rng.lognormal(0, 0.5, len(prod)) / prod.list_price ** 0.3
alpha = {"Standard": -0.1, "Silver": 0.0, "Gold": 0.15, "Platinum": 0.3}
lines["product_id"] = ""
for (cat, tier), idx in lines.groupby(["category", "customer_segment"]).groups.items():
    sub = prod[prod.category == cat]
    wp = sub["pop"].to_numpy() * (sub.list_price.to_numpy() / sub.list_price.median()) ** alpha[tier]
    lines.loc[idx, "product_id"] = rng.choice(sub.product_id.to_numpy(), size=len(idx), p=wp / wp.sum())
# a second line in the same order must be a different product
first_pid = lines[lines.line_no == 0].set_index("order_no").product_id
same_product = (lines.line_no > 0) & (lines.product_id == lines.order_no.map(first_pid))
for i in lines.index[same_product]:
    options = prod[prod.category == lines.at[i, "category"]].product_id.tolist()
    lines.at[i, "product_id"] = options[(options.index(lines.at[i, "product_id"]) + 1) % len(options)]
lines = lines.merge(prod[["product_id", "product_name", "sub_category", "brand", "list_price"]], on="product_id", how="left")

lines["quantity"] = 1
for cat, (vals, probs) in QTY_DIST.items():
    m = lines.category == cat
    lines.loc[m, "quantity"] = rng.choice(vals, size=m.sum(), p=probs)
price_factor = rng.choice([0.94, 1.0, 1.06], size=len(lines), p=[.2, .6, .2])
lines["unit_price"] = (np.floor(lines.list_price * price_factor / 10) * 10 + 9).astype(float)

disc_vals = np.array([0, 5, 10, 15, 20, 25, 30, 40])
p_normal = np.array([.30, .14, .18, .14, .11, .07, .05, .01])
p_sale = np.array([.10, .08, .14, .18, .20, .15, .12, .03])
on_sale = lines.order_date.isin(sale_days).to_numpy()
disc = np.where(on_sale, rng.choice(disc_vals, size=len(lines), p=p_sale), rng.choice(disc_vals, size=len(lines), p=p_normal))
cap = lines.category.map(MAX_DISCOUNT).fillna(100).to_numpy()
lines["discount_pct"] = np.minimum(disc, cap).astype(float)
lines["total_amount"] = (lines.quantity * lines.unit_price * (1 - lines.discount_pct / 100)).round(2)

# ----------------------------------------------------------------------------
# 4. Delivery status, dates, shipping charge, rating (order level, then copied to lines)
# ----------------------------------------------------------------------------
first_cat = lines[lines.line_no == 0].set_index("order_no").category
o = orders.set_index("order_no")
u = rng.random(N_ORDERS)
ret_p = first_cat.reindex(o.index).map(RETURN_PROB).to_numpy()
cod = (o.payment_mode == "Cash on Delivery").to_numpy()
cancel_p = np.where(cod, .10, .047)
status = np.where(u < cancel_p, "Cancelled", np.where(u < cancel_p + ret_p, "Returned", "Delivered"))
in_pipe = (o.order_date >= PIPELINE_FROM).to_numpy()
pipe_status = rng.choice(["Delivered", "Shipped", "In Transit", "Pending", "Cancelled"], size=N_ORDERS,
                         p=[.30, .25, .27, .10, .08])
status = np.where(in_pipe, pipe_status, status)
status = np.where((~in_pipe) & (rng.random(N_ORDERS) < .002), "Pending", status)
o["delivery_status"] = status

ship_lag = np.where(o.shipping_mode == "Standard", rng.integers(1, 4, N_ORDERS),
                    np.where(o.shipping_mode == "Express", rng.integers(0, 2, N_ORDERS), 0))
transit = np.where(o.shipping_mode == "Standard", rng.choice([3, 4, 5, 6, 7, 8], N_ORDERS, p=[.12, .28, .27, .18, .10, .05]),
                   np.where(o.shipping_mode == "Express", rng.choice([1, 2, 3], N_ORDERS, p=[.35, .45, .20]),
                            rng.choice([0, 1], N_ORDERS, p=[.7, .3])))
late = np.where(o.shipping_mode == "Standard", transit >= 7, np.where(o.shipping_mode == "Express", transit >= 3, transit >= 1))
shipped = ~o.delivery_status.isin(["Cancelled", "Pending"]).to_numpy()
delivered_like = o.delivery_status.isin(["Delivered", "Returned"]).to_numpy()
o["ship_date"] = pd.Series(o.order_date + pd.to_timedelta(ship_lag, "D")).where(shipped).to_numpy()
o["delivery_date"] = pd.Series(o.order_date + pd.to_timedelta(ship_lag + transit, "D")).where(delivered_like).to_numpy()
o["late"] = late
o["delivery_days"] = ship_lag + transit
o = o.reset_index()

lines = lines.merge(o[["order_no", "delivery_status", "ship_date", "delivery_date", "late", "delivery_days"]], on="order_no", how="left")
base_charge = np.where(lines.shipping_mode == "Standard", 0, np.where(lines.shipping_mode == "Express", 49, 99))
small_order = lines.groupby("order_no").total_amount.transform("sum") < 499
lines["shipping_charge"] = base_charge + np.where(small_order, rng.choice([40, 49], len(lines)), 0)
lines.loc[lines.line_no > 0, "shipping_charge"] = 0

review_p = np.where(lines.delivery_status == "Delivered", .55, np.where(lines.delivery_status == "Returned", .80, 0))
has_review = rng.random(len(lines)) < review_p
# slower deliveries earn lower ratings (about -0.14 stars per extra day beyond 2 days)
mean_rating = 4.45 - 0.14 * np.maximum(lines.delivery_days.to_numpy() - 2, 0) - 0.55 * (lines.delivery_status == "Returned").to_numpy()
rating = np.clip(np.round(rng.normal(mean_rating, 0.9)), 1, 5)
lines["rating"] = np.where(has_review, rating, np.nan)

truth = lines[["order_id", "order_date", "ship_date", "delivery_date", "customer_id", "customer_name", "customer_email",
               "customer_age", "gender", "customer_segment", "city", "state", "region", "pincode", "product_id",
               "product_name", "category", "sub_category", "brand", "quantity", "unit_price", "discount_pct",
               "shipping_charge", "total_amount", "payment_mode", "delivery_status", "shipping_mode",
               "order_channel", "rating"]].rename(columns={"gender": "customer_gender"}).reset_index(drop=True)


# ----------------------------------------------------------------------------
# 5. Damage a copy of the data (this becomes the RAW file)
# ----------------------------------------------------------------------------
n = len(truth)
raw = truth.copy()
for c in raw.columns:
    raw[c] = raw[c].astype(object)
NA_TOKENS = ["", "", "", "NA", "N/A", "null", "-", "?"]
injected = {}

def pick(frac, exclude=None):
    m = rng.random(n) < frac
    if exclude is not None:
        m &= ~exclude
    return m

def blank(col, frac, exclude=None, tag=None):
    m = pick(frac, exclude)
    raw.loc[m, col] = rng.choice(NA_TOKENS, size=m.sum())
    injected[tag or f"{col}: missing"] = int(m.sum())
    return m

def variants(col, vmap, frac, tag=None):
    m = pick(frac)
    cnt = 0
    for canon, vs in vmap.items():
        sel = m & (truth[col] == canon).to_numpy()
        if sel.any():
            raw.loc[sel, col] = rng.choice(vs, size=int(sel.sum()))
            cnt += int(sel.sum())
    injected[tag or f"{col}: inconsistent spelling"] = cnt

# --- dates ------------------------------------------------------------------
fmt_k = rng.choice(4, size=n, p=[.86, .09, .04, .01])
patterns = ["%Y-%m-%d", "%d/%m/%Y", "%d-%b-%Y", "%b %d, %Y"]
raw["order_date"] = [ts.strftime(patterns[k]) for ts, k in zip(truth.order_date, fmt_k)]
raw["ship_date"] = [ts.strftime("%Y-%m-%d") if pd.notna(ts) else "" for ts in truth.ship_date]
raw["delivery_date"] = [ts.strftime("%Y-%m-%d") if pd.notna(ts) else "" for ts in truth.delivery_date]
injected["order_date: mixed formats (dd/mm/yyyy, dd-Mon-yyyy, Mon dd, yyyy)"] = int((fmt_k > 0).sum())

bad_dates = ["2025-13-40", "31/02/2025", "N/A", "0000-00-00", "not available", "2025-02-30", "32/01/2025",
             "2052-03-14", "1970-01-01", "2099-12-31"]
m = pick(.0035)
raw.loc[m, "order_date"] = rng.choice(bad_dates, size=m.sum())
injected["order_date: invalid / impossible"] = int(m.sum())

has_del = truth.delivery_date.notna().to_numpy()
m = pick(.004) & has_del
raw.loc[m, "delivery_date"] = [(d - pd.Timedelta(days=int(k))).strftime("%Y-%m-%d")
                               for d, k in zip(truth.order_date[m], rng.integers(1, 21, m.sum()))]
injected["delivery_date: earlier than order_date"] = int(m.sum())
has_ship = truth.ship_date.notna().to_numpy()
m = pick(.003) & has_ship
raw.loc[m, "ship_date"] = [(d - pd.Timedelta(days=int(k))).strftime("%Y-%m-%d")
                           for d, k in zip(truth.order_date[m], rng.integers(1, 6, m.sum()))]
injected["ship_date: earlier than order_date"] = int(m.sum())

# --- identifiers --------------------------------------------------------------
m = pick(.005)
raw.loc[m, "order_id"] = [v.lower() if rng.random() < .5 else v + " " for v in raw.loc[m, "order_id"]]
injected["order_id: lower-case / trailing space"] = int(m.sum())
m_oid = blank("order_id", .0015, tag="order_id: missing")
m_cid = blank("customer_id", .004, tag="customer_id: missing (e-mail still present)")
blank("product_id", .005, tag="product_id: missing (name still present)")

# --- customer attributes --------------------------------------------------------
m = pick(.06)
raw.loc[m, "customer_name"] = [x.upper() if rng.random() < .5 else x.lower() for x in truth.customer_name[m]]
injected["customer_name: upper/lower case"] = int(m.sum())
m = pick(.03)
raw.loc[m, "customer_name"] = ["  " + x + " " for x in raw.loc[m, "customer_name"]]
injected["customer_name: stray spaces"] = int(m.sum())
blank("customer_email", .025, exclude=m_cid)
m = pick(.006, exclude=m_cid)
raw.loc[m, "customer_email"] = [str(x).replace("@", ".") for x in truth.customer_email[m]]
injected["customer_email: invalid format (no @)"] = int(m.sum())
blank("customer_age", .04)
m = pick(.005)
raw.loc[m, "customer_age"] = rng.choice([0, -4, 7, 150, 999], size=m.sum())
injected["customer_age: impossible values"] = int(m.sum())
variants("customer_gender", {"Male": ["M", "male", "MALE", "m"], "Female": ["F", "female", "FEMALE", "f"], "Other": ["other", "O"]}, .12,
         tag="customer_gender: inconsistent labels")
blank("customer_gender", .02)
variants("customer_segment", {k: [k.lower(), k.upper(), k + " "] for k in ["Standard", "Silver", "Gold", "Platinum"]}, .06,
         tag="customer_segment: inconsistent case")
blank("customer_segment", .015)

city_variants = {c: [c.lower(), c.upper()] for c in city_df.city}
city_variants["Bengaluru"] += ["Bangalore", "bangalore"]
city_variants["Gurugram"] += ["Gurgaon", "gurgaon"]
city_variants["Mysuru"] += ["Mysore"]
city_variants["Visakhapatnam"] += ["Vizag"]
city_variants["Thiruvananthapuram"] += ["Trivandrum"]
city_variants["Kochi"] += ["Cochin"]
variants("city", city_variants, .09, tag="city: inconsistent names (Bangalore/Bengaluru, case)")
blank("city", .012)
variants("state", {s: [s.lower(), s.upper()] for s in city_df.state.unique()}, .05, tag="state: inconsistent case")
blank("state", .01)
variants("region", {s: [s.lower(), s.upper(), s + " "] for s in city_df.region.unique()}, .05, tag="region: inconsistent case")
blank("region", .01)
m = pick(.005)
raw.loc[m, "pincode"] = [str(x) + ".0" for x in truth.pincode[m]]
injected["pincode: '.0' suffix"] = int(m.sum())
m = pick(.004)
raw.loc[m, "pincode"] = [str(x)[:5] for x in truth.pincode[m]]
injected["pincode: only 5 digits"] = int(m.sum())
blank("pincode", .02)

# --- product attributes ---------------------------------------------------------
m = pick(.03)
raw.loc[m, "product_name"] = [x.lower() if rng.random() < .5 else x + " " for x in truth.product_name[m]]
injected["product_name: case / trailing space"] = int(m.sum())
cat_variants = {
    "Electronics": ["electronics", "ELECTRONICS", "Electronics ", "Electronic"],
    "Fashion": ["fashion", "FASHION", " Fashion", "Fashion Wear"],
    "Home & Kitchen": ["Home and Kitchen", "home & kitchen", "Home&Kitchen", "HOME & KITCHEN", "Home_Kitchen", "Home Kitchen"],
    "Beauty & Personal Care": ["Beauty and Personal Care", "beauty & personal care", "Beauty", "BEAUTY & PERSONAL CARE", "Beauty & Personal-Care"],
    "Books": ["books", "BOOKS", "Book", "Books "],
    "Sports & Fitness": ["Sports and Fitness", "sports & fitness", "Sports", "SPORTS & FITNESS", "Sports&Fitness"],
    "Grocery & Gourmet": ["Grocery and Gourmet", "grocery & gourmet", "Grocery", "GROCERY & GOURMET"],
    "Toys & Baby": ["Toys and Baby", "toys & baby", "Toys", "TOYS & BABY", "Toys&Baby"],
}
variants("category", cat_variants, .11, tag="category: inconsistent spelling")
blank("category", .01)
subs = {s: [s.lower(), s.upper()] for s in prod.sub_category.unique()}
variants("sub_category", subs, .04, tag="sub_category: inconsistent case")
blank("sub_category", .01)
variants("brand", {b: [b.lower(), b.upper()] for b in prod.brand.unique()}, .04, tag="brand: inconsistent case")
blank("brand", .02)

# --- numeric columns --------------------------------------------------------------
m = pick(.004)
raw.loc[m, "quantity"] = -truth.quantity[m]
injected["quantity: negative"] = int(m.sum())
m2 = pick(.002, exclude=m)
raw.loc[m2, "quantity"] = 0
injected["quantity: zero"] = int(m2.sum())
m3 = pick(.0012, exclude=m | m2)
raw.loc[m3, "quantity"] = rng.choice([50, 100, 500, 999], size=m3.sum())
injected["quantity: extreme outlier"] = int(m3.sum())
blank("quantity", .005)

m = pick(.012)
raw.loc[m, "unit_price"] = [rng.choice([f"₹{p:,.0f}", f"Rs. {p:.0f}", f"INR {p:.0f}"]) for p in truth.unit_price[m]]
injected["unit_price: text with currency symbol"] = int(m.sum())
m = pick(.003)
raw.loc[m, "unit_price"] = 0
injected["unit_price: zero"] = int(m.sum())
m = pick(.0012)
raw.loc[m, "unit_price"] = -truth.unit_price[m]
injected["unit_price: negative"] = int(m.sum())
blank("unit_price", .008)

m = pick(.008)
raw.loc[m, "discount_pct"] = [f"{int(d)}%" for d in truth.discount_pct[m]]
injected["discount_pct: stored as text with % sign"] = int(m.sum())
m = pick(.0025)
raw.loc[m, "discount_pct"] = rng.choice([110, -10, 150], size=m.sum())
injected["discount_pct: out of range"] = int(m.sum())
blank("discount_pct", .03)

blank("shipping_charge", .02)
m = pick(.003)
raw.loc[m, "shipping_charge"] = -np.maximum(truth.shipping_charge[m], 49)
injected["shipping_charge: negative"] = int(m.sum())

m = pick(.02)
gross = truth.quantity * truth.unit_price
mult = rng.choice([10, 0.1, 1.18], size=n)
bad_total = np.where((truth.discount_pct > 0) & (rng.random(n) < .5), gross, truth.total_amount * mult).round(2)
raw.loc[m, "total_amount"] = bad_total[m]
injected["total_amount: does not match qty x price x (1-discount)"] = int(m.sum())
m = pick(.005, exclude=m)
raw.loc[m, "total_amount"] = [f"{x:,.2f}" for x in truth.total_amount[m]]
injected["total_amount: text with thousands separator"] = int(m.sum())
blank("total_amount", .01)

# --- categorical status / payment etc. ----------------------------------------------
variants("payment_mode", {
    "UPI": ["upi", "Upi", "UPI "], "Credit Card": ["credit card", "CREDIT CARD", "CC", "Credit-Card"],
    "Debit Card": ["debit card", "DEBIT CARD", "DC"], "Net Banking": ["netbanking", "Net-Banking", "NET BANKING", "net banking"],
    "Wallet": ["wallet", "WALLET", "E-Wallet"],
    "Cash on Delivery": ["COD", "cod", "Cash On Delivery", "cash on delivery", "Cash-on-Delivery"]}, .14,
    tag="payment_mode: inconsistent labels")
blank("payment_mode", .015)
variants("delivery_status", {
    "Delivered": ["delivered", "DELIVERED", "Deliverd", "Delivered "], "Cancelled": ["cancelled", "CANCELLED", "Canceled", "canceled"],
    "In Transit": ["in transit", "In-Transit", "IN TRANSIT", "intransit"], "Shipped": ["shipped", "SHIPPED"],
    "Pending": ["pending", "PENDING"], "Returned": ["returned", "RETURNED", "Return"]}, .12,
    tag="delivery_status: inconsistent labels / typos")
blank("delivery_status", .008)
variants("shipping_mode", {"Standard": ["standard", "STANDARD", "Std"], "Express": ["express", "EXPRESS", "Express Delivery"],
                           "Same Day": ["same day", "Same-Day", "SAME DAY", "sameday"]}, .08, tag="shipping_mode: inconsistent labels")
blank("shipping_mode", .01)
variants("order_channel", {"Mobile App": ["mobile app", "App", "app", "MOBILE APP"], "Website": ["website", "Web", "WEBSITE", "web"],
                           "Mobile Web": ["mobile web", "m-web", "Mobile-Web"]}, .08, tag="order_channel: inconsistent labels")
blank("order_channel", .01)

rated = truth.rating.notna().to_numpy()
m = pick(.006) & rated
raw.loc[m, "rating"] = rng.choice([0, 6, 7, 10, -1], size=m.sum())
injected["rating: outside 1-5"] = int(m.sum())

# --- duplicates -----------------------------------------------------------------
exact = raw.sample(330, random_state=SEED).copy()
near = raw.drop(exact.index).sample(70, random_state=SEED + 1).copy()
for i in near.index:
    r = near.loc[i]
    if isinstance(r.order_id, str) and rng.random() < .5:
        near.loc[i, "order_id"] = r.order_id.lower()
    if isinstance(r.delivery_status, str):
        near.loc[i, "delivery_status"] = r.delivery_status.upper() if rng.random() < .5 else r.delivery_status.lower()
    if isinstance(r.city, str):
        near.loc[i, "city"] = r.city.upper()
    if isinstance(r.product_name, str):
        near.loc[i, "product_name"] = r.product_name.strip().lower()
injected["duplicate rows (exact copies)"] = len(exact)
injected["duplicate rows (same order, different spelling/case)"] = len(near)

raw = raw.copy()
raw.index = raw.index.astype(float)
adj = exact.copy(); adj.index = adj.index + 0.5
near.index = near.index + 0.5 + rng.random(len(near)) * 0.01   # sits right after its original
rand_pos = adj.sample(frac=.4, random_state=SEED + 2).index
adj = adj.rename(index={i: float(rng.uniform(0, n)) for i in rand_pos})      # some copies appear far away
final = pd.concat([raw, adj, near]).sort_index().reset_index(drop=True)

OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
final.to_csv(OUT_FILE, index=False, encoding="utf-8")

print(f"Rows written: {len(final):,}   Columns: {final.shape[1]}   File: {OUT_FILE}")
print(f"Unique order ids in truth: {truth.order_id.nunique():,}   Customers: {truth.customer_id.nunique():,}")
print("\nInjected data quality issues:")
for k, v in injected.items():
    print(f"  {v:>5}  {k}")
