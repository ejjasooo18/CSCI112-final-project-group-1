"""
CERTIFICATE OF AUTHORSHIP
Aurelio, Lucas John F., 230543
Aw, Bruce Sebastian, 245129
Jaso, Elijem Timothy, 233252
Kawamura, Takayuki, 253074
Noscal, Angelo Dione, 224532
Dec 2, 2026

I/we certify that this submission complies with the DISCS Academic Integrity
Policy and the specifications of this course requirement.

If I/we have discussed my/our Python language code with anyone other than
my/our instructor(s), my/our groupmate(s), the teaching assistant(s),
the extent of each discussion has been clearly noted along with a proper
citation in the comments of my/our program.

If any Python language code or documentation used in my/our program
was obtained from another source, either modified or unmodified, such as a
textbook, website, GenAI tool, or another individual, the extent of its use has been
clearly noted along with a proper citation in the comments of my/our program.
"""

# ---------------------------------------------------------------------------
# load_data.py
#
# Reads the nine Olist CSV files, transforms them into the eight entity types
# described in Section 4.3 of the report, and writes them into the
# olist_marketplace table.
#
# Transformations applied (Section 4.3):
#   - Customers are grouped by customer_unique_id (one CUSTOMER per person),
#     using the location from their most recent order.
#   - ORDER items copy the customer's unique id, city, and state, the score of
#     the most recent review, a purchase_month (YYYY-MM), and days_late
#     (only when the order was delivered after its estimated date).
#   - ITEM and PRODUCT items carry the English category name.
#   - ITEM / PAYMENT / REVIEW entity_ids are "<order_id>-<number>".
#   - ZIP code prefixes are stored as 5-character strings (leading zeros).
#   - Geolocation is reduced to one item per ZIP code prefix.
#   - Missing values are omitted from the item (never stored as "").
#   - Numbers are stored with Decimal.
#
# Usage:
#   python load_data.py --dry-run          # build items only, no AWS calls
#   python load_data.py                    # load everything
#   python load_data.py --only ORDER ITEM  # load selected entity types
#   python load_data.py --restart          # ignore saved progress
#
# If the Learner Lab session expires mid-load, update your AWS credentials and
# run the same command again: it resumes from load_progress.json.
# ---------------------------------------------------------------------------

import argparse
import json
import os
import time
from decimal import Decimal

import pandas as pd
import boto3
from botocore.exceptions import ClientError

from config import REGION, TABLE_NAME, DATA_DIR

PROGRESS_FILE = "load_progress.json"
CHUNK_SIZE = 5000  # items written between progress saves

# Order in which entity types are loaded
ENTITY_TYPES = ["GEOLOCATION", "SELLER", "PRODUCT", "CUSTOMER",
                "ORDER", "ITEM", "PAYMENT", "REVIEW"]

CSV_FILES = {
    "orders": "olist_orders_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "translation": "product_category_name_translation.csv",
}


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def read_csv(data_dir, key):
    """Read a CSV with every column as text so nothing is silently converted
    (e.g. ZIP prefixes keep their digits exactly as written)."""
    path = os.path.join(data_dir, CSV_FILES[key])
    return pd.read_csv(path, dtype=str, encoding="utf-8-sig")


def is_missing(value):
    """True for NaN, None, or blank text."""
    return value is None or (isinstance(value, float) and pd.isna(value)) \
        or (isinstance(value, str) and value.strip() == "")


def to_number(value):
    """Convert text such as '29.99' or '4' to Decimal (DynamoDB number)."""
    return Decimal(str(value).strip())


def zip5(value):
    """Restore leading zeros: '3149' -> '03149' (DR-17)."""
    return str(value).strip().zfill(5)


def make_item(**attributes):
    """Build a DynamoDB item, leaving out any attribute that is missing
    (DR-18). Missing attributes also keep the item out of sparse GSIs."""
    return {name: value for name, value in attributes.items() if not is_missing(value)}


def text(value):
    """Clean text value, or None if missing."""
    return None if is_missing(value) else str(value).strip()


def number(value):
    """Decimal value, or None if missing."""
    return None if is_missing(value) else to_number(value)


# ---------------------------------------------------------------------------
# Build the items for each entity type
# ---------------------------------------------------------------------------
def build_items(data_dir):
    """Return a dict: entity_type -> list of items, in a fixed order so that
    a stopped load can resume from the same position."""
    print("Reading CSV files...")
    orders = read_csv(data_dir, "orders")
    customers = read_csv(data_dir, "customers")
    order_items = read_csv(data_dir, "items")
    payments = read_csv(data_dir, "payments")
    reviews = read_csv(data_dir, "reviews")
    products = read_csv(data_dir, "products")
    sellers = read_csv(data_dir, "sellers")
    geolocation = read_csv(data_dir, "geolocation")
    translation = read_csv(data_dir, "translation")

    items = {}

    # ---- Category translation (merged into PRODUCT and ITEM, DR-10) --------
    to_english = dict(zip(translation["product_category_name"],
                          translation["product_category_name_english"]))

    def english_category(portuguese):
        # Categories without a translation keep their Portuguese name
        if is_missing(portuguese):
            return None
        return to_english.get(portuguese, portuguese)

    # ---- GEOLOCATION: one item per ZIP prefix ------------------------------
    geolocation["zip"] = geolocation["geolocation_zip_code_prefix"].map(zip5)
    geolocation["lat"] = geolocation["geolocation_lat"].astype(float)
    geolocation["lng"] = geolocation["geolocation_lng"].astype(float)
    grouped = geolocation.groupby("zip").agg(
        lat=("lat", "mean"),
        lng=("lng", "mean"),
        # most common city/state spelling for the prefix
        city=("geolocation_city", lambda s: s.value_counts().index[0]),
        state=("geolocation_state", lambda s: s.value_counts().index[0]),
    ).reset_index().sort_values("zip")
    items["GEOLOCATION"] = [
        make_item(
            entity_id=row.zip,
            entity_type="GEOLOCATION",
            geolocation_lat=Decimal(str(round(row.lat, 6))),
            geolocation_lng=Decimal(str(round(row.lng, 6))),
            geolocation_city=text(row.city),
            geolocation_state=text(row.state),
        )
        for row in grouped.itertuples(index=False)
    ]

    # ---- SELLER -------------------------------------------------------------
    items["SELLER"] = [
        make_item(
            entity_id=row.seller_id,
            entity_type="SELLER",
            seller_id=row.seller_id,
            seller_zip_code_prefix=zip5(row.seller_zip_code_prefix),
            seller_city=text(row.seller_city),
            seller_state=text(row.seller_state),
        )
        for row in sellers.sort_values("seller_id").itertuples(index=False)
    ]

    # ---- PRODUCT ------------------------------------------------------------
    product_category = {}  # product_id -> English category (used by ITEM)
    product_items = []
    for row in products.sort_values("product_id").itertuples(index=False):
        category_en = english_category(row.product_category_name)
        product_category[row.product_id] = category_en
        product_items.append(make_item(
            entity_id=row.product_id,
            entity_type="PRODUCT",
            product_id=row.product_id,
            product_category_name=text(row.product_category_name),
            product_category_name_english=category_en,
            product_photos_qty=number(row.product_photos_qty),
            product_weight_g=number(row.product_weight_g),
            product_length_cm=number(row.product_length_cm),
            product_height_cm=number(row.product_height_cm),
            product_width_cm=number(row.product_width_cm),
        ))
    items["PRODUCT"] = product_items

    # ---- Join each order with its customer row -------------------------------
    customers["customer_zip_code_prefix"] = customers["customer_zip_code_prefix"].map(zip5)
    order_customer = orders.merge(customers, on="customer_id", how="left")

    # ---- CUSTOMER: one per customer_unique_id, location of latest order -----
    latest = (order_customer
              .sort_values(["customer_unique_id", "order_purchase_timestamp"])
              .groupby("customer_unique_id")
              .tail(1)
              .sort_values("customer_unique_id"))
    items["CUSTOMER"] = [
        make_item(
            entity_id=row.customer_unique_id,
            entity_type="CUSTOMER",
            customer_unique_id=row.customer_unique_id,
            customer_zip_code_prefix=row.customer_zip_code_prefix,
            customer_city=text(row.customer_city),
            customer_state=text(row.customer_state),
        )
        for row in latest.itertuples(index=False)
    ]

    # ---- Number the reviews of each order (oldest = 1) -------------------
    reviews = reviews.sort_values(
        ["order_id", "review_creation_date", "review_answer_timestamp", "review_id"])
    reviews["review_number"] = reviews.groupby("order_id").cumcount() + 1
    # score of the most recent review of each order (copied onto ORDER)
    latest_score = reviews.groupby("order_id").tail(1).set_index("order_id")["review_score"]

    # ---- ORDER --------------------------------------------------------------
    order_list = []
    for row in order_customer.sort_values("order_id").itertuples(index=False):
        # days_late is only stored when the order arrived after the
        # estimated delivery date (sparse attribute for delayed-orders-index)
        days_late = None
        if not is_missing(row.order_delivered_customer_date):
            delivered = pd.Timestamp(row.order_delivered_customer_date).normalize()
            estimated = pd.Timestamp(row.order_estimated_delivery_date).normalize()
            delay = (delivered - estimated).days
            if delay > 0:
                days_late = Decimal(delay)

        order_list.append(make_item(
            entity_id=row.order_id,
            entity_type="ORDER",
            order_id=row.order_id,
            customer_id=row.customer_id,
            customer_unique_id=text(row.customer_unique_id),
            order_status=text(row.order_status),
            order_purchase_timestamp=text(row.order_purchase_timestamp),
            purchase_month=row.order_purchase_timestamp[:7],
            order_approved_at=text(row.order_approved_at),
            order_delivered_carrier_date=text(row.order_delivered_carrier_date),
            order_delivered_customer_date=text(row.order_delivered_customer_date),
            order_estimated_delivery_date=text(row.order_estimated_delivery_date),
            customer_city=text(row.customer_city),
            customer_state=text(row.customer_state),
            days_late=days_late,
            review_score=number(latest_score.get(row.order_id)),
        ))
    items["ORDER"] = order_list

    # ---- ITEM (order line items) -------------------------------------------
    items["ITEM"] = [
        make_item(
            entity_id=f"{row.order_id}-{row.order_item_id}",
            entity_type="ITEM",
            order_id=row.order_id,
            order_item_id=number(row.order_item_id),
            product_id=row.product_id,
            seller_id=row.seller_id,
            product_category_name_english=product_category.get(row.product_id),
            shipping_limit_date=text(row.shipping_limit_date),
            price=number(row.price),
            freight_value=number(row.freight_value),
        )
        for row in order_items.sort_values(["order_id", "order_item_id"]).itertuples(index=False)
    ]

    # ---- PAYMENT ------------------------------------------------------------
    items["PAYMENT"] = [
        make_item(
            entity_id=f"{row.order_id}-{row.payment_sequential}",
            entity_type="PAYMENT",
            order_id=row.order_id,
            payment_sequential=number(row.payment_sequential),
            payment_type=text(row.payment_type),
            payment_installments=number(row.payment_installments),
            payment_value=number(row.payment_value),
        )
        for row in payments.sort_values(["order_id", "payment_sequential"]).itertuples(index=False)
    ]

    # ---- REVIEW -------------------------------------------------------------
    items["REVIEW"] = [
        make_item(
            entity_id=f"{row.order_id}-{row.review_number}",
            entity_type="REVIEW",
            order_id=row.order_id,
            review_id=row.review_id,
            review_score=number(row.review_score),
            review_comment_title=text(row.review_comment_title),
            review_comment_message=text(row.review_comment_message),
            review_creation_date=text(row.review_creation_date),
            review_answer_timestamp=text(row.review_answer_timestamp),
        )
        for row in reviews.itertuples(index=False)
    ]

    return items


# ---------------------------------------------------------------------------
# Writing to DynamoDB with resumable progress
# ---------------------------------------------------------------------------
def load_progress(restart):
    if restart or not os.path.exists(PROGRESS_FILE):
        return {}
    with open(PROGRESS_FILE) as f:
        return json.load(f)


def save_progress(progress):
    with open(PROGRESS_FILE, "w") as f:
        json.dump(progress, f, indent=2)


def write_entity(table, entity_type, entity_items, progress):
    """Write one entity type in chunks, saving progress after each chunk."""
    start = progress.get(entity_type, 0)
    total = len(entity_items)
    if start >= total:
        print(f"{entity_type}: already loaded ({total:,} items), skipping")
        return

    print(f"{entity_type}: writing items {start:,} to {total:,}...")
    began = time.time()
    for chunk_start in range(start, total, CHUNK_SIZE):
        chunk = entity_items[chunk_start:chunk_start + CHUNK_SIZE]
        # batch_writer groups puts into BatchWriteItem calls of 25 and
        # automatically retries any unprocessed items.
        with table.batch_writer(overwrite_by_pkeys=["entity_id", "entity_type"]) as batch:
            for item in chunk:
                batch.put_item(Item=item)
        progress[entity_type] = chunk_start + len(chunk)
        save_progress(progress)
        print(f"  {progress[entity_type]:,}/{total:,} "
              f"({time.time() - began:.0f}s elapsed)")


def print_summary(items):
    print("\nItems per entity type:")
    for entity_type in ENTITY_TYPES:
        print(f"  {entity_type:<12} {len(items[entity_type]):>9,}")
    print(f"  {'TOTAL':<12} {sum(len(v) for v in items.values()):>9,}")


def main():
    parser = argparse.ArgumentParser(description="Load the Olist dataset into DynamoDB.")
    parser.add_argument("--data-dir", default=DATA_DIR, help="folder with the CSV files")
    parser.add_argument("--only", nargs="+", choices=ENTITY_TYPES,
                        help="load only these entity types")
    parser.add_argument("--dry-run", action="store_true",
                        help="build and count the items without writing to AWS")
    parser.add_argument("--restart", action="store_true",
                        help="ignore load_progress.json and start from the beginning")
    args = parser.parse_args()

    items = build_items(args.data_dir)
    print_summary(items)

    if args.dry_run:
        sample = items["ORDER"][0]
        print("\nSample ORDER item:")
        for key, value in sample.items():
            print(f"  {key}: {value}")
        return

    table = boto3.resource("dynamodb", region_name=REGION).Table(TABLE_NAME)
    progress = load_progress(args.restart)

    try:
        for entity_type in (args.only or ENTITY_TYPES):
            write_entity(table, entity_type, items[entity_type], progress)
    except ClientError as error:
        code = error.response["Error"]["Code"]
        if code in ("ExpiredTokenException", "UnrecognizedClientException"):
            print("\nAWS credentials expired. Copy fresh credentials from the "
                  "Learner Lab, then run the same command again to resume.")
            return
        raise

    print("\nDone. All selected entity types are loaded.")


if __name__ == "__main__":
    main()