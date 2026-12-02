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
# create_table.py
#
# Creates the single DynamoDB table "olist_marketplace" described in
# Section 4 of the report:
#   - Base table key: entity_id (partition key) + entity_type (sort key)
#   - Nine Global Secondary Indexes (Table 9)
#
# Usage:
#   python create_table.py              # create the table
#   python create_table.py --recreate   # delete the existing table first
# ---------------------------------------------------------------------------

import argparse

import boto3
from botocore.exceptions import ClientError

from config import (
    REGION, TABLE_NAME,
    CUSTOMER_INDEX, ORDER_INDEX, STATUS_DATE_INDEX, MONTH_INDEX,
    DELAYED_ORDERS_INDEX, STATE_INDEX, SELLER_INDEX, CATEGORY_INDEX,
    REVIEW_SCORE_INDEX,
)

# ---------------------------------------------------------------------------
# 1. Attribute definitions
#    Every attribute used as a key in the base table or in a GSI must be
#    declared here with its type (S = string, N = number).
# ---------------------------------------------------------------------------
ATTRIBUTE_DEFINITIONS = [
    # Base table keys
    {"AttributeName": "entity_id", "AttributeType": "S"},
    {"AttributeName": "entity_type", "AttributeType": "S"},
    # GSI keys
    {"AttributeName": "customer_unique_id", "AttributeType": "S"},
    {"AttributeName": "order_purchase_timestamp", "AttributeType": "S"},
    {"AttributeName": "order_id", "AttributeType": "S"},
    {"AttributeName": "order_status", "AttributeType": "S"},
    {"AttributeName": "purchase_month", "AttributeType": "S"},
    {"AttributeName": "days_late", "AttributeType": "N"},
    {"AttributeName": "customer_state", "AttributeType": "S"},
    {"AttributeName": "customer_city", "AttributeType": "S"},
    {"AttributeName": "seller_id", "AttributeType": "S"},
    {"AttributeName": "product_category_name_english", "AttributeType": "S"},
    {"AttributeName": "review_score", "AttributeType": "N"},
    {"AttributeName": "review_creation_date", "AttributeType": "S"},
]

# ---------------------------------------------------------------------------
# 2. Base table key schema
# ---------------------------------------------------------------------------
KEY_SCHEMA = [
    {"AttributeName": "entity_id", "KeyType": "HASH"},    # partition key
    {"AttributeName": "entity_type", "KeyType": "RANGE"},  # sort key
]


def gsi(name, partition_key, *sort_keys):
    """Build one GSI definition.

    sort_keys may contain one attribute, or more than one for a
    multi-attribute sort key (queried left to right).
    All GSIs use the ALL projection, as stated in Section 4.4.
    """
    key_schema = [{"AttributeName": partition_key, "KeyType": "HASH"}]
    for sort_key in sort_keys:
        key_schema.append({"AttributeName": sort_key, "KeyType": "RANGE"})
    return {
        "IndexName": name,
        "KeySchema": key_schema,
        "Projection": {"ProjectionType": "ALL"},
    }


# ---------------------------------------------------------------------------
# 3. Global Secondary Indexes (Table 9 of the report)
#    An item only appears in a GSI if it has ALL of that GSI's key attributes
#    (sparse indexing). The comment on each line says which items qualify.
# ---------------------------------------------------------------------------
GLOBAL_SECONDARY_INDEXES = [
    # AP-02, AP-10: a customer's orders sorted by purchase time (ORDER only)
    gsi(CUSTOMER_INDEX, "customer_unique_id", "order_purchase_timestamp"),

    # AP-03, AP-04, AP-05: an order with its items, payments, and reviews
    gsi(ORDER_INDEX, "order_id", "entity_type"),

    # AP-06: orders with a given status, sorted by purchase time (ORDER only)
    gsi(STATUS_DATE_INDEX, "order_status", "order_purchase_timestamp"),

    # AP-09: orders placed in a given month (ORDER only)
    gsi(MONTH_INDEX, "purchase_month", "order_purchase_timestamp"),

    # Delayed orders: only late orders carry days_late (sparse)
    gsi(DELAYED_ORDERS_INDEX, "purchase_month", "days_late"),

    # Geographic distribution: multi-attribute sort key (city, then time)
    gsi(STATE_INDEX, "customer_state", "customer_city", "order_purchase_timestamp"),

    # AP-07: a seller's profile and the order items they sold
    gsi(SELLER_INDEX, "seller_id", "entity_type"),

    # AP-08: products in a category and the order items sold under it
    gsi(CATEGORY_INDEX, "product_category_name_english", "entity_type"),

    # Lowest-rated orders: reviews grouped by score (REVIEW only)
    gsi(REVIEW_SCORE_INDEX, "review_score", "review_creation_date"),
]


def delete_table_if_exists(dynamodb):
    """Delete the table (used with --recreate) and wait until it is gone."""
    table = dynamodb.Table(TABLE_NAME)
    try:
        table.delete()
        print(f"Deleting existing table '{TABLE_NAME}'...")
        table.wait_until_not_exists()
        print("Deleted.")
    except ClientError as error:
        if error.response["Error"]["Code"] != "ResourceNotFoundException":
            raise


def create_table(dynamodb):
    """Create the table with on-demand capacity and wait until it is ACTIVE."""
    table = dynamodb.create_table(
        TableName=TABLE_NAME,
        AttributeDefinitions=ATTRIBUTE_DEFINITIONS,
        KeySchema=KEY_SCHEMA,
        GlobalSecondaryIndexes=GLOBAL_SECONDARY_INDEXES,
        # On-demand capacity: no read/write units to tune, and the bulk load
        # of ~566,000 items is not throttled by a low provisioned limit.
        BillingMode="PAY_PER_REQUEST",
    )
    print(f"Creating table '{TABLE_NAME}' with "
          f"{len(GLOBAL_SECONDARY_INDEXES)} GSIs...")
    table.wait_until_exists()
    table.reload()
    return table


def main():
    parser = argparse.ArgumentParser(description="Create the olist_marketplace table.")
    parser.add_argument("--recreate", action="store_true",
                        help="delete the table first if it already exists")
    args = parser.parse_args()

    dynamodb = boto3.resource("dynamodb", region_name=REGION)

    if args.recreate:
        delete_table_if_exists(dynamodb)

    try:
        table = create_table(dynamodb)
    except ClientError as error:
        if error.response["Error"]["Code"] == "ResourceInUseException":
            print(f"Table '{TABLE_NAME}' already exists. "
                  "Run with --recreate to delete and create it again.")
            return
        raise

    print(f"Table status: {table.table_status}")
    for index in table.global_secondary_indexes or []:
        keys = ", ".join(f"{k['AttributeName']} ({k['KeyType']})" for k in index["KeySchema"])
        print(f"  {index['IndexName']}: {keys} -> {index['IndexStatus']}")


if __name__ == "__main__":
    main()