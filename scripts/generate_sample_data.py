"""Generate a synthetic House Rent dataset for local development."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

CITIES = ["Mumbai", "Chennai", "Bangalore", "Hyderabad", "Delhi", "Kolkata"]
AREA_TYPES = ["Super Area", "Carpet Area", "Built Area"]
FURNISHING = ["Unfurnished", "Semi-Furnished", "Furnished"]
TENANTS = ["Bachelors/Family", "Bachelors", "Family"]
CONTACT = ["Contact Owner", "Contact Agent", "Contact Builder"]
LOCALITIES = {
    "Mumbai": ["Andheri", "Bandra", "Powai", "Thane", "Navi Mumbai"],
    "Chennai": ["Velachery", "Anna Nagar", "T Nagar", "OMR", "Adyar"],
    "Bangalore": ["Whitefield", "Koramangala", "Indiranagar", "HSR", "Marathahalli"],
    "Hyderabad": ["Gachibowli", "Madhapur", "Kondapur", "Hitech City", "Banjara Hills"],
    "Delhi": ["Dwarka", "Rohini", "Saket", "Karol Bagh", "Laxmi Nagar"],
    "Kolkata": ["Salt Lake", "Park Street", "New Town", "Howrah", "Dum Dum"],
}


def generate_rows(num_rows: int, random_state: int) -> pd.DataFrame:
    """Create synthetic listing records."""
    rng = np.random.default_rng(random_state)
    rows: list[dict[str, object]] = []

    city_base_rent = {
        "Mumbai": 35000,
        "Bangalore": 22000,
        "Delhi": 20000,
        "Hyderabad": 18000,
        "Chennai": 16000,
        "Kolkata": 14000,
    }

    start_date = datetime(2022, 5, 1)

    for _ in range(num_rows):
        city = rng.choice(CITIES)
        bhk = int(rng.integers(1, 5))
        size = int(rng.integers(400, 2200))
        bathrooms = int(rng.integers(1, min(bhk + 1, 4)))
        area_type = rng.choice(AREA_TYPES)
        furnishing = rng.choice(FURNISHING, p=[0.45, 0.35, 0.20])
        tenant = rng.choice(TENANTS, p=[0.55, 0.25, 0.20])
        total_floors = int(rng.integers(1, 12))
        floor_num = int(rng.integers(0, total_floors + 1))
        floor = (
            "Ground out of "
            f"{total_floors}"
            if floor_num == 0
            else f"{floor_num} out of {total_floors}"
        )

        base = city_base_rent[city]
        rent = (
            base
            + bhk * 3500
            + size * 8
            + bathrooms * 1200
            + {"Unfurnished": 0, "Semi-Furnished": 2500, "Furnished": 6000}[furnishing]
            + {"Super Area": 1500, "Carpet Area": 0, "Built Area": 800}[area_type]
            + floor_num * 350
        )
        rent = max(5000, int(rent + rng.normal(0, 2500)))

        posted = start_date + timedelta(days=int(rng.integers(0, 120)))
        locality = rng.choice(LOCALITIES[city])

        rows.append(
            {
                "Posted On": posted.strftime("%Y-%m-%d"),
                "BHK": bhk,
                "Rent": rent,
                "Size": size,
                "Floor": floor,
                "Area Type": area_type,
                "Area Locality": locality,
                "City": city,
                "Furnishing Status": furnishing,
                "Tenant Preferred": tenant,
                "Bathroom": bathrooms,
                "Point of Contact": rng.choice(CONTACT),
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate sample rent dataset")
    parser.add_argument("--rows", type=int, default=2000, help="Number of rows")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/House_Rent_Dataset.csv"),
        help="Output CSV path",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    dataframe = generate_rows(args.rows, args.seed)
    dataframe.to_csv(args.output, index=False)
    print(f"Generated {len(dataframe)} rows at {args.output}")


if __name__ == "__main__":
    main()
