"""Generate reproducible synthetic multi-country entity resolution datasets."""

from __future__ import annotations

import argparse
import os
import random

import pandas as pd


_US_CITIES = [
    ("Austin", "TX", "78701"),
    ("Seattle", "WA", "98101"),
    ("Chicago", "IL", "60601"),
    ("Denver", "CO", "80202"),
    ("Boston", "MA", "02108"),
    ("Atlanta", "GA", "30303"),
]

_IN_CITIES = [
    ("Bengaluru", "KA", "560001"),
    ("Hyderabad", "TS", "500001"),
    ("Pune", "MH", "411001"),
    ("Chennai", "TN", "600001"),
    ("Mumbai", "MH", "400001"),
    ("Jaipur", "RJ", "302001"),
]

_FR_CITIES = [
    ("Paris", "IDF", "75001"),
    ("Lyon", "ARA", "69001"),
    ("Marseille", "PAC", "13001"),
    ("Toulouse", "OCC", "31000"),
    ("Nice", "PAC", "06000"),
    ("Nantes", "PDL", "44000"),
]

_ROOT_TOKENS = [
    "Apex", "Vertex", "Horizon", "Summit", "Beacon", "Vanguard", "Pinnacle",
    "Meridian", "Crescent", "Cascade", "Atlas", "Orion", "Nova", "Silverline",
    "Bluewave", "Ironwood", "Clearwater", "Sunridge", "Northstar", "Eastgate",
    "Redwood", "Oakridge", "Keystone", "Sterling", "Harborview", "Brightpath",
    "Greenfield", "Lakeside", "Riverbend", "Cedarhurst", "Saffron", "Banyan",
    "Lotus", "Deccan", "Kaveri", "Himalaya", "Narmada", "Indus", "Trident",
    "Lumiere", "Etoile", "Azur", "Riviera", "Vallee", "Soleil", "Seine",
]

_INDUSTRY_TOKENS = [
    "Systems", "Logistics", "Analytics", "Manufacturing", "Retail", "Foods",
    "Pharma", "Exports", "Holdings", "Consulting", "Builders", "Textiles",
    "Engineering", "Solutions", "Technologies", "Ventures", "Enterprises",
    "Trading", "Services", "Industries",
]

_HINDI_PREFIXES = [
    ("राम", "Rama"),
    ("शिव", "Shiva"),
    ("लक्ष्मी", "Lakshmi"),
    ("गणेश", "Ganesh"),
    ("भारत", "Bharat"),
]

_FRENCH_ACCENTED = [
    ("Société", "Societe"),
    ("Café", "Cafe"),
    ("Énergie", "Energie"),
    ("Réseau", "Reseau"),
    ("Générale", "Generale"),
]


def _introduce_typo(word: str, rng: random.Random) -> str:
    if len(word) < 5:
        return word
    idx = rng.randint(1, len(word) - 2)
    choice = rng.random()
    if choice < 0.4:
        return word[:idx] + word[idx + 1] + word[idx] + word[idx + 2:]
    if choice < 0.75:
        return word[:idx] + word[idx + 1:]
    return word[:idx] + rng.choice("aeiors") + word[idx + 1:]


def _make_address(country: str, rng: random.Random, variant: bool = False) -> str:
    num = rng.randint(10, 999)
    if country == "US":
        city, state, pin = rng.choice(_US_CITIES)
        street = rng.choice(["Oak", "Maple", "Market", "Main", "Pine", "Cedar"])
        suffix = rng.choice(["St", "Rd", "Ave", "Blvd"]) if not variant else rng.choice(["Street", "Road", "Avenue", "Boulevard"])
        return f"{num} {street} {suffix}, {city}, {state} {pin}"
    if country == "India":
        city, state, pin = rng.choice(_IN_CITIES)
        road = rng.choice(["MG", "Station", "Ring", "Temple", "Park"])
        if variant:
            return f"Plot {num} Near {road} Road, {city} {pin}"
        return f"{num} Nr {road} Rd, {city}, {state} {pin}"
    city, region, pin = rng.choice(_FR_CITIES)
    rue = rng.choice(["Victor Hugo", "Jean Jaures", "Pasteur", "Republique"])
    if variant:
        return f"{num} Avenue {rue}, {pin} {city}"
    return f"{num} Ave {rue}, {city}, {region} {pin}"


def _mutate_name(base_core: str, country: str, rng: random.Random, mode: str) -> str:
    tokens = base_core.split()
    if mode == "legal_suffix":
        if country == "India":
            return f"{base_core} Private Limited" if rng.random() < 0.5 else f"{base_core} Pvt Ltd"
        if country == "France":
            return f"{base_core} SARL" if rng.random() < 0.5 else f"{base_core} Company"
        return f"{base_core} Incorporated" if rng.random() < 0.5 else f"{base_core} LLC"
    if mode == "token_swap" and len(tokens) >= 2:
        swapped = list(reversed(tokens))
        return " ".join(swapped) + (" Corp" if country == "US" else " Ltd")
    if mode == "dba":
        alias = f"{tokens[0]} {rng.choice(_INDUSTRY_TOKENS)}"
        return f"{rng.choice(_ROOT_TOKENS)} Holdings dba {alias}"
    if mode == "typo":
        mutated = [_introduce_typo(tokens[0], rng)] + tokens[1:]
        return " ".join(mutated) + (" Inc" if country == "US" else " Ltd")
    if mode == "url":
        slug = "".join(t.lower() for t in tokens[:2])
        tld = ".in" if country == "India" else ".com"
        return f"www.{slug}{tld}"
    if mode == "multilingual":
        if country == "India":
            hi, lat = rng.choice(_HINDI_PREFIXES)
            ind = rng.choice(_INDUSTRY_TOKENS)
            return f"{hi} {ind}" if rng.random() < 0.5 else f"{lat} {ind}"
        if country == "France":
            acc, plain = rng.choice(_FRENCH_ACCENTED)
            ind = rng.choice(_INDUSTRY_TOKENS)
            return f"{acc} {ind}" if rng.random() < 0.5 else f"{plain} {ind}"
    return f"{base_core} Co"


def generate_synthetic_dataset(
    output_dir: str = "sample_data",
    n_s1: int = 2000,
    n_s2: int = 2500,
    n_s3: int = 2500,
    seed: int = 42,
) -> dict[str, str]:
    """Generate synthetic S1, S2, S3, and ground-truth TSV files."""
    os.makedirs(output_dir, exist_ok=True)
    rng = random.Random(seed)

    countries = ["US", "India", "France"]
    country_weights = [0.45, 0.35, 0.20]
    noise_modes = ["legal_suffix", "token_swap", "dba", "typo", "url", "multilingual"]

    s1_rows = []
    s2_rows = []
    s3_rows = []
    gt_rows = []

    s2_counter = 1
    s3_counter = 1

    for i in range(1, n_s1 + 1):
        s1_id = f"S1-{i:06d}"
        country = rng.choices(countries, weights=country_weights, k=1)[0]
        is_singleton = rng.random() < 0.35

        # Occasional multilingual base entity
        if country == "India" and rng.random() < 0.12:
            hi, lat = rng.choice(_HINDI_PREFIXES)
            ind = rng.choice(_INDUSTRY_TOKENS)
            s1_name = f"{hi} {ind} Pvt Ltd"
            base_core = f"{lat} {ind}"
            mode = "legal_suffix"
        elif country == "France" and rng.random() < 0.15:
            acc, plain = rng.choice(_FRENCH_ACCENTED)
            ind = rng.choice(_INDUSTRY_TOKENS)
            s1_name = f"{acc} {ind}"
            base_core = f"{plain} {ind}"
            mode = "legal_suffix"
        else:
            t1 = rng.choice(_ROOT_TOKENS)
            t2 = rng.choice(_ROOT_TOKENS)
            ind = rng.choice(_INDUSTRY_TOKENS)
            base_core = f"{t1} {t2} {ind}"
            mode = rng.choice(noise_modes[:5])
            suffix = rng.choice(["Pvt Ltd", "LLC", "Inc", "Corp", ""])
            s1_name = f"{base_core} {suffix}".strip()

        s1_addr = "" if rng.random() < 0.08 else _make_address(country, rng, variant=False)
        s1_country = "" if rng.random() < 0.05 else country
        s1_rows.append({
            "entity_id": s1_id,
            "business_name": s1_name,
            "business_address": s1_addr,
            "country": s1_country,
        })

        matched_ids = []
        if not is_singleton:
            n_matches = rng.choice([1, 1, 2])
            for m_idx in range(n_matches):
                use_s2 = (m_idx % 2 == 0 and s2_counter <= n_s2) or (s3_counter > n_s3)
                if use_s2 and s2_counter <= n_s2:
                    cid = f"S2-{s2_counter:06d}"
                    s2_counter += 1
                    target_list = s2_rows
                elif s3_counter <= n_s3:
                    cid = f"S3-{s3_counter:06d}"
                    s3_counter += 1
                    target_list = s3_rows
                else:
                    break

                if mode == "dba":
                    cand_name = f"{rng.choice(_ROOT_TOKENS)} Holdings dba {base_core}"
                elif mode == "url":
                    slug = "".join(base_core.lower().split()[:2])
                    cand_name = f"www.{slug}.com" if country != "India" else f"www.{slug}.in"
                else:
                    cand_name = _mutate_name(base_core, country, rng, mode)

                cand_addr = "" if rng.random() < 0.10 else _make_address(country, rng, variant=True)
                cand_country = "" if rng.random() < 0.05 else country
                target_list.append({
                    "entity_id": cid,
                    "business_name": cand_name,
                    "business_address": cand_addr,
                    "country": cand_country,
                })
                matched_ids.append(cid)

        gt_rows.append({
            "source1_entity_id": s1_id,
            "matched_entity_ids": ",".join(matched_ids),
        })

    # Fill remaining S2 and S3 slots with hard lookalike negatives and random noise
    s1_names_pool = [(r["business_name"], r["country"] or "US") for r in s1_rows]
    while s2_counter <= n_s2:
        cid = f"S2-{s2_counter:06d}"
        s2_counter += 1
        if rng.random() < 0.4:
            ref_name, country = rng.choice(s1_names_pool)
            first = ref_name.split()[0]
            name = f"{first} {rng.choice(_ROOT_TOKENS)} {rng.choice(_INDUSTRY_TOKENS)} Ltd"
        else:
            country = rng.choices(countries, weights=country_weights, k=1)[0]
            name = f"{rng.choice(_ROOT_TOKENS)} {rng.choice(_ROOT_TOKENS)} {rng.choice(_INDUSTRY_TOKENS)} Inc"
        s2_rows.append({
            "entity_id": cid,
            "business_name": name,
            "business_address": _make_address(country, rng, variant=rng.random() < 0.5),
            "country": country,
        })

    while s3_counter <= n_s3:
        cid = f"S3-{s3_counter:06d}"
        s3_counter += 1
        if rng.random() < 0.4:
            ref_name, country = rng.choice(s1_names_pool)
            first = ref_name.split()[0]
            name = f"{first} {rng.choice(_ROOT_TOKENS)} {rng.choice(_INDUSTRY_TOKENS)} Corp"
        else:
            country = rng.choices(countries, weights=country_weights, k=1)[0]
            name = f"{rng.choice(_ROOT_TOKENS)} {rng.choice(_ROOT_TOKENS)} {rng.choice(_INDUSTRY_TOKENS)} LLC"
        s3_rows.append({
            "entity_id": cid,
            "business_name": name,
            "business_address": _make_address(country, rng, variant=rng.random() < 0.5),
            "country": country,
        })

    paths = {
        "s1": os.path.join(output_dir, "train_source1.tsv"),
        "s2": os.path.join(output_dir, "train_source2.tsv"),
        "s3": os.path.join(output_dir, "train_source3.tsv"),
        "gt": os.path.join(output_dir, "train_ground_truth.tsv"),
    }

    pd.DataFrame(s1_rows).to_csv(paths["s1"], sep="\t", index=False)
    pd.DataFrame(s2_rows).to_csv(paths["s2"], sep="\t", index=False)
    pd.DataFrame(s3_rows).to_csv(paths["s3"], sep="\t", index=False)
    pd.DataFrame(gt_rows).to_csv(paths["gt"], sep="\t", index=False)

    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic entity resolution sample data.")
    parser.add_argument("--output-dir", default="sample_data")
    parser.add_argument("--n-s1", type=int, default=2000)
    parser.add_argument("--n-s2", type=int, default=2500)
    parser.add_argument("--n-s3", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = generate_synthetic_dataset(
        output_dir=args.output_dir,
        n_s1=args.n_s1,
        n_s2=args.n_s2,
        n_s3=args.n_s3,
        seed=args.seed,
    )
    print("Generated synthetic sample data:")
    for key, path in out.items():
        print(f"  {key}: {path}")
