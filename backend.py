import pandas as pd
import numpy as np
import re
from io import StringIO
from dateutil import parser


# =========================================================
# SAFE HELPERS
# =========================================================

def safe_str(val):
    if val is None:
        return ""
    try:
        if pd.isna(val):
            return ""
    except:
        pass
    return str(val).strip()


def safe_float(val, default=0.0):
    try:
        text = safe_str(val).replace(",", "")
        if text == "":
            return default
        return float(text)
    except:
        return default


def safe_int(val, default=0):
    try:
        text = safe_str(val).replace(",", "")
        if text == "":
            return default
        return int(float(text))
    except:
        return default


def parse_datetime_safe(val):
    try:
        text = safe_str(val)
        if not text:
            return None
        return parser.parse(text)
    except:
        return None


def parse_date_safe(val):
    dt = parse_datetime_safe(val)
    return dt.date() if dt else None


def make_display_safe(df):
    """
    Convert dataframe into Streamlit-safe string display.
    Prevents Arrow serialization issues.
    """
    if df is None or df.empty:
        return df

    safe_df = df.copy()
    for col in safe_df.columns:
        safe_df[col] = safe_df[col].apply(
            lambda x: x.isoformat() if hasattr(x, "isoformat") else safe_str(x)
        )
    return safe_df


# =========================================================
# FILE LOADING
# =========================================================

def load_file(uploaded_file):
    """
    Read uploaded file as raw text.
    This is important because the sample format is mixed and not a normal table.
    """
    filename = uploaded_file.name.lower()

    if filename.endswith(".txt") or filename.endswith(".csv"):
        raw_text = uploaded_file.read().decode("utf-8", errors="ignore")
        return raw_text

    elif filename.endswith(".xlsx"):
        # Read Excel and convert to TSV-like raw text
        xls = pd.ExcelFile(uploaded_file)
        all_parts = []

        for sheet in xls.sheet_names:
            df = pd.read_excel(xls, sheet_name=sheet, dtype=str)
            df = df.fillna("")
            all_parts.append(df.to_csv(sep="\t", index=False))

        return "\n".join(all_parts)

    else:
        raise ValueError("Unsupported file format. Please upload TXT, CSV, or XLSX.")


def raw_preview_dataframe(raw_text, n=25):
    """
    Small preview for UI.
    """
    lines = [line for line in raw_text.splitlines() if line.strip()]
    rows = [line.split("\t") for line in lines[:n]]
    max_len = max((len(r) for r in rows), default=0)
    rows = [r + [""] * (max_len - len(r)) for r in rows]
    return pd.DataFrame(rows)


# =========================================================
# PROMPT PARSING
# =========================================================

def extract_budget_usd(prompt):
    match = re.search(r"\$([\d,]+)", prompt)
    if match:
        return float(match.group(1).replace(",", ""))
    return None


def extract_people_count(prompt):
    patterns = [
        r"for (\d+) people",
        r"for (\d+) travelers",
        r"for (\d+) persons",
        r"group of (\d+)"
    ]
    for pattern in patterns:
        match = re.search(pattern, prompt, re.IGNORECASE)
        if match:
            return int(match.group(1))
    return 1


def parse_prompt_constraints(prompt):
    prompt = safe_str(prompt)

    return {
        "budget_usd": extract_budget_usd(prompt),
        "people_count": extract_people_count(prompt),
        "max_layovers": 2,
        "preferred_baggage_kg": 20,
        "preferred_hotel_star": 3,
        "prompt": prompt.lower()
    }


# =========================================================
# SECTION HEADERS
# =========================================================

TASK_HEADER_PREFIX = "Task_ID\tSource_City\tDest_City"
FLIGHT_HEADER_PREFIX = "Task-ID\tgolden_answer\tflight_id"
HOTEL_HEADER_PREFIX = "task-id\tgolden_answer\thotel_id"
POI_HEADER_PREFIX = "Task-id\tgolden_answer\ttype\tplace_id"
WEATHER_HEADER_PREFIX = "Task-ID\tdate\tGolden Answer"


def split_raw_sections(raw_text):
    """
    Split the mixed raw file into section blocks.
    """
    lines = [line.rstrip("\n") for line in raw_text.splitlines() if line.strip()]

    sections = {
        "TASK": [],
        "FLIGHT": [],
        "HOTEL": [],
        "POI": [],
        "WEATHER": []
    }

    current = None

    for line in lines:
        if line.startswith(TASK_HEADER_PREFIX):
            current = "TASK"
            sections[current].append(line)
            continue
        elif line.startswith(FLIGHT_HEADER_PREFIX):
            current = "FLIGHT"
            sections[current].append(line)
            continue
        elif line.startswith(HOTEL_HEADER_PREFIX):
            current = "HOTEL"
            sections[current].append(line)
            continue
        elif line.startswith(POI_HEADER_PREFIX):
            current = "POI"
            sections[current].append(line)
            continue
        elif line.startswith(WEATHER_HEADER_PREFIX):
            current = "WEATHER"
            sections[current].append(line)
            continue

        if current:
            sections[current].append(line)

    return sections


# =========================================================
# TASK PARSER
# =========================================================

def parse_task_section(lines):
    """
    Task section has multiline Task_Query, so parse manually.
    """
    if len(lines) < 2:
        return pd.DataFrame()

    header = lines[0].split("\t")

    # First actual data row
    first_data = lines[1]
    parts = first_data.split("\t", len(header) - 1)

    if len(parts) < len(header):
        parts += [""] * (len(header) - len(parts))

    # Merge all remaining lines into Task_Query
    if len(lines) > 2:
        existing_query = parts[-1] if len(parts) >= len(header) else ""
        extra_query = "\n".join(lines[2:])
        full_query = (existing_query + "\n" + extra_query).strip().strip('"')
        parts[-1] = full_query

    row = dict(zip(header, parts[:len(header)]))
    return pd.DataFrame([row])


# =========================================================
# STANDARD TSV PARSER
# =========================================================

def is_template_row(parts):
    joined = " ".join([safe_str(x).lower() for x in parts])

    template_markers = [
        "task-xxxx",
        "yyyy-mm-dd",
        "numeric usd",
        "one of :",
        "float",
        "iata code",
        "hh:mm to hh:mm",
    ]

    return any(marker in joined for marker in template_markers)


def parse_standard_section(lines):
    """
    Parse tab-separated blocks like FLIGHT/HOTEL/POI/WEATHER.
    """
    if len(lines) < 2:
        return pd.DataFrame()

    header = lines[0].split("\t")
    data_rows = []

    for line in lines[1:]:
        parts = line.split("\t")

        if len(parts) < len(header):
            parts += [""] * (len(header) - len(parts))
        elif len(parts) > len(header):
            parts = parts[:len(header)]

        if is_template_row(parts):
            continue

        row = dict(zip(header, parts))
        data_rows.append(row)

    return pd.DataFrame(data_rows)


def parse_all_sections(raw_text):
    sections = split_raw_sections(raw_text)

    parsed = {
        "TASK": parse_task_section(sections["TASK"]) if sections["TASK"] else pd.DataFrame(),
        "FLIGHT": parse_standard_section(sections["FLIGHT"]) if sections["FLIGHT"] else pd.DataFrame(),
        "HOTEL": parse_standard_section(sections["HOTEL"]) if sections["HOTEL"] else pd.DataFrame(),
        "POI": parse_standard_section(sections["POI"]) if sections["POI"] else pd.DataFrame(),
        "WEATHER": parse_standard_section(sections["WEATHER"]) if sections["WEATHER"] else pd.DataFrame(),
    }

    return parsed


# =========================================================
# SCORING HELPERS
# =========================================================

def keyword_bonus(prompt, text, keywords):
    score = 0
    prompt = safe_str(prompt).lower()
    text = safe_str(text).lower()

    for kw in keywords:
        if kw in prompt and kw in text:
            score += 1

    return score


def baggage_score(baggage_text, preferred_kg=20):
    text = safe_str(baggage_text).lower()
    nums = re.findall(r"\d+", text)
    nums = [int(n) for n in nums] if nums else []

    if any(n >= preferred_kg for n in nums):
        return 1.0
    elif nums:
        return 0.5
    return 0.0


def amenities_score(amenities_text):
    text = safe_str(amenities_text).lower()
    wanted = ["pool", "spa", "wellness", "wifi", "wi-fi", "lounge"]
    score = sum(1 for a in wanted if a in text)
    return min(score / len(wanted), 1.0)


# =========================================================
# FLIGHT SCORING
# =========================================================

def score_flights(df, constraints):
    if df.empty:
        return df

    scored = df.copy()
    scores = []

    for _, row in scored.iterrows():
        score = 0.0

        price = safe_float(row.get("price_usd", 999999))
        stops = safe_int(row.get("outbound_stops", 99))
        baggage = row.get("baggage_allowance", "")
        refundable = safe_str(row.get("refundable", "")).lower()
        airline = safe_str(row.get("airline_name", ""))
        route = safe_str(row.get("route", ""))
        source_city = safe_str(row.get("source_airport_city", ""))
        dest_city = safe_str(row.get("destination_airport_city", ""))

        # Lower price better
        score += max(0, 30 - min(price / 50, 30))

        # Stops
        if stops <= constraints["max_layovers"]:
            score += 20
        else:
            score -= 20

        # Baggage
        score += baggage_score(baggage, constraints["preferred_baggage_kg"]) * 15

        # Refundability
        if "yes" in refundable:
            score += 10
        elif "partial" in refundable:
            score += 5

        # Prompt relevance
        score += keyword_bonus(constraints["prompt"], f"{source_city} {dest_city} {route}", [
            "hyderabad", "athens", "santorini", "mykonos"
        ]) * 5

        score += keyword_bonus(constraints["prompt"], f"{airline} {route}", [
            "cheap", "budget", "morning", "night", "non-stop", "direct", "refund", "baggage"
        ]) * 5

        scores.append(score)

    scored["score"] = scores
    return scored.sort_values("score", ascending=False).reset_index(drop=True)


# =========================================================
# HOTEL SCORING
# =========================================================

def score_hotels(df, constraints):
    if df.empty:
        return df

    scored = df.copy()
    scores = []

    for _, row in scored.iterrows():
        score = 0.0

        price = safe_float(row.get("price_per_night_usd", 999999))
        amenities = row.get("amenities", "")
        rooms_available = safe_int(row.get("rooms_available", 0))
        max_capacity = safe_int(row.get("max_capacity", 0))
        city = safe_str(row.get("city", ""))
        hotel_name = safe_str(row.get("hotel_name", ""))

        # Lower price better
        score += max(0, 30 - min(price / 20, 30))

        # Amenities
        score += amenities_score(amenities) * 25

        # Availability
        if rooms_available >= 2:
            score += 15

        if max_capacity >= 2:
            score += 10

        # Prompt relevance
        score += keyword_bonus(constraints["prompt"], f"{hotel_name} {city} {amenities}", [
            "wifi", "spa", "pool", "beach", "view", "central", "cheap", "budget"
        ]) * 5

        scores.append(score)

    scored["score"] = scores
    return scored.sort_values("score", ascending=False).reset_index(drop=True)


# =========================================================
# POI SCORING
# =========================================================

def score_pois(df, constraints):
    if df.empty:
        return df

    scored = df.copy()
    scores = []

    for _, row in scored.iterrows():
        score = 0.0

        fee = safe_float(row.get("entry_fee_usd", 9999))
        rating = safe_float(row.get("ratings", 0))
        name = safe_str(row.get("name", ""))
        tags = safe_str(row.get("tags", ""))
        reviews = safe_str(row.get("reviews", ""))
        guide = safe_str(row.get("guide_tour_availability", "")).lower()

        # Lower fee better
        score += max(0, 20 - min(fee, 20))

        # Rating
        if rating >= 4.5:
            score += 25
        elif rating >= 4.0:
            score += 18
        elif rating >= 3.5:
            score += 10

        # Guide availability
        if guide == "yes":
            score += 10

        # Prompt relevance
        score += keyword_bonus(constraints["prompt"], f"{name} {tags} {reviews}", [
            "historical", "monument", "museum", "scenic", "viewpoint", "ancient", "unesco"
        ]) * 5

        scores.append(score)

    scored["score"] = scores
    return scored.sort_values("score", ascending=False).reset_index(drop=True)


# =========================================================
# COST ESTIMATION
# =========================================================

def estimate_total_cost(best_flights, best_hotels, best_pois, constraints):
    people = constraints["people_count"]

    flight_cost = 0
    if not best_flights.empty and "price_usd" in best_flights.columns:
        flight_cost = safe_float(best_flights.iloc[0].get("price_usd", 0)) * people

    hotel_cost = 0
    if not best_hotels.empty and "price_per_night_usd" in best_hotels.columns:
        hotel_cost = safe_float(best_hotels.iloc[0].get("price_per_night_usd", 0)) * 2 * 3  # rough

    poi_cost = 0
    if not best_pois.empty and "entry_fee_usd" in best_pois.columns:
        poi_cost = best_pois["entry_fee_usd"].replace("", 0).astype(float).head(5).sum() * people

    total = flight_cost + hotel_cost + poi_cost
    budget = constraints["budget_usd"]

    return {
        "flight_cost": round(flight_cost, 2),
        "hotel_cost": round(hotel_cost, 2),
        "poi_cost": round(poi_cost, 2),
        "total_cost": round(total, 2),
        "within_budget": total <= budget if budget else "Unknown"
    }


# =========================================================
# FINAL SUMMARY TEXT
# =========================================================

def build_summary(best_flights, best_hotels, best_pois, cost_summary):
    lines = []

    if not best_flights.empty:
        row = best_flights.iloc[0]
        lines.append(
            f"Best flight: {safe_str(row.get('flight_id'))} | {safe_str(row.get('airline_name'))} | ${safe_str(row.get('price_usd'))}"
        )

    if not best_hotels.empty:
        row = best_hotels.iloc[0]
        lines.append(
            f"Best hotel: {safe_str(row.get('hotel_name'))} | {safe_str(row.get('city'))} | ${safe_str(row.get('price_per_night_usd'))}/night"
        )

    if not best_pois.empty:
        poi_names = [safe_str(x) for x in best_pois["name"].head(3).tolist()]
        lines.append(f"Top POIs: {', '.join(poi_names)}")

    lines.append(f"Estimated Total Cost: ${cost_summary['total_cost']}")

    return "\n".join(lines)


# =========================================================
# MAIN ENGINE
# =========================================================

def run_optimizer(raw_text, prompt):
    constraints = parse_prompt_constraints(prompt)
    sections = parse_all_sections(raw_text)

    tasks_df = sections["TASK"]
    flights_df = sections["FLIGHT"]
    hotels_df = sections["HOTEL"]
    poi_df = sections["POI"]
    weather_df = sections["WEATHER"]

    scored_flights = score_flights(flights_df, constraints)
    scored_hotels = score_hotels(hotels_df, constraints)
    scored_pois = score_pois(poi_df, constraints)

    best_flights = scored_flights.head(3)
    best_hotels = scored_hotels.head(3)
    best_pois = scored_pois.head(5)

    cost_summary = estimate_total_cost(best_flights, best_hotels, best_pois, constraints)
    summary_text = build_summary(best_flights, best_hotels, best_pois, cost_summary)

    section_counts = {
        "TASK": len(tasks_df),
        "FLIGHT": len(flights_df),
        "HOTEL": len(hotels_df),
        "POI": len(poi_df),
        "WEATHER": len(weather_df)
    }

    return {
        "constraints": constraints,
        "sections": sections,
        "section_counts": section_counts,
        "best_flights": best_flights,
        "best_hotels": best_hotels,
        "best_pois": best_pois,
        "cost_summary": cost_summary,
        "summary_text": summary_text
    }