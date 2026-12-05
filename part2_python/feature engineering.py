
import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# =====================================================
# 1. LOGGER AND CONFIGURATION
# =====================================================

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = {
    "holiday",
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "weather_main",
    "weather_description",
    "date_time",
    "traffic_volume"
}

SEVERE_WEATHER = {
    "Thunderstorm",
    "Snow",
    "Squall"
}

LOW_VISIBILITY_WEATHER = {
    "Fog",
    "Mist",
    "Haze",
    "Smoke"
}


def configure_logging(log_path, debug=False):
    """Configure logging at the script entry point."""

    level = logging.DEBUG if debug else logging.INFO

    logger.setLevel(level)
    logger.propagate = False

    # Prevent duplicate handlers when rerunning in Spyder
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | "
        "%(name)s | %(message)s"
    )

    console_handler = logging.StreamHandler(sys.stdout)

    file_handler = logging.FileHandler(
        log_path,
        mode="a",
        encoding="utf-8"
    )

    for handler in [console_handler, file_handler]:
        handler.setLevel(level)
        handler.setFormatter(formatter)
        logger.addHandler(handler)


# =====================================================
# 2. LOAD AND VALIDATE CLEANED DATA
# =====================================================

def load_cleaned_data(file_path):
    """Load the cleaned dataset produced by Task 1."""

    df = pd.read_csv(
        file_path,
        keep_default_na=False
    )

    missing_columns = REQUIRED_COLUMNS - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: "
            f"{sorted(missing_columns)}"
        )

    df["date_time"] = pd.to_datetime(
        df["date_time"],
        errors="raise"
    )

    numeric_columns = [
        "temp",
        "rain_1h",
        "snow_1h",
        "clouds_all",
        "traffic_volume"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        )

        if not np.isfinite(df[column]).all():
            raise ValueError(
                f"Invalid numerical values in {column}"
            )

    if (df["temp"] <= 0).any():
        raise ValueError(
            "Invalid temperature readings remain."
        )

    if (df["traffic_volume"] < 0).any():
        raise ValueError(
            "Negative traffic volume detected."
        )

    if df.empty:
        raise ValueError("Cleaned dataset is empty.")

    logger.info(
        "Loaded cleaned dataset: %d rows, %d columns",
        df.shape[0],
        df.shape[1]
    )

    return df


# =====================================================
# 3. TIME FEATURE ENGINEERING
# =====================================================

def create_time_features(df):
    """Extract time-based and cyclical features."""

    df = df.copy()

    # Basic time features
    df["hour"] = df["date_time"].dt.hour

    # Monday = 0, Sunday = 6
    df["day_of_week"] = df["date_time"].dt.dayofweek

    df["month"] = df["date_time"].dt.month

    df["year"] = df["date_time"].dt.year

    # Weekend indicator
    df["is_weekend"] = (
        df["day_of_week"] >= 5
    ).astype(int)

    # Holiday indicator
    holiday_text = (
        df["holiday"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    df["is_holiday"] = (
        ~holiday_text.isin(["none", "", "nan"])
    ).astype(int)

    # Cyclical encoding of hour
    df["hour_sin"] = np.sin(
        2 * np.pi * df["hour"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["hour"] / 24
    )

    # Cyclical encoding of day of week
    df["day_sin"] = np.sin(
        2 * np.pi * df["day_of_week"] / 7
    )

    df["day_cos"] = np.cos(
        2 * np.pi * df["day_of_week"] / 7
    )

    logger.info(
        "Created 10 time and calendar features"
    )

    logger.debug(
        "Hour range: %d to %d",
        df["hour"].min(),
        df["hour"].max()
    )

    logger.debug(
        "Weekend observations: %d",
        df["is_weekend"].sum()
    )

    logger.debug(
        "Holiday observations: %d",
        df["is_holiday"].sum()
    )

    return df


# =====================================================
# 4. WEATHER FEATURE ENGINEERING
# =====================================================

def create_weather_features(df):
    """Create numerical weather indicators and encodings."""

    df = df.copy()

    # Standardise main weather category
    original_weather = df["weather_main"].copy()

    df["weather_main"] = (
        df["weather_main"]
        .astype(str)
        .str.strip()
        .str.title()
    )

    changed = int(
        (original_weather != df["weather_main"]).sum()
    )

    if changed:
        logger.warning(
            "Standardised weather labels in %d rows",
            changed
        )

    # Rain indicator
    df["is_raining"] = (
        (df["rain_1h"] > 0)
        | df["weather_main"].isin(
            ["Rain", "Drizzle", "Thunderstorm"]
        )
    ).astype(int)

    # Snow indicator
    df["is_snowing"] = (
        (df["snow_1h"] > 0)
        | (df["weather_main"] == "Snow")
    ).astype(int)

    # Severe weather indicator
    df["is_severe_weather"] = (
        df["weather_main"].isin(SEVERE_WEATHER)
    ).astype(int)

    # Low-visibility weather indicator
    df["is_low_visibility"] = (
        df["weather_main"].isin(
            LOW_VISIBILITY_WEATHER
        )
    ).astype(int)

    # High temperature indicator
    # Consistent with Part 1 Task 3
    df["is_high_temperature"] = (
        df["temp"] > 292
    ).astype(int)

    # One-hot encoding
    weather_encoded = pd.get_dummies(
        df["weather_main"],
        prefix="weather",
        dtype=int
    )

    df = pd.concat(
        [df, weather_encoded],
        axis=1
    )

    logger.info(
        "Created 5 derived weather indicators"
    )

    logger.info(
        "Created %d one-hot weather columns",
        weather_encoded.shape[1]
    )

    logger.debug(
        "Weather categories encoded: %s",
        weather_encoded.columns.tolist()
    )

    logger.debug(
        "Severe weather observations: %d",
        df["is_severe_weather"].sum()
    )

    logger.debug(
        "Low visibility observations: %d",
        df["is_low_visibility"].sum()
    )

    return df


# =====================================================
# 5. NUMERICAL FEATURE SCALING
# =====================================================

def scale_numerical_features(df):
    """Apply min-max normalisation to numerical variables."""

    df = df.copy()

    columns_to_scale = [
        "temp",
        "rain_1h"
    ]

    scaling_parameters = {}

    for column in columns_to_scale:

        minimum = float(df[column].min())
        maximum = float(df[column].max())

        scaling_parameters[column] = {
            "min": minimum,
            "max": maximum
        }

        logger.debug(
            "Scaling parameters for %s: "
            "min=%.4f, max=%.4f",
            column,
            minimum,
            maximum
        )

        if maximum == minimum:

            df[f"{column}_scaled"] = 0.0

            logger.warning(
                "%s has no variation. "
                "Assigned 0 to %d scaled values",
                column,
                len(df)
            )

        else:

            df[f"{column}_scaled"] = (
                (df[column] - minimum)
                / (maximum - minimum)
            )

        logger.info(
            "Created normalised feature: %s_scaled",
            column
        )

    return df, scaling_parameters


# =====================================================
# 6. DATA-DRIVEN CONGESTION CATEGORY
# =====================================================

def create_congestion_category(df):
    """Create congestion categories using traffic quartiles."""

    df = df.copy()

    # Calculate data-driven thresholds
    q1, q2, q3 = (
        df["traffic_volume"]
        .quantile([0.25, 0.50, 0.75])
        .values
    )

    logger.debug(
        "Congestion quartiles: "
        "Q1=%.2f, Q2=%.2f, Q3=%.2f",
        q1,
        q2,
        q3
    )

    # Classification logic
    conditions = [
        df["traffic_volume"] <= q1,
        df["traffic_volume"] <= q2,
        df["traffic_volume"] <= q3
    ]

    categories = [
        "Low",
        "Medium",
        "High"
    ]

    df["congestion_category"] = np.select(
        conditions,
        categories,
        default="Severe"
    )

    logger.info(
        "Created quartile-based congestion category"
    )

    logger.debug(
        "Congestion category distribution: %s",
        df["congestion_category"]
        .value_counts()
        .to_dict()
    )

    congestion_thresholds = {
        "Q1": float(q1),
        "Q2": float(q2),
        "Q3": float(q3)
    }

    return df, congestion_thresholds


# =====================================================
# 7. VALIDATE ENGINEERED FEATURES
# =====================================================

def validate_features(df, original_rows):
    """Check that feature engineering produced valid output."""

    # Feature engineering should not remove observations
    if len(df) != original_rows:
        raise ValueError(
            "Unexpected change in dataset row count."
        )

    # Validate time features
    if not df["hour"].between(0, 23).all():
        raise ValueError("Invalid hour values.")

    if not df["day_of_week"].between(0, 6).all():
        raise ValueError("Invalid day-of-week values.")

    # Validate cyclical features
    cyclical_columns = [
        "hour_sin",
        "hour_cos",
        "day_sin",
        "day_cos"
    ]

    for column in cyclical_columns:

        if not df[column].between(-1, 1).all():
            raise ValueError(
                f"Invalid cyclical values in {column}"
            )

    # Validate scaled features
    scaled_columns = [
        "temp_scaled",
        "rain_1h_scaled"
    ]

    for column in scaled_columns:

        if not df[column].between(0, 1).all():
            raise ValueError(
                f"Invalid scaled values in {column}"
            )

    # Validate binary indicators
    binary_columns = [
        "is_weekend",
        "is_holiday",
        "is_raining",
        "is_snowing",
        "is_severe_weather",
        "is_low_visibility",
        "is_high_temperature"
    ]

    for column in binary_columns:

        if not df[column].isin([0, 1]).all():
            raise ValueError(
                f"Invalid binary values in {column}"
            )

    # Validate one-hot encoding
    weather_columns = [
        column for column in df.columns
        if column.startswith("weather_")
        and column not in [
            "weather_main",
            "weather_description"
        ]
    ]

    if not df[weather_columns].sum(axis=1).eq(1).all():
        raise ValueError(
            "Invalid one-hot weather encoding."
        )

    # Validate congestion categories
    valid_categories = [
        "Low",
        "Medium",
        "High",
        "Severe"
    ]

    if not df["congestion_category"].isin(
        valid_categories
    ).all():
        raise ValueError(
            "Invalid congestion category."
        )

    if df.isna().any().any():
        raise ValueError(
            "Missing values detected in featured dataset."
        )

    logger.info(
        "All engineered feature validation checks passed"
    )


# =====================================================
# 8. FEATURE ENGINEERING WORKFLOW
# =====================================================

def engineer_features(df):
    """Run the complete feature engineering workflow."""

    original_rows = len(df)

    logger.info(
        "Before feature engineering: "
        "%d rows, %d columns",
        df.shape[0],
        df.shape[1]
    )

    df = create_time_features(df)

    df = create_weather_features(df)

    df, scaling_parameters = (
        scale_numerical_features(df)
    )

    df, congestion_thresholds = (
        create_congestion_category(df)
    )

    validate_features(df, original_rows)

    logger.info(
        "After feature engineering: "
        "%d rows, %d columns",
        df.shape[0],
        df.shape[1]
    )

    metadata = {
        "scaling_parameters": scaling_parameters,
        "congestion_thresholds": congestion_thresholds,
        "weather_categories": sorted(
            df["weather_main"].unique().tolist()
        ),
        "severe_weather": sorted(SEVERE_WEATHER),
        "low_visibility_weather": sorted(
            LOW_VISIBILITY_WEATHER
        )
    }

    return df, metadata


# =====================================================
# 9. MAIN ENTRY POINT
# =====================================================

def main():

    parser = argparse.ArgumentParser(
        description="Traffic feature engineering"
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable DEBUG-level logging"
    )

    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent

    input_path = (
        base_dir / "data" / "cleaned_traffic.csv"
    )

    output_path = (
        base_dir / "data" / "featured_traffic.csv"
    )

    metadata_path = (
        base_dir / "data" / "feature_metadata.json"
    )

    log_path = base_dir / "pipeline.log"

    configure_logging(
        log_path,
        debug=args.debug
    )

    logger.info(
        "===== TASK 2: FEATURE ENGINEERING STARTED ====="
    )

    try:

        df = load_cleaned_data(input_path)

        featured_df, metadata = engineer_features(df)

        featured_df.to_csv(
            output_path,
            index=False
        )

        logger.info(
            "Saved featured dataset: %s",
            output_path
        )

        with open(
            metadata_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metadata,
                file,
                indent=4
            )

        logger.info(
            "Saved feature metadata: %s",
            metadata_path
        )

        logger.info(
            "===== FEATURE ENGINEERING COMPLETED ====="
        )

        return 0

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError
    ) as exc:

        logger.error(
            "Feature engineering failed: %s",
            exc,
            exc_info=True
        )

        return 1


if __name__ == "__main__":
    sys.exit(main())
