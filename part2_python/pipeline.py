
"""
Part 2 Task 1: Pipeline
"""

import argparse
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

NUMERIC_COLUMNS = [
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "traffic_volume"
]

CATEGORICAL_COLUMNS = [
    "holiday",
    "weather_main",
    "weather_description"
]


def configure_logging(log_path, debug=False):
    """Configure console and file logging."""

    level = logging.DEBUG if debug else logging.INFO

    logger.setLevel(level)
    logger.propagate = False

    # Prevent duplicate logging handlers when
    # rerunning the script in Spyder
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | "
        "%(name)s | %(message)s"
    )

    # Console handler
    console_handler = logging.StreamHandler(
        sys.stdout
    )

    # File handler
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
# 2. LOAD RAW DATA
# =====================================================

def load_data(file_path):
    """Load the raw traffic CSV file."""

    try:

        df = pd.read_csv(
            file_path,
            keep_default_na=False,
            na_values=[""]
        )

        logger.info(
            "Successfully loaded raw CSV: %s",
            file_path
        )

        logger.info(
            "Raw dataset shape: %d rows, %d columns",
            df.shape[0],
            df.shape[1]
        )

        return df

    except (
        OSError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
        UnicodeError
    ) as exc:

        raise ValueError(
            f"Unable to load raw CSV: {exc}"
        ) from exc


# =====================================================
# 3. VALIDATE DATA SCHEMA
# =====================================================

def validate_schema(df):
    """Validate required columns before cleaning."""

    missing_columns = (
        REQUIRED_COLUMNS - set(df.columns)
    )

    if missing_columns:

        raise ValueError(
            f"Missing required columns: "
            f"{sorted(missing_columns)}"
        )

    if df.empty:

        raise ValueError(
            "The raw dataset contains no observations."
        )

    logger.info(
        "Schema validation passed: "
        "all %d required columns are present",
        len(REQUIRED_COLUMNS)
    )

    logger.debug(
        "Dataset columns: %s",
        df.columns.tolist()
    )


# =====================================================
# 4. STANDARDISE CATEGORICAL VALUES
# =====================================================

def clean_categorical_data(df):
    """Standardise categorical values."""

    df = df.copy()

    for column in CATEGORICAL_COLUMNS:

        original = df[column].copy()

        # Remove leading and trailing whitespace
        cleaned = (
            df[column]
            .astype("string")
            .str.strip()
        )

        if column == "weather_main":

            cleaned = cleaned.str.title()

        elif column == "weather_description":

            cleaned = cleaned.str.lower()

        elif column == "holiday":

            # Standardise the no-holiday label
            no_holiday = (
                cleaned.str.lower()
                .eq("none")
                .fillna(False)
            )

            cleaned = cleaned.mask(
                no_holiday,
                "None"
            )

        # Count values modified by standardisation
        changed_count = int(
            (
                original.astype("string")
                .fillna("<MISSING>")
                != cleaned.fillna("<MISSING>")
            ).sum()
        )

        if changed_count > 0:

            logger.warning(
                "Standardised %d rows in %s "
                "to resolve inconsistent text values",
                changed_count,
                column
            )

        else:

            logger.info(
                "No categorical standardisation "
                "required for %s",
                column
            )

        # Identify missing or empty categories
        missing_mask = (
            cleaned.isna()
            | cleaned.eq("").fillna(False)
        )

        missing_count = int(missing_mask.sum())

        if missing_count > 0:

            # Do not assume missing weather is clear
            # or missing holiday means no holiday
            cleaned = cleaned.mask(
                missing_mask,
                "Unknown"
            )

            logger.warning(
                "Replaced %d missing values in %s "
                "with 'Unknown'",
                missing_count,
                column
            )

        else:

            logger.info(
                "No missing categorical values in %s",
                column
            )

        df[column] = cleaned

    return df


# =====================================================
# 5. PARSE AND VALIDATE TIMESTAMPS
# =====================================================

def clean_datetime(df):
    """Convert timestamps and remove invalid dates."""

    df = df.copy()

    parsed_dates = pd.to_datetime(
        df["date_time"],
        errors="coerce"
    )

    invalid_mask = parsed_dates.isna()

    invalid_count = int(invalid_mask.sum())

    if invalid_count > 0:

        logger.warning(
            "Dropping %d rows because their "
            "timestamps are missing or invalid",
            invalid_count
        )

        df = df.loc[~invalid_mask].copy()

        parsed_dates = parsed_dates.loc[
            ~invalid_mask
        ]

    else:

        logger.info(
            "No missing or invalid timestamps found"
        )

    df["date_time"] = parsed_dates

    if df.empty:

        raise ValueError(
            "No observations remain after "
            "timestamp validation."
        )

    logger.info(
        "Successfully parsed date_time as datetime"
    )

    logger.debug(
        "Earliest timestamp: %s",
        df["date_time"].min()
    )

    logger.debug(
        "Latest timestamp: %s",
        df["date_time"].max()
    )

    return df


# =====================================================
# 6. VALIDATE NUMERICAL DATA TYPES
# =====================================================

def clean_numeric_types(df):
    """Convert numerical columns to numeric types."""

    df = df.copy()

    for column in NUMERIC_COLUMNS:

        converted = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        # Treat infinite values as invalid
        converted = converted.replace(
            [np.inf, -np.inf],
            np.nan
        )

        invalid_count = int(
            converted.isna().sum()
        )

        if invalid_count > 0:

            logger.warning(
                "Detected %d missing, nonnumeric "
                "or infinite values in %s",
                invalid_count,
                column
            )

        else:

            logger.info(
                "Numeric type validation passed: %s",
                column
            )

        df[column] = converted

    return df


# =====================================================
# 7. IDENTIFY AND REMOVE DUPLICATE ROWS
# =====================================================

def remove_duplicates(df):
    """Remove exact duplicate observations."""

    df = df.copy()

    rows_before = len(df)

    duplicate_count = int(
        df.duplicated().sum()
    )

    if duplicate_count > 0:

        df = df.drop_duplicates().copy()

        logger.warning(
            "Removed %d exact duplicate rows "
            "to avoid double-counting identical records",
            duplicate_count
        )

    else:

        logger.info(
            "No exact duplicate rows found"
        )

    logger.info(
        "Duplicate removal: %d rows before, "
        "%d rows after",
        rows_before,
        len(df)
    )

    # Identify repeated timestamps separately
    repeated_timestamp_count = int(
        df["date_time"].duplicated().sum()
    )

    if repeated_timestamp_count > 0:

        logger.warning(
            "Retained %d additional records with "
            "repeated timestamps because weather "
            "observations may differ",
            repeated_timestamp_count
        )

    return df


# =====================================================
# 8. DETECT AND HANDLE INVALID VALUES
# =====================================================

def handle_outliers(df):
    """
    Detect impossible or implausible measurements.

    Weather measurements are imputed using the
    median of valid observations from the same
    calendar month.

    Invalid traffic target values are removed
    instead of imputed.
    """

    df = df.copy()

    # ---------------------------------------------
    # 8A. Validate traffic volume
    # ---------------------------------------------

    invalid_traffic = (
        df["traffic_volume"].isna()
        | (df["traffic_volume"] < 0)
        | (df["traffic_volume"] % 1 != 0)
    )

    invalid_traffic_count = int(
        invalid_traffic.sum()
    )

    if invalid_traffic_count > 0:

        df = df.loc[~invalid_traffic].copy()

        logger.warning(
            "Dropped %d rows with missing, negative "
            "or noninteger traffic volume because "
            "traffic volume is a future ML target",
            invalid_traffic_count
        )

    else:

        logger.info(
            "Traffic volume validation passed"
        )

    if df.empty:

        raise ValueError(
            "No observations remain after "
            "traffic volume validation."
        )

    # ---------------------------------------------
    # 8B. Create temporary month column
    # ---------------------------------------------

    df["_imputation_month"] = (
        df["date_time"].dt.month
    )

    # ---------------------------------------------
    # 8C. Define invalid weather measurements
    # ---------------------------------------------

    invalid_rules = {

        "temp": (
            (df["temp"] <= 0)
            | (df["temp"] > 350)
        ),

        "rain_1h": (
            (df["rain_1h"] < 0)
            | (df["rain_1h"] > 9000)
        ),

        "snow_1h": (
            df["snow_1h"] < 0
        ),

        "clouds_all": (
            (df["clouds_all"] < 0)
            | (df["clouds_all"] > 100)
        )
    }

    # ---------------------------------------------
    # 8D. Process each numerical weather column
    # ---------------------------------------------

    for column, invalid_mask in invalid_rules.items():

        invalid_mask = (
            invalid_mask | df[column].isna()
        )

        affected_count = int(
            invalid_mask.sum()
        )

        if affected_count == 0:

            logger.info(
                "Outlier validation passed: %s",
                column
            )

            continue

        logger.warning(
            "Detected %d missing or implausible "
            "measurements in %s",
            affected_count,
            column
        )

        logger.debug(
            "Invalid original values in %s: %s",
            column,
            df.loc[
                invalid_mask, column
            ].tolist()
        )

        # Convert to float to support median values
        df[column] = df[column].astype(float)

        # Remove invalid readings before
        # calculating replacement medians
        df.loc[
            invalid_mask,
            column
        ] = np.nan

        # Calculate medians from valid values only
        monthly_medians = (
            df.groupby("_imputation_month")
            [column]
            .median()
        )

        global_median = df[column].median()

        logger.debug(
            "Monthly medians for %s: %s",
            column,
            monthly_medians.to_dict()
        )

        logger.debug(
            "Global median for %s: %.4f",
            column,
            global_median
        )

        if pd.isna(global_median):

            raise ValueError(
                f"No valid measurements available "
                f"for {column}"
            )

        # -----------------------------------------
        # 8E. Month-specific median imputation
        # -----------------------------------------

        for month in sorted(
            df["_imputation_month"].unique()
        ):

            month_mask = (
                (df["_imputation_month"] == month)
                & df[column].isna()
            )

            imputation_count = int(
                month_mask.sum()
            )

            if imputation_count == 0:

                continue

            replacement = monthly_medians.loc[
                month
            ]

            method = "monthly median"

            # Fallback if no valid observations
            # are available for a particular month
            if pd.isna(replacement):

                replacement = global_median

                method = "global median fallback"

            df.loc[
                month_mask,
                column
            ] = replacement

            logger.warning(
                "Imputed %d invalid %s readings "
                "for calendar month %d using %s "
                "of %.4f",
                imputation_count,
                column,
                month,
                method,
                replacement
            )

        logger.info(
            "Completed outlier handling for %s: "
            "%d affected rows",
            column,
            affected_count
        )

    # Remove temporary processing column
    df = df.drop(
        columns=["_imputation_month"]
    )

    # ---------------------------------------------
    # 8F. Check for duplicates created by imputation
    # ---------------------------------------------

    new_duplicate_count = int(
        df.duplicated().sum()
    )

    if new_duplicate_count > 0:

        df = df.drop_duplicates().copy()

        logger.warning(
            "Removed %d additional exact duplicate "
            "rows created after data imputation",
            new_duplicate_count
        )

    else:

        logger.info(
            "No additional duplicates after imputation"
        )

    return df


# =====================================================
# 9. FINAL DATA VALIDATION
# =====================================================

def validate_cleaned_data(df):
    """Verify that the cleaned dataset is valid."""

    if df.empty:

        raise ValueError(
            "The cleaned dataset is empty."
        )

    missing_values = int(
        df.isna().sum().sum()
    )

    if missing_values > 0:

        raise ValueError(
            f"{missing_values} missing values "
            f"remain in the cleaned dataset."
        )

    if df.duplicated().any():

        raise ValueError(
            "Exact duplicate rows remain."
        )

    if not pd.api.types.is_datetime64_any_dtype(
        df["date_time"]
    ):

        raise ValueError(
            "date_time is not a valid datetime column."
        )

    for column in NUMERIC_COLUMNS:

        if not np.isfinite(df[column]).all():

            raise ValueError(
                f"Invalid numerical values remain "
                f"in {column}"
            )

    if (
        (df["temp"] <= 0)
        | (df["temp"] > 350)
    ).any():

        raise ValueError(
            "Invalid temperature readings remain."
        )

    if not df["rain_1h"].between(
        0, 9000
    ).all():

        raise ValueError(
            "Invalid rainfall readings remain."
        )

    if (df["snow_1h"] < 0).any():

        raise ValueError(
            "Invalid snowfall readings remain."
        )

    if not df["clouds_all"].between(
        0, 100
    ).all():

        raise ValueError(
            "Invalid cloud cover readings remain."
        )

    if (
        (df["traffic_volume"] < 0)
        | (df["traffic_volume"] % 1 != 0)
    ).any():

        raise ValueError(
            "Invalid traffic volume readings remain."
        )

    logger.info(
        "All final data validation checks passed"
    )

    logger.info(
        "Remaining missing values: %d",
        missing_values
    )

    logger.info(
        "Remaining exact duplicates: %d",
        df.duplicated().sum()
    )


def clean_data(df):
    """Execute all cleaning stages sequentially."""

    original_rows = len(df)

    logger.info(
        "Starting data cleaning"
    )

    df = clean_categorical_data(df)

    df = clean_datetime(df)

    df = clean_numeric_types(df)

    df = remove_duplicates(df)

    df = handle_outliers(df)

    # Sort observations chronologically
    df = df.sort_values(
        "date_time",
        kind="stable"
    ).reset_index(drop=True)

    logger.info(
        "Sorted cleaned dataset chronologically"
    )

    # Ensure traffic volume is stored as integer
    df["traffic_volume"] = (
        df["traffic_volume"].astype(int)
    )

    validate_cleaned_data(df)

    logger.info(
        "Cleaning completed: %d rows, %d columns",
        df.shape[0],
        df.shape[1]
    )

    logger.info(
        "Total rows removed during cleaning: %d",
        original_rows - len(df)
    )

    return df


# =====================================================
# 10. MAIN ENTRY POINT
# =====================================================

def main():
    """Execute the complete data pipeline."""

    parser = argparse.ArgumentParser(
        description="Traffic data cleaning pipeline"
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable DEBUG-level logging"
    )

    args = parser.parse_args()

    # Locate the project folder automatically
    base_dir = Path(__file__).resolve().parent

    input_path = (
        base_dir / "data" / "raw_traffic.csv"
    )

    output_path = (
        base_dir / "data" / "cleaned_traffic.csv"
    )

    log_path = base_dir / "pipeline.log"

    # Configure logging only at the entry point
    try:

        configure_logging(
            log_path,
            debug=args.debug
        )

    except OSError as exc:

        sys.stderr.write(
            f"Unable to initialise logging: {exc}\n"
        )

        return 1

    logger.info(
        "===== TASK 1: DATA PIPELINE STARTED ====="
    )

    try:

        # Stage 1: Load raw data
        df = load_data(input_path)

        # Stage 2: Validate schema
        validate_schema(df)

        # Stage 3: Clean and validate data
        cleaned_df = clean_data(df)

        # Stage 4: Save cleaned output
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        cleaned_df.to_csv(
            output_path,
            index=False
        )

        logger.info(
            "Successfully saved cleaned dataset: %s",
            output_path
        )

        logger.info(
            "===== DATA PIPELINE COMPLETED ====="
        )

        return 0

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        OverflowError
    ) as exc:

        logger.error(
            "Pipeline failed: %s",
            exc,
            exc_info=True
        )

        return 1


if __name__ == "__main__":
    sys.exit(main())
