
"""
Part 2 Task 4: Mini Traffic Analytics Application
"""

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


# =====================================================
# 1. LOGGER AND CONFIGURATION
# =====================================================

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = {
    "date_time",
    "traffic_volume",
    "temp",
    "weather_main",
    "hour",
    "is_weekend",
    "congestion_category"
}

CONGESTION_THRESHOLD = 5500


def configure_logging(log_path, debug=False):
    """Configure console and file logging."""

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

    console_handler = logging.StreamHandler(
        sys.stderr
    )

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
# 2. LOAD AND VALIDATE DATA
# =====================================================

def load_data(file_path):
    """Load the feature-engineered dataset."""

    df = pd.read_csv(
        file_path,
        keep_default_na=False
    )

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
            "The traffic dataset is empty."
        )

    df["date_time"] = pd.to_datetime(
        df["date_time"],
        errors="raise"
    )

    if df["date_time"].isna().any():

        raise ValueError(
            "Missing timestamps detected."
        )

    numeric_columns = [
        "traffic_volume",
        "temp",
        "hour",
        "is_weekend"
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

    if not df["hour"].between(0, 23).all():

        raise ValueError(
            "Invalid hour values detected."
        )

    if not df["is_weekend"].isin([0, 1]).all():

        raise ValueError(
            "Invalid weekend indicator."
        )

    if (df["traffic_volume"] < 0).any():

        raise ValueError(
            "Negative traffic volumes detected."
        )

    if (df["temp"] <= 0).any():

        raise ValueError(
            "Invalid temperature readings detected."
        )

    if not df["hour"].eq(
        df["date_time"].dt.hour
    ).all():

        raise ValueError(
            "Hour feature does not match timestamp."
        )

    if not df["is_weekend"].eq(
        (df["date_time"].dt.dayofweek >= 5).astype(int)
    ).all():

        raise ValueError(
            "Weekend feature does not match timestamp."
        )

    logger.info(
        "Loaded featured dataset: %d rows, %d columns",
        df.shape[0],
        df.shape[1]
    )

    logger.info(
        "Available date range: %s to %s",
        df["date_time"].min(),
        df["date_time"].max()
    )

    return df


# =====================================================
# 3. INPUT VALIDATION FUNCTIONS
# =====================================================

def validate_date(date_text):
    """Validate a date in YYYY-MM-DD format."""

    try:

        parsed_date = datetime.strptime(
            date_text,
            "%Y-%m-%d"
        )

        # Enforce exact date format
        if parsed_date.strftime(
            "%Y-%m-%d"
        ) != date_text:

            raise ValueError

        return parsed_date.date()

    except ValueError as exc:

        raise ValueError(
            "Invalid date. Use YYYY-MM-DD format."
        ) from exc


def validate_hour(hour_text):
    """Validate an hour between 0 and 23."""

    try:

        hour = int(hour_text)

    except ValueError as exc:

        raise ValueError(
            "Hour must be a whole number."
        ) from exc

    if not 0 <= hour <= 23:

        raise ValueError(
            "Hour must be between 0 and 23."
        )

    return hour


def validate_threshold(threshold_text):
    """Validate a non-negative traffic threshold."""

    try:

        threshold = int(threshold_text)

    except ValueError as exc:

        raise ValueError(
            "Traffic threshold must be a whole number."
        ) from exc

    if threshold < 0:

        raise ValueError(
            "Traffic threshold cannot be negative."
        )

    return threshold


def validate_day_type(day_type):
    """Validate weekday or weekend selection."""

    day_type = day_type.strip().lower()

    if day_type not in ["weekday", "weekend"]:

        raise ValueError(
            "Day type must be weekday or weekend."
        )

    return day_type


def validate_weather(df, weather):
    """Validate weather against available categories."""

    weather = weather.strip().lower()

    available = {
        str(category).lower(): str(category)
        for category in df["weather_main"].unique()
    }

    if weather not in available:

        raise ValueError(
            "Unknown weather condition. "
            f"Available conditions: "
            f"{', '.join(sorted(available.values()))}"
        )

    return available[weather]


# =====================================================
# 4. COMMAND 1: QUERY TRAFFIC BY DATE AND HOUR
# =====================================================

def query_traffic(df, date_text, hour_text):
    """Retrieve traffic observations for a date and hour."""

    date = validate_date(date_text)

    hour = validate_hour(hour_text)

    result = df.loc[
        (df["date_time"].dt.date == date)
        & (df["hour"] == hour)
    ].copy()

    return result


def display_traffic_query(result, date_text, hour):
    """Display query results to the end user."""

    print("\n--- Traffic Query Results ---")

    print(f"Date: {date_text}")

    print(f"Hour: {hour:02d}:00")

    if result.empty:

        print(
            "No recorded traffic observations "
            "are available for this date and hour."
        )

        return

    average_volume = result[
        "traffic_volume"
    ].mean()

    average_temp = result["temp"].mean()

    weather = ", ".join(
        sorted(result["weather_main"].unique())
    )

    categories = ", ".join(
        sorted(
            result["congestion_category"].unique()
        )
    )

    print(
        f"Recorded observations: {len(result):,}"
    )

    print(
        f"Average traffic volume: "
        f"{average_volume:,.0f} vehicles"
    )

    print(
        f"Average temperature: "
        f"{average_temp:.2f} K"
    )

    print(f"Weather conditions: {weather}")

    print(f"Congestion category: {categories}")

    if len(result) > 1:

        print(
            "Note: Multiple observations exist "
            "for this date and hour."
        )


# =====================================================
# 5. COMMAND 2: IDENTIFY HIGH-TRAFFIC PERIODS
# =====================================================

def identify_high_traffic(df, threshold):
    """Identify hours with frequent high traffic."""

    threshold = validate_threshold(str(threshold))

    analysis = df.copy()

    analysis["high_traffic"] = (
        analysis["traffic_volume"] > threshold
    ).astype(int)

    summary = (
        analysis.groupby("hour")
        .agg(
            total_records=(
                "traffic_volume", "count"
            ),
            high_traffic_records=(
                "high_traffic", "sum"
            ),
            average_traffic=(
                "traffic_volume", "mean"
            )
        )
    )

    summary["high_traffic_percentage"] = (
        summary["high_traffic_records"]
        / summary["total_records"]
        * 100
    )

    summary = summary.sort_values(
        [
            "high_traffic_percentage",
            "average_traffic"
        ],
        ascending=False
    )

    return summary


def display_high_traffic(summary, threshold):
    """Display high-traffic periods."""

    print("\n--- High-Traffic Periods ---")

    print(
        f"Traffic threshold: greater than "
        f"{threshold:,} vehicles"
    )

    print("\nTop five hours by high-traffic frequency:")

    top_five = summary.head(5)

    for hour, row in top_five.iterrows():

        print(
            f"{int(hour):02d}:00 | "
            f"Average: "
            f"{row['average_traffic']:,.0f} | "
            f"High traffic: "
            f"{row['high_traffic_percentage']:.2f}% | "
            f"Records: "
            f"{int(row['total_records']):,}"
        )

    total_high = int(
        summary["high_traffic_records"].sum()
    )

    total_records = int(
        summary["total_records"].sum()
    )

    overall_percentage = (
        total_high / total_records * 100
    )

    print(
        f"\nTotal high-traffic observations: "
        f"{total_high:,}"
    )

    print(
        f"Overall high-traffic percentage: "
        f"{overall_percentage:.2f}%"
    )


# =====================================================
# 6. COMMAND 3: COMPARE WEEKDAY AND WEEKEND
# =====================================================

def compare_weekday_weekend(df):
    """Compare traffic patterns by day type."""

    summary = (
        df.groupby("is_weekend")
        .agg(
            records=("traffic_volume", "count"),
            average_traffic=("traffic_volume", "mean"),
            median_traffic=("traffic_volume", "median")
        )
    )

    if not {0, 1}.issubset(summary.index):

        raise ValueError(
            "Both weekday and weekend observations "
            "are required."
        )

    hourly = (
        df.groupby(
            ["is_weekend", "hour"]
        )["traffic_volume"]
        .mean()
    )

    summary["peak_hour"] = [
        int(hourly.loc[day_type].idxmax())
        for day_type in summary.index
    ]

    summary["peak_average"] = [
        float(hourly.loc[day_type].max())
        for day_type in summary.index
    ]

    summary = summary.rename(
        index={
            0: "Weekday",
            1: "Weekend"
        }
    )

    return summary


def display_day_comparison(summary):
    """Display weekday and weekend findings."""

    print("\n--- Weekday vs Weekend Traffic ---")

    for day_type, row in summary.iterrows():

        print(f"\n{day_type}")

        print(
            f"Recorded observations: "
            f"{int(row['records']):,}"
        )

        print(
            f"Average traffic: "
            f"{row['average_traffic']:,.0f} vehicles"
        )

        print(
            f"Median traffic: "
            f"{row['median_traffic']:,.0f} vehicles"
        )

        print(
            f"Peak hour: "
            f"{int(row['peak_hour']):02d}:00"
        )

        print(
            f"Peak average traffic: "
            f"{row['peak_average']:,.0f} vehicles"
        )

    weekday_average = summary.loc[
        "Weekday", "average_traffic"
    ]

    weekend_average = summary.loc[
        "Weekend", "average_traffic"
    ]

    difference = (
        weekday_average - weekend_average
    )

    print(
        f"\nWeekday minus weekend average: "
        f"{difference:,.0f} vehicles"
    )


# =====================================================
# 7. COMMAND 4: RECOMMEND TRAVEL WINDOWS
# =====================================================

def recommend_travel(
    df,
    day_type,
    start_hour,
    end_hour,
    weather=None
):
    """
    Recommend historically lower-traffic hours.

    Recommendations are based on historical averages,
    not real-time traffic forecasts.
    """

    day_type = validate_day_type(day_type)

    start_hour = validate_hour(str(start_hour))

    end_hour = validate_hour(str(end_hour))

    if start_hour > end_hour:

        raise ValueError(
            "Start hour cannot be later than end hour."
        )

    weekend_flag = (
        1 if day_type == "weekend" else 0
    )

    filtered = df.loc[
        (df["is_weekend"] == weekend_flag)
        & df["hour"].between(
            start_hour, end_hour
        )
    ].copy()

    # Optional weather condition
    if weather:

        weather = validate_weather(
            df, weather
        )

        filtered = filtered.loc[
            filtered["weather_main"] == weather
        ].copy()

    if filtered.empty:

        return pd.DataFrame()

    summary = (
        filtered.groupby("hour")
        .agg(
            average_traffic=(
                "traffic_volume", "mean"
            ),
            records=(
                "traffic_volume", "count"
            )
        )
    )

    # Avoid recommendations based on very few records
    minimum_records = 30

    eligible = summary.loc[
        summary["records"] >= minimum_records
    ].copy()

    if eligible.empty:

        logger.warning(
            "No travel windows have at least "
            "%d observations for the selected filters",
            minimum_records
        )

        return pd.DataFrame()

    recommendations = eligible.sort_values(
        "average_traffic",
        ascending=True
    ).head(3)

    return recommendations


def display_recommendations(
    recommendations,
    day_type,
    start_hour,
    end_hour,
    weather=None
):
    """Display recommended historical travel windows."""

    print("\n--- Recommended Travel Windows ---")

    print(f"Day type: {day_type.title()}")

    print(
        f"Departure hours: "
        f"{start_hour:02d}:00 to "
        f"{end_hour:02d}:00"
    )

    print(
        f"Weather: {weather if weather else 'All'}"
    )

    if recommendations.empty:

        print(
            "Insufficient historical observations "
            "to provide a reliable recommendation."
        )

        return

    print(
        "\nRecommended hours ranked by "
        "lowest average traffic:"
    )

    for rank, (hour, row) in enumerate(
        recommendations.iterrows(),
        start=1
    ):

        next_hour = (int(hour) + 1) % 24

        print(
            f"{rank}. "
            f"{int(hour):02d}:00-"
            f"{next_hour:02d}:00 | "
            f"Average traffic: "
            f"{row['average_traffic']:,.0f} | "
            f"Records: {int(row['records']):,}"
        )

    best_hour = int(
        recommendations.index[0]
    )

    best_average = recommendations.iloc[0][
        "average_traffic"
    ]

    next_hour = (best_hour + 1) % 24

    print(
        f"\nRecommendation: For a {day_type} "
        f"journey, consider travelling between "
        f"{best_hour:02d}:00 and "
        f"{next_hour:02d}:00, when historical "
        f"traffic averages approximately "
        f"{best_average:,.0f} vehicles."
    )

    print(
        "\nNote: Recommendations are based on "
        "historical traffic volume, not real-time "
        "conditions, travel speeds or journey times."
    )


# =====================================================
# 8. COMMAND 5: ANALYSE TRAFFIC BY WEATHER
# =====================================================

def query_weather(df, weather):
    """Retrieve traffic observations for a weather type."""

    weather = validate_weather(df, weather)

    result = df.loc[
        df["weather_main"] == weather
    ].copy()

    return result


def display_weather_query(result, weather):
    """Display weather-related traffic insights."""

    print("\n--- Weather and Traffic Analysis ---")

    print(f"Weather condition: {weather}")

    if result.empty:

        print("No matching observations found.")

        return

    average_traffic = result[
        "traffic_volume"
    ].mean()

    average_temp = result["temp"].mean()

    high_traffic_count = int(
        (
            result["traffic_volume"]
            > CONGESTION_THRESHOLD
        ).sum()
    )

    high_traffic_percentage = (
        high_traffic_count / len(result) * 100
    )

    print(
        f"Recorded observations: {len(result):,}"
    )

    print(
        f"Average traffic volume: "
        f"{average_traffic:,.0f} vehicles"
    )

    print(
        f"Average temperature: "
        f"{average_temp:.2f} K"
    )

    print(
        f"Observations above "
        f"{CONGESTION_THRESHOLD:,} vehicles: "
        f"{high_traffic_count:,}"
    )

    print(
        f"High-traffic probability: "
        f"{high_traffic_percentage:.2f}%"
    )

    print("\nCongestion category distribution:")

    categories = (
        result["congestion_category"]
        .value_counts()
        .reindex(
            ["Low", "Medium", "High", "Severe"],
            fill_value=0
        )
    )

    for category, count in categories.items():

        percentage = (
            count / len(result) * 100
        )

        print(
            f"{category}: "
            f"{count:,} ({percentage:.2f}%)"
        )

    if len(result) < 30:

        print(
            "\nCaution: This weather condition "
            "has fewer than 30 observations. "
            "Results may not be representative."
        )


# =====================================================
# 9. DISPLAY APPLICATION MENU
# =====================================================

def display_menu():
    """Display available commands to the end user."""

    print("\n" + "=" * 55)

    print("SMART CITY TRAFFIC ANALYTICS APPLICATION")

    print("=" * 55)

    print("1. Query traffic by date and hour")

    print("2. Identify high-traffic periods")

    print("3. Compare weekday and weekend traffic")

    print("4. Recommend lower-traffic travel windows")

    print("5. Analyse traffic by weather condition")

    print("0. Exit application")

    print("=" * 55)


# =====================================================
# 10. INTERACTIVE APPLICATION LOOP
# =====================================================

def run_application(df):
    """Run the menu-driven command-line application."""

    print("\nWelcome to Smart City Traffic Analytics.")

    print(
        f"Dataset contains {len(df):,} "
        "recorded observations."
    )

    print(
        "Available dates: "
        f"{df['date_time'].min().date()} to "
        f"{df['date_time'].max().date()}"
    )

    while True:

        display_menu()

        choice = input(
            "Select a command (0-5): "
        ).strip()

        try:

            # -------------------------------------
            # Command 0: Exit
            # -------------------------------------

            if choice == "0":

                logger.info(
                    "Command invoked: exit"
                )

                print(
                    "\nThank you for using "
                    "Traffic Analytics."
                )

                break

            # -------------------------------------
            # Command 1: Date and hour
            # -------------------------------------

            elif choice == "1":

                date_text = input(
                    "Enter date (YYYY-MM-DD): "
                ).strip()

                hour_text = input(
                    "Enter hour (0-23): "
                ).strip()

                logger.info(
                    "Command invoked: query_traffic | "
                    "date=%r | hour=%r",
                    date_text,
                    hour_text
                )

                result = query_traffic(
                    df,
                    date_text,
                    hour_text
                )

                if result.empty:

                    logger.warning(
                        "No observations found for "
                        "date=%s, hour=%s",
                        date_text,
                        hour_text
                    )

                display_traffic_query(
                    result,
                    date_text,
                    int(hour_text)
                )

            # -------------------------------------
            # Command 2: High traffic
            # -------------------------------------

            elif choice == "2":

                threshold_text = input(
                    "Enter traffic threshold "
                    "[default 5500]: "
                ).strip()

                if threshold_text == "":

                    threshold_text = "5500"

                logger.info(
                    "Command invoked: "
                    "identify_high_traffic | "
                    "threshold=%r",
                    threshold_text
                )

                threshold = validate_threshold(
                    threshold_text
                )

                summary = identify_high_traffic(
                    df,
                    threshold
                )

                display_high_traffic(
                    summary,
                    threshold
                )

            # -------------------------------------
            # Command 3: Day-type comparison
            # -------------------------------------

            elif choice == "3":

                logger.info(
                    "Command invoked: "
                    "compare_weekday_weekend | "
                    "arguments=none"
                )

                summary = (
                    compare_weekday_weekend(df)
                )

                display_day_comparison(summary)

            # -------------------------------------
            # Command 4: Travel recommendations
            # -------------------------------------

            elif choice == "4":

                day_type = input(
                    "Enter day type "
                    "(weekday/weekend): "
                ).strip()

                start_text = input(
                    "Earliest departure hour (0-23): "
                ).strip()

                end_text = input(
                    "Latest departure hour (0-23): "
                ).strip()

                weather = input(
                    "Weather condition "
                    "(press Enter for all): "
                ).strip()

                logger.info(
                    "Command invoked: recommend_travel | "
                    "day_type=%r | start_hour=%r | "
                    "end_hour=%r | weather=%r",
                    day_type,
                    start_text,
                    end_text,
                    weather or "All"
                )

                day_type = validate_day_type(
                    day_type
                )

                start_hour = validate_hour(
                    start_text
                )

                end_hour = validate_hour(
                    end_text
                )

                recommendations = recommend_travel(
                    df,
                    day_type,
                    start_hour,
                    end_hour,
                    weather or None
                )

                display_recommendations(
                    recommendations,
                    day_type,
                    start_hour,
                    end_hour,
                    weather or None
                )

            # -------------------------------------
            # Command 5: Weather query
            # -------------------------------------

            elif choice == "5":

                available_weather = sorted(
                    df["weather_main"].unique()
                )

                print(
                    "\nAvailable weather conditions:"
                )

                print(
                    ", ".join(available_weather)
                )

                weather = input(
                    "Enter weather condition: "
                ).strip()

                logger.info(
                    "Command invoked: query_weather | "
                    "weather=%r",
                    weather
                )

                result = query_weather(
                    df,
                    weather
                )

                display_weather_query(
                    result,
                    validate_weather(df, weather)
                )

            # -------------------------------------
            # Invalid menu command
            # -------------------------------------

            else:

                raise ValueError(
                    "Invalid command. "
                    "Please select a number from 0 to 5."
                )

        except ValueError as exc:

            # Log a clear error without raw traceback
            logger.error(
                "Invalid input for command %r: %s",
                choice,
                exc
            )

            print(
                f"\nInvalid input: {exc}"
            )

            print("Please try again.")


# =====================================================
# 11. MAIN ENTRY POINT
# =====================================================

def main():
    """Start the traffic analytics application."""

    parser = argparse.ArgumentParser(
        description="Smart City Traffic Analytics CLI"
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable DEBUG-level logging"
    )

    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent

    input_path = (
        base_dir / "data" / "featured_traffic.csv"
    )

    log_path = base_dir / "pipeline.log"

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
        "===== TASK 4: APPLICATION STARTED ====="
    )

    try:

        df = load_data(input_path)

        run_application(df)

        logger.info(
            "===== APPLICATION CLOSED NORMALLY ====="
        )

        return 0

    except (KeyboardInterrupt, EOFError):

        logger.info(
            "Application terminated by user "
            "or end of input"
        )

        print("\nApplication closed.")

        return 0

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError
    ) as exc:

        logger.error(
            "Application failed: %s",
            exc,
            exc_info=True
        )

        print(
            "\nUnable to start or continue "
            "the application. Please check pipeline.log."
        )

        return 1


if __name__ == "__main__":
    sys.exit(main())
