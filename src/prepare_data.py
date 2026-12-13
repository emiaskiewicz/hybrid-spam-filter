from pathlib import Path
import pandas as pd
from logger import setup_logger

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "data" / "cleaned"
LOG_PATH = BASE_DIR / "logs" / "base_data_preprocessing.log"

LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
logger = setup_logger(LOG_PATH)

def load_csv(file_path: Path) -> pd.DataFrame:
    df = pd.read_csv(file_path, memory_map=True, low_memory=False)
    logger.info(f"Loaded {file_path.name} with shape {df.shape}")
    return df

def validate_columns(df: pd.DataFrame) -> None:
    required_columns = {"Subject", "Message", "Label"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        error_message = f"Missing required columns: {sorted(missing_columns)}"
        logger.error(error_message)
        raise ValueError(error_message)

def normalize_label_values(df: pd.DataFrame) -> pd.DataFrame:
    df["Label"] = df["Label"].astype("string").str.strip().str.replace(r"\s+", " ", regex=True).str.lower()
    logger.info("Normalized 'Label' values")

    return df

def remove_invalid_labels(df: pd.DataFrame) -> pd.DataFrame:
    valid_labels = {"spam", "ham"}
    valid_mask = df["Label"].isin(valid_labels)
    removed_rows = int((~valid_mask).sum())

    if removed_rows:
        logger.warning(f"Removed rows with invalid labels: {removed_rows}")

    return df.loc[valid_mask].copy()

def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    #calculate missing values percentage
    total_cells = df.shape[0] * df.shape[1]
    total_missing = df.isna().sum().sum()
    missing_percent = (total_missing / total_cells) * 100 if total_cells > 0 else 0.0
    logger.info(f"Missing values: {total_missing} ({missing_percent:.4f}% of dataset)")

    #normalize column names
    df.columns = df.columns.str.strip().str.replace(r"\s+", "_", regex=True)
    logger.info("Normalized column names")

    if "Spam/Ham" in df.columns:
        df = df.rename(columns={"Spam/Ham": "Label"})

    #validate columns and clean labels
    validate_columns(df)
    df = normalize_label_values(df)
    df = remove_invalid_labels(df)

    #remove metadata columns
    metadata_columns = [column for column in ("Message_ID", "Date") if column in df.columns]
    df = df.drop(columns=metadata_columns)
    logger.info(f"Removed metadata columns: {metadata_columns}")

    #clean text columns
    text_columns = ["Subject", "Message"]
    df[text_columns] = df[text_columns].apply(lambda column: column.astype("string").fillna("").str.strip())

    #remove empty emails
    rows_before = df.shape[0]
    empty_email_mask = df["Subject"].eq("") & df["Message"].eq("")
    df = df.loc[~empty_email_mask].copy()
    removed_empty_rows = rows_before - df.shape[0]
    logger.info(f"Removed emails with empty subject and message: {removed_empty_rows}")

    #remove emails with conflicting labels
    rows_before = df.shape[0]
    label_counts = df.groupby(text_columns)["Label"].transform("nunique")
    conflicting_label_mask = label_counts.gt(1)
    df = df.loc[~conflicting_label_mask].copy()
    removed_conflicting_rows = rows_before - df.shape[0]
    logger.info(f"Removed emails with conflicting labels: {removed_conflicting_rows}")

    #remove duplicate emails
    rows_before = df.shape[0]
    df = df.drop_duplicates(subset=text_columns)
    removed_duplicate_rows = rows_before - df.shape[0]
    logger.info(f"Removed duplicate emails by subject and message: {removed_duplicate_rows}")

    #validate cleaned dataset
    if df.empty:
        logger.error("Dataset is empty after cleaning")
        raise ValueError("Dataset is empty after cleaning")

    if set(df["Label"].unique()) != {"spam", "ham"}:
        logger.error("Dataset does not contain both spam and ham classes")
        raise ValueError("Dataset does not contain both spam and ham classes")

    df = df.reset_index(drop=True)

    return df

def log_dataset_summary(df: pd.DataFrame) -> None:
    logger.info(f"Final dataset shape: {df.shape}")
    logger.info(f"Number of rows: {df.shape[0]}")
    logger.info(f"Number of columns: {df.shape[1]}")

    class_counts = df["Label"].value_counts(dropna=False)
    class_percentages = df["Label"].value_counts(normalize=True, dropna=False) * 100

    logger.info(f"Number of classes in 'Label': {df['Label'].nunique(dropna=False)}")
    logger.info("Class distribution (counts):")
    for label, count in class_counts.items():
        logger.info(f"{label}: {count}")

    logger.info("Class distribution (percentages):")
    for label, percentage in class_percentages.items():
        logger.info(f"{label}: {percentage:.4f}%")

    logger.info("Unique labels:")
    for label in sorted(df["Label"].unique()):
        logger.info(f"  {label}")

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    file = RAW_DATA_DIR / "enron_spam_data.csv"

    if not file.is_file():
        logger.error(f"Input file not found: {file}")
        raise FileNotFoundError(file)

    logger.info(f"Found file {file.name} to process")

    df = load_csv(file)
    df = clean_dataframe(df)
    logger.info(f"Shape after cleaning: {df.shape}")

    output_path = OUTPUT_DIR / "enron_processed.csv"
    log_dataset_summary(df)
    df.to_csv(output_path, index=False)
    logger.info(f"Saved dataset to {output_path}")

if __name__ == "__main__":
    main()
