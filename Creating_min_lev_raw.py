from pathlib import Path
import pickle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Configuration
COHORT_PATH = Path("~/cohort1_DiffWalk_exclude0last_otherfeatures.csv").expanduser()
PAXMIN_11_12_PATH = Path("~/NHANES physical activity/2011-2012/Minute Data/PAXMIN_G.xpt").expanduser()
PAXMIN_13_14_PATH = Path("~/NHANES physical activity/2013-2014/Minute Data/PAXMIN_H.xpt").expanduser()
OUTPUT_PKL_PATH = Path("min_lev_raw.pkl")

SELECTED_COLS = ["SEQN", "PAXSSNMP", "PAXDAYM", "PAXMTSM", "PAXPREDM"]
EXCLUDED_DAYS = {b"1", b"9"}
CHUNK_SIZE = 100_000
MIN_PAXMTSM = 0.001


def load_filtered_nhanes_minutes(
    sas_path: Path,
    cohort_seqn: pd.Series,
    columns: list[str] = SELECTED_COLS,
    chunksize: int = CHUNK_SIZE,
) -> pd.DataFrame:
    """Read an NHANES minute-level SAS file in chunks and filter to cohort SEQNs."""
    chunks: list[pd.DataFrame] = []
    with pd.read_sas(sas_path, chunksize=chunksize) as reader:
        for chunk in reader:
            filtered = chunk.loc[chunk["SEQN"].isin(cohort_seqn), columns]
            if not filtered.empty:
                chunks.append(filtered)

    if not chunks:
        return pd.DataFrame(columns=columns)

    return pd.concat(chunks, axis=0, ignore_index=True)


def main() -> None:
    cohort_df = pd.read_csv(COHORT_PATH)
    cohort_seqn = cohort_df["SEQN"].dropna().unique()

    pa_min_1112 = load_filtered_nhanes_minutes(PAXMIN_11_12_PATH, cohort_seqn)
    pa_min_1314 = load_filtered_nhanes_minutes(PAXMIN_13_14_PATH, cohort_seqn)

    pa_min = pd.concat([pa_min_1112, pa_min_1314], axis=0, ignore_index=True)
    print(f"Unique SEQNs in combined minute data: {pa_min['SEQN'].nunique()}")

    # Clean missing/invalid activity counts and filter out excluded days
    pa_min["PAXMTSM"] = pa_min["PAXMTSM"].replace(-0.01, np.nan)
    print("\nPAXMTSM summary before filtering days:")
    print(pa_min["PAXMTSM"].describe())

    pa_clean = pa_min.loc[~pa_min["PAXDAYM"].isin(EXCLUDED_DAYS)].copy()
    pa_clean["PAXDAYM"] = pa_clean["PAXDAYM"].astype(int)
    pa_clean.loc[pa_clean["PAXMTSM"] < MIN_PAXMTSM, "PAXMTSM"] = MIN_PAXMTSM

    # Assign a 0-based minute index within each participant-day
    pa_clean["ID"] = pa_clean.groupby(["SEQN", "PAXDAYM"]).cumcount()

    print("\nPAXMTSM summary after cleaning:")
    print(pa_clean["PAXMTSM"].describe())

    log_paxmtsm = np.log(pa_clean["PAXMTSM"])
    print("\nLog(PAXMTSM) summary:")
    print(log_paxmtsm.describe())

    # Optional quick inspection plots
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(pa_clean["PAXMTSM"].dropna(), bins=50)
    axes[0].set_title("PAXMTSM")
    axes[1].hist(log_paxmtsm.dropna(), bins=50)
    axes[1].set_title("log(PAXMTSM)")
    plt.tight_layout()
    plt.show()

    with OUTPUT_PKL_PATH.open("wb") as file:
        pickle.dump(pa_clean, file)

    print(f"Data successfully saved to {OUTPUT_PKL_PATH}")


if __name__ == "__main__":
    main()