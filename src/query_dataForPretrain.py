import pandas as pd
import sys
import os
import pickle
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    PowerTransformer,
)
import numpy as np


def query_data_for_pretrain_function(
    csv_path,
    conditions,
    column_names,
    output_dir,
    prefix_fwd,
    suffix_rev,
    scaler_name,
    targetlength,
    duplication,
    randomonly,
    r_num,
    strictlen,
):
    """
    Process SELEX data for pretraining
    Args:
        csv_path: Path to input CSV file
        conditions: List of condition strings (e.g., ["Round1_Count >= 1"])
        column_names: Comma-separated string of column names
        output_dir: Output directory path
        prefix_fwd: Forward primer sequence
        suffix_rev: Reverse primer sequence
        scaler_name: Scaler name for preprocessing
        targetlength: Target sequence length
        duplication: Duplication strategy ("+", "log", "only1", "-")
        randomonly: Random region only flag ("+", "-")
        r_num: Round number or "ALL"
        strictlen: Strict length flag ("+", "-")
    """

    if isinstance(column_names, str):
        column_names = column_names.split(",")


    if isinstance(conditions, str):
        conditions = [conditions]


    if isinstance(targetlength, str):
        targetlength = int(targetlength)

    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(csv_path)

    filtered_df = df

    if r_num != "ALL":
        for condition in conditions:
            filtered_df = filtered_df.query(condition)

    if r_num == "ALL":
        info_df = filtered_df.filter(regex=r"Round\d+_Count")
    else:
        info_df = filtered_df.filter(like=f"Round{r_num}")

    result_df = pd.concat([filtered_df.iloc[:, 1], info_df], axis=1)

    if strictlen == "+":
        result_df = result_df[result_df.iloc[:, 0].str.len() == targetlength]

    if randomonly == "+":
        result_df.iloc[:, 0] = result_df.iloc[:, 0].astype(str)
    else:
        result_df.iloc[:, 0] = (
            prefix_fwd + result_df.iloc[:, 0].astype(str) + suffix_rev
        )

    print(result_df)

    def replicate_row(row):
        if r_num == "ALL":
            count_columns = [
                col for col in row.index if "Count" in col and "Round" in col
            ]
            count = int(sum([row[col] for col in count_columns]))
        else:
            column_name = f"Round{r_num}_Count"
            count = row[column_name]
        return pd.concat([row.to_frame().T] * count, ignore_index=True)

    def log_replicate_row(row):
        if r_num == "ALL":
            count_columns = [
                col for col in row.index if "Count" in col and "Round" in col
            ]
            count = int(sum([row[col] for col in count_columns]))
        else:
            column_name = f"Round{r_num}_Count"
            count = row[column_name]
        count = int(np.ceil(np.log(count)) + 1)
        return pd.concat([row.to_frame().T] * count, ignore_index=True)

    if duplication == "+":
        result_df = pd.concat(
            result_df.apply(replicate_row, axis=1).to_list(), ignore_index=True
        )
    elif duplication == "log":
        result_df = pd.concat(
            result_df.apply(log_replicate_row, axis=1).to_list(), ignore_index=True
        )
    elif duplication == "only1":
        result_df = result_df[result_df[f"Round{r_num}_Count"] == 1]
    elif duplication == "-":
        pass
    else:
        raise ValueError("duplication value is invalid please correct.")

    print("result_df-shape", result_df.shape)

    result_df.sample(frac=1, random_state=42).to_csv(
        f"{output_dir}/train.csv", index=False
    )


def main():
    """Main function for backward compatibility with sys.argv approach"""
    if len(sys.argv) < 12:
        raise ValueError("Insufficient arguments provided")

    csv_path = sys.argv[1]
    conditions = sys.argv[2:-10]
    column_names = sys.argv[-10].split(",")
    output_dir = sys.argv[-9]
    prefix_fwd = sys.argv[-8]
    suffix_rev = sys.argv[-7]
    scaler_name = sys.argv[-6]
    targetlength = int(sys.argv[-5])
    duplication = sys.argv[-4]
    randomonly = sys.argv[-3]
    r_num = sys.argv[-2]
    strictlen = sys.argv[-1]

    query_data_for_pretrain_function(
        csv_path,
        conditions,
        column_names,
        output_dir,
        prefix_fwd,
        suffix_rev,
        scaler_name,
        targetlength,
        duplication,
        randomonly,
        r_num,
        strictlen,
    )


if __name__ == "__main__":
    main()
