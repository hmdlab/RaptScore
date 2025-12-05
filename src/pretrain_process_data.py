import os
import sys
import json
from datetime import datetime
import argparse


CONFIG_FILE = "config/pretrain_config.json"


def load_config():
    with open(CONFIG_FILE, "r") as f:
        return json.load(f)


def process_data(data_name, config):
    if data_name not in config:
        print(f"Error: Invalid data_name '{data_name}'")
        return

    settings = config[data_name]
    r_num_array = settings["r_num_array"]
    csv_path = settings["csv_path"]
    duplication_array = settings["duplication_array"]
    randomonly_array = settings["randomonly_array"]
    strictlen = "+"
    fwd = settings["fwd"]
    rev = settings["rev"]
    targetlength = settings["targetlength"]

    current_date = datetime.now().strftime("%Y%m%d")
    current_time = datetime.now().strftime("%H%M%S")

    for kmer in [3]:
        for r_num in r_num_array:
            for eqorlarger in [1]:
                for scaler_name in ["std"]:
                    for duplication in duplication_array:
                        for randomonly in randomonly_array:
                            data_name_ = f"{data_name}_dup{duplication}_randonly{randomonly}_strict{strictlen}"
                            timestamp = f"{current_date}_{current_time}"

                            name = f"{data_name_}R{r_num}"

                            # create output directory
                            output_dire = os.path.join(
                                "out", "processed_pretrain_data", name, timestamp
                            )

                            os.makedirs(output_dire, exist_ok=True)

                            # Import query function for direct call
                            from query_dataForPretrain import (
                                query_data_for_pretrain_function,
                            )

                            if r_num == "ALL":
                                # Create condition for all rounds (union: any round with >= eqorlarger)
                                all_round_conditions = [
                                    f"Round{rnd}_Count >= {eqorlarger}"
                                    for rnd in r_num_array
                                ]
                                conditions_str = " | ".join(
                                    [f"({cond})" for cond in all_round_conditions]
                                )

                                # Include all round columns
                                column_names = "sequence," + ",".join(
                                    [f"Round{rnd}_Count" for rnd in r_num_array]
                                )

                                query_data_for_pretrain_function(
                                    csv_path=csv_path,
                                    conditions=[conditions_str],
                                    column_names=column_names,
                                    output_dir=output_dire,
                                    prefix_fwd=fwd,
                                    suffix_rev=rev,
                                    scaler_name=scaler_name,
                                    targetlength=targetlength,
                                    duplication=duplication,
                                    randomonly=randomonly,
                                    r_num=str(r_num),
                                    strictlen=strictlen,
                                )

                            else:
                                # Original single round processing - call function directly
                                query_data_for_pretrain_function(
                                    csv_path=csv_path,
                                    conditions=[f"Round{r_num}_Count >= {eqorlarger}"],
                                    column_names=f"sequence,Round{r_num}_Count",
                                    output_dir=output_dire,
                                    prefix_fwd=fwd,
                                    suffix_rev=rev,
                                    scaler_name=scaler_name,
                                    targetlength=targetlength,
                                    duplication=duplication,
                                    randomonly=randomonly,
                                    r_num=str(r_num),
                                    strictlen=strictlen,
                                )

                            from process_data import process_data_function

                            out_path = os.path.join(output_dire, f"{kmer}_0.01")
                            process_data_function(
                                data_path=output_dire,
                                out_path=out_path,
                                kmer=str(kmer),
                                seq_index="0",
                            )

                            print(f"Processed: {output_dire}")


def main():
    parser = argparse.ArgumentParser(description="Process data for pretraining.")
    parser.add_argument(
        "data_name",
        help="Single data name to process (e.g., DatasetA)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode",
    )
    args = parser.parse_args()

    allowed_data_names = {"DatasetA", "DatasetB", "DatasetC"}
    data_name = args.data_name

    if data_name not in allowed_data_names:
        print(
            f"Error: '{data_name}' is not a valid data name. Allowed values are: {', '.join(allowed_data_names)}"
        )
        exit(1)

    config = load_config()

    process_data(data_name, config)


if __name__ == "__main__":
    main()
