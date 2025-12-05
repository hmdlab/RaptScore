import os
import re
import argparse
import pandas as pd
from datetime import datetime
from calc_loglikelihood import calc_loglikelihood
from calc_raptscore import calc_raptscore
from generate_score_file import generate_score


def ga_calc_raptscore(csv_file_path, round_num, selex_data_name, maxcoefpattern):
    """
    RaptScore calculation pipeline for GA

    Args:
        csv_file_path: Path to the input CSV file
        round_num: Round number
        selex_data_name: SELEX data name
        maxcoefpattern: Maximum coefficient pattern

    Returns:
        str: File path of result.csv
    """
    assert maxcoefpattern is not None, ValueError("dataforcalc is not specified")

    # read setting pattern
    settings = re.search(r"(from.*mer)", maxcoefpattern)
    if settings:
        settings = settings.group(1)
    else:
        raise ValueError("Invalid maxcoefpattern pattern.")

    model_dir = f"models/output{selex_data_name}R{round_num}{settings}gt1"

    # Execute calc_loglikelihood
    loglikelihood_results = calc_loglikelihood(
        dataforcalc=csv_file_path,
        maxcoefpattern=maxcoefpattern,
        dataname=selex_data_name,
        calc_round_nums=int(round_num),
        model_dir=model_dir,
    )

    # Process only results matching maxcoefpattern
    pattern = rf"{selex_data_name}from(.*?)dup(.*?)_randonly(.*?)_strict(.*?)3merExsp(.*?)_Exsi(.*?)coef"
    matches = re.findall(pattern, maxcoefpattern)
    if matches:
        target_basemodel = matches[0][0]
        target_dup = matches[0][1]
        target_randonly = matches[0][2]
        target_exclude_special = matches[0][4]
        target_exclude_side = matches[0][5]

        # Filtering
        loglikelihood_results = [
            r
            for r in loglikelihood_results
            if (
                r["basemodel"] == target_basemodel
                and r["dup"] == target_dup
                and r["randonly"] == target_randonly
                and r["exclude_special_token"] == target_exclude_special
            )
        ]
    else:
        raise ValueError("Invalid maxcoefpattern pattern.")

    all_results = {}

    assert len(loglikelihood_results) == 1, (
        f"loglikelihood_results must have length 1, but got {len(loglikelihood_results)}"
    )

    # Execute calc_raptscore for each loglikelihood result
    for ll_result in loglikelihood_results:
        ll_score_dir = ll_result["output_dir_path"]

        # Execute calc_raptscore
        raptscore_results = calc_raptscore(
            roundnums=int(round_num),
            dataforcalc=csv_file_path,
            maxcoefpattern=maxcoefpattern,
            dataname=selex_data_name,
            score_dir=ll_score_dir,
        )

        assert len(raptscore_results) == 1, (
            f"raptscore_results must have length 1, but got {len(raptscore_results)}"
        )

        # Execute generate_score for each raptscore result
        for rs_result in raptscore_results:
            if target_exclude_side != rs_result.get("exclude_side_token", ""):
                continue

            output_dir = os.path.dirname(csv_file_path)
            outputfile = os.path.join(output_dir, "result.csv")

            result_df = generate_score(
                datafile=rs_result["data_file"],
                scorefile=rs_result["score_file"],
                outputfile=outputfile,
            )

            # Save results with the pattern as the key
            all_results[rs_result["pattern"]] = {
                "dataframe": result_df,
                "output_file": outputfile,
                "score_file": rs_result["score_file"],
            }
    # Allow only a single pattern during GA execution
    if len(all_results) == 0:
        raise ValueError("No results generated. Please check the input pattern.")
    elif len(all_results) > 1:
        raise ValueError(
            f"Multiple results detected ({len(all_results)}). Please check the input pattern."
        )

    return list(all_results.values())[0]["output_file"]


def main():
    """Entry point for execution from the command line"""
    parser = argparse.ArgumentParser(
        description="RaptScore calculation pipeline for GA",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("csv_file", help="Path to the input CSV file")
    parser.add_argument("round_num", help="Round number")
    parser.add_argument("selex_data_name", help="SELEX data name")
    parser.add_argument("maxcoefpattern", help="Maximum coefficient pattern")

    args = parser.parse_args()

    # Execute the pipeline
    print(f"Starting RaptScore calculation...")
    print(f"  Input file: {args.csv_file}")
    print(f"  Round number: {args.round_num}")
    print(f"  SELEX data name: {args.selex_data_name}")
    print(f"  Pattern: {args.maxcoefpattern}")
    print()

    try:
        results = calc_raptscore(
            csv_file_path=args.csv_file,
            round_num=args.round_num,
            selex_data_name=args.selex_data_name,
            maxcoefpattern=args.maxcoefpattern,
        )

        # Display results (file path is returned)
        if isinstance(results, str):
            print("Calculation completed.")
            print(f"Result file: {results}")
            # Check if the file exists
            if os.path.exists(results):
                result_df = pd.read_csv(results)
                print(f"Number of rows in the result: {len(result_df)}")
                print(f"Columns in the result: {', '.join(result_df.columns.tolist())}")
        else:
            print(f"Unexpected return type: {type(results)}")

    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback

        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
