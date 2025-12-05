import argparse
import pandas as pd
import os
import numpy as np


def read_file(file_path):
    with open(file_path, "r") as file:
        content = file.read()
    return content


def generate_score(datafile, scorefile, outputfile):
    score_name = "prediction"

    datadf = pd.read_csv(datafile)
    scoredf = pd.read_csv(scorefile)
    calculated = [float(x) for x in scoredf.score[0][1:-1].split(",")]
    datadf[score_name] = calculated

    if not os.path.exists(os.path.dirname(outputfile)):
        os.makedirs(os.path.dirname(outputfile))
    datadf.to_csv(outputfile, index=False)

    return datadf


def main():
    parser = argparse.ArgumentParser(description="Process two input files.")
    parser.add_argument(
        "--datafile", type=str, required=True, help="Path to the data file"
    )
    parser.add_argument(
        "--scorefile", type=str, required=True, help="Path to the coefficient file"
    )
    parser.add_argument(
        "--outputfile", type=str, required=True, help="Path to the coefficient file"
    )

    args = parser.parse_args()

    generate_score(args.datafile, args.scorefile, args.outputfile)


if __name__ == "__main__":
    main()
