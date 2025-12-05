import os
import glob
import torch
import pandas as pd
import numpy as np
import sys
import logging

# Add DNABERT transformers to path
dnabert_path = os.path.join(
    os.path.dirname(__file__), "..", "third_party", "DNABERT", "src"
)
if os.path.exists(dnabert_path):
    sys.path.insert(0, dnabert_path)

# Import from DNABERT transformers modules directly
from transformers.configuration_bert import BertConfig
from transformers.modeling_bert import (
    BertModel,
    BertForMaskedLM,
    BertForSequenceClassification,
    BertForLongSequenceClassification,
    BertForLongSequenceClassificationCat,
)
from transformers.tokenization_bert import BertTokenizer
from transformers.tokenization_dna import DNATokenizer

import scipy.stats

import itertools
import datetime
import process_pretrain_data
import json
import argparse
import re

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def log_command(path):
    command = " ".join(sys.argv)
    # Write the command string to a log file
    with open(path, "w") as f:
        f.write(command + "\n")


# load_config
def load_config(dataname):
    with open("config/calc_raptscore_config.json", "r") as f:
        config = json.load(f)
    if dataname not in config:
        raise ValueError(
            f"dataname '{dataname}' is not found in the configuration file."
        )
    return config[dataname]


def calc_raptscore(roundnums, dataforcalc, maxcoefpattern, dataname, score_dir):
    # Store all results

    if not score_dir or not os.path.exists(score_dir):
        raise ValueError(f"score_dir '{score_dir}' does not exist or is empty.")

    all_results = []

    # load config
    config = load_config(dataname)

    # apply config
    path = dataforcalc
    raptpath = config["raptpath"]
    fwd = config["fwd"]
    rev = config["rev"]
    seq_col = config["seq_col"]
    save_varnames = config["save_varnames"]
    explanation = config["explanation"]
    kmer = config["kmer"]

    raptnum = dataname.split("t")[-1]
    raptdf = pd.read_csv(raptpath)

    # By default, scores are calculated for all patterns
    randonly_list = ["+", "-"]
    basemodel_list = ["Vnl", "Ptd"]
    dup_list = ["+", "log", "-"]
    exclude_special_token_list = ["+", "-"]
    exclude_side_token_list = ["+", "-"]

    if dataforcalc is not None:
        path = dataforcalc

    if roundnums is None:
        roundnums = [
            int(col.split("_")[0][-1])
            for col in raptdf.columns
            if "Round" in col and "_Count" in col
        ]
        roundnums = roundnums + ["ALL"]
    else:
        roundnums = [roundnums]

    # Narrowing down patterns if specified
    if maxcoefpattern is not None:
        max_coef_csv = maxcoefpattern
        pattern = rf"{dataname}from(.*?)dup(.*?)_randonly(.*?)_strict(.*?)3merExsp(.*?)_Exsi(.*?)coef"
        logger.info("regex pattern %s", pattern)
        matches = re.findall(pattern, max_coef_csv)
        randonly_list = [matches[0][2]]
        basemodel_list = [matches[0][0]]
        dup_list = [matches[0][1]]
        exclude_special_token_list = [matches[0][4]]
        exclude_side_token_list = [matches[0][5]]

    dt_now = datetime.datetime.now()
    dt_now = dt_now.strftime("%Y%m%d%H%M%S")

    output_dir_path = f"out/raptscore/{dataname}_{dt_now}_{explanation}"
    if not os.path.exists(output_dir_path):
        os.makedirs(output_dir_path)

    for randonly in randonly_list:
        if randonly == "-":
            fwd_ = fwd
            rev_ = rev
        elif randonly == "+":
            fwd_ = ""
            rev_ = ""
        for basemodel in basemodel_list:
            for dup in dup_list:
                for exclude_special_token in exclude_special_token_list:
                    for exclude_side_token in exclude_side_token_list:
                        pattern = f"{score_dir}/from{basemodel}dup{dup}_randonly{randonly}_strict+3merExsp{exclude_special_token}*_vf.npy"

                        if len(glob.glob(pattern)) == 0:
                            continue
                        result_path = glob.glob(pattern)[-1]
                        logger.info(result_path)

                        data = np.load(result_path)

                        df = pd.read_csv(path)

                        all_score_array = []

                        score_maen_array = []
                        single_coef_array = []
                        single_spearcoef_array = []

                        if data.shape[0] != len(roundnums):
                            raise ValueError(
                                "Round nums in log likelihood file does not match round nums specified for RaptScore calculation."
                            )

                        for round in range(data.shape[0]):
                            score_array = []
                            for i in range(data.shape[1]):
                                upperdata = data[round][i][
                                    : int(data[round][i].shape[0] / 2)
                                ]
                                nonnanzerodatanum = (
                                    upperdata.shape[1]
                                    - np.sum(np.isnan(upperdata), axis=1)
                                    - np.sum(upperdata == 0, axis=1)
                                )
                                random_region_length = (
                                    (nonnanzerodatanum != 0).sum()
                                    - len(rev_)
                                    - len(fwd_)
                                )

                                loss_array = upperdata[
                                    len(fwd_) + kmer : len(fwd_)+ random_region_length - kmer,
                                    len(fwd_)+(kmer - 1) : len(fwd_)+ random_region_length - (kmer - 1)
                                ]

                                if exclude_side_token == "+":
                                    diff_loss = np.diag(loss_array[:, 1:-1])
                                elif exclude_side_token == "-":
                                    diff_loss = loss_array

                                total = float(np.nansum(diff_loss))
                                score_array.append(total)
                            all_score_array.append(score_array)
                            coef_value = np.round(
                                np.corrcoef(score_array, df.activity)[0, 1], 3
                            )
                            spear_coef_value = np.round(
                                scipy.stats.spearmanr(
                                    score_array, df.activity
                                ).correlation,
                                3,
                            )

                            single_coef_array.append(coef_value)
                            single_spearcoef_array.append(spear_coef_value)

                        single_coef_df = pd.DataFrame(
                            {
                                "rounds": roundnums,
                                "coef": single_coef_array,
                                "spear": single_spearcoef_array,
                            }
                        )

                        score_maen_array = []
                        diff_coef_array = []
                        single_spearcoef_array = []

                        single_mult_coef_df = single_coef_df
                        single_mult_coef_df["score"] = all_score_array

                        score_file_path = f"{output_dir_path}/{dataname}from{basemodel}dup{dup}_randonly{randonly}_strict+3merExsp{exclude_special_token}_Exsi{exclude_side_token}coef_{dt_now}vf.csv"

                        single_mult_coef_df.to_csv(score_file_path)
                        log_command(f"{output_dir_path}/command.txt")
                        logger.info(score_file_path)
                        with open(f"{output_dir_path}/path.txt", "w") as file:
                            file.write(path)

                        # Add result to list
                        all_results.append(
                            {
                                "data_file": dataforcalc,
                                "score_file": score_file_path,
                                "pattern": f"from{basemodel}dup{dup}_randonly{randonly}_strict+3merExsp{exclude_special_token}_Exsi{exclude_side_token}",
                                "exclude_side_token": exclude_side_token,
                                "exclude_special_token": exclude_special_token,
                                "basemodel": basemodel,
                                "dup": dup,
                                "randonly": randonly,
                            }
                        )

    saved_vars = {}
    for var_name in save_varnames:
        if var_name in locals():
            saved_vars[var_name] = locals()[var_name]

    with open(os.path.join(output_dir_path, f"{dt_now}saved_vars.json"), "w") as file:
        json.dump(saved_vars, file)

    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--roundnums", type=int)
    parser.add_argument("--dataforcalc", type=str)
    parser.add_argument("--maxcoefpattern", type=str)
    parser.add_argument("dataname", type=str)
    parser.add_argument("score_dir", type=str)

    args = parser.parse_args()

    dataname = args.dataname

    assert args.dataforcalc is not None, ValueError("dataforcalc is not specified")
    assert dataname is not None, ValueError("dataname is not specified")
    assert args.score_dir is not None, ValueError("score_dir is not specified")

    logger.info("args.dataforcalc: %s", args.dataforcalc)
    logger.info("args.dataname: %s", args.dataname)
    logger.info("args.score_dir: %s", args.score_dir)

    result = calc_raptscore(
        args.roundnums,
        args.dataforcalc,
        args.maxcoefpattern,
        args.dataname,
        args.score_dir,
    )

    logger.info(result)
