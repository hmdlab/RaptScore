import time
import os
import re
import glob
import torch
import pandas as pd
import numpy as np
import sys
import datetime
import logging

# Add DNABERT transformers to path
dnabert_path = os.path.join(
    os.path.dirname(__file__), "..", "third_party", "DNABERT", "src"
)
if os.path.exists(dnabert_path):
    sys.path.insert(0, dnabert_path)

# Import from DNABERT transformers modules directly
from transformers.modeling_bert import BertForMaskedLM
from transformers.tokenization_dna import DNATokenizer

import process_pretrain_data

import json

import argparse

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(dataname):
    with open("config/calc_loglikelihood_config.json", "r") as f:
        config = json.load(f)
    if dataname not in config:
        raise ValueError(
            f"dataname '{dataname}' is not found in the configuration file."
        )
    return config[dataname]


# The implementation of this code is heavily inspired by the discussion and examples provided in the following reference:
# https://stackoverflow.com/questions/63030692/how-do-i-use-bertformaskedlm-or-bertmodel-to-calculate-perplexity-of-a-sentence


def get_match_indices(tokens, org_token):
    indices = []
    for i, item in enumerate(tokens):
        if len(item) >= 3 and item[0] == org_token[0] and item[2] == org_token[2]:
            indices.append(i)
    return indices


def extract_elements_with_substring(paths, rounds_nums):
    result = []
    for element in paths:
        for i in rounds_nums:
            if f"R{i}" in element:
                result.append(element)
                break
    return result


def get_kmer_sentence(original_string, kmer=1, stride=1):
    if kmer == -1:
        return original_string
    sentence = ""
    original_string = original_string.replace("\n", "")
    i = 0
    while i <= len(original_string) - kmer:
        sentence += original_string[i : i + kmer] + " "
        i += stride
    return sentence[:-1].strip('"')


def process_score(
    model,
    tokenizer,
    senquence,
    hide_len,
    seq_col,
    fwd,
    rev,
    max_seq_length,
    exclude_special_token,
    device,
):
    processed_sequence = get_kmer_sentence(fwd + senquence + rev, kmer=3, stride=1)
    tensor_input = tokenizer.encode(processed_sequence, return_tensors="pt")
    repeat_input = tensor_input.repeat(tensor_input.size(-1) - (hide_len - 1), 1)
    mask = (
        torch.ones(tensor_input.size(-1) - 1).diag(1)
        + torch.ones(tensor_input.size(-1)).diag(0)
        + torch.ones(tensor_input.size(-1) - 1).diag(-1)
    )
    left_column_idx = 0
    right_column_idx = mask.shape[1] - 1
    mask[:, left_column_idx] = 0
    mask[:, right_column_idx] = 0
    max_seq_length = max_seq_length + len(fwd) + len(rev)
    if hide_len is not None:
        mask_stack = []
        mask_length = mask.size()[0]
        for i in range(hide_len):
            mask_stack.append(mask[i : mask_length - hide_len + 1 + i])
        mask_stack = torch.stack(mask_stack, dim=0)
        combined_mask = torch.where(
            mask_stack.any(dim=0), torch.tensor(1.0), torch.tensor(0.0)
        )
        mask = combined_mask
    masked_input = repeat_input.masked_fill(mask == 1, 4)
    if exclude_special_token == "-":
        labels = repeat_input.masked_fill(masked_input != tokenizer.mask_token_id, -100)
    elif exclude_special_token == "+":
        # -5 for special tokens
        labels = (
            repeat_input.masked_fill(masked_input != tokenizer.mask_token_id, -95) - 5
        )
    else:
        raise ValueError("exclude_special_token is not correct")
    with torch.no_grad():
        lossfn = torch.nn.CrossEntropyLoss(reduction="none")
        out_ = model(masked_input.to(device))
        if exclude_special_token == "-":
            loss = lossfn(
                torch.tensor(out_[0].transpose(1, 2)).to(device),
                torch.tensor(labels).to(device),
            ).detach().cpu().numpy() * (-1)
            padded_loss = np.pad(
                loss,
                [
                    (0, max_seq_length - loss.shape[0]),
                    (0, max_seq_length - loss.shape[1]),
                ],
                constant_values=np.nan,
            )
            max_ind = out_[0].detach().cpu().argmax(axis=2).numpy()

            padded_max_ind = np.pad(
                max_ind,
                [
                    (0, max_seq_length - max_ind.shape[0]),
                    (0, max_seq_length - max_ind.shape[1]),
                ],
                constant_values=-1,
            )
        elif exclude_special_token == "+":
            loss = lossfn(
                torch.tensor(out_[0][:, 1:-1, 5:].transpose(1, 2)).to(device),
                torch.tensor(labels[:, 1:-1]).to(device),
            ).detach().cpu().numpy() * (-1)
            padded_loss = np.pad(
                loss,
                [
                    (0, max_seq_length - loss.shape[0]),
                    (1, max_seq_length - loss.shape[1] - 1),
                ],
                constant_values=np.nan,
            )
            max_ind = out_[0][:, 1:-1, 5:].detach().cpu().argmax(axis=2).numpy()
            padded_max_ind = np.pad(
                max_ind,
                [
                    (0, max_seq_length - max_ind.shape[0]),
                    (1, max_seq_length - max_ind.shape[1] - 1),
                ],
                mode="constant",
                constant_values=-1,
            )
    return np.concatenate([padded_loss, padded_max_ind])


def calc_loglikelihood(
    dataforcalc, maxcoefpattern, dataname, calc_round_nums, model_dir
):
    start_time = time.time()
    logger.info("Main function executed.")
    logger.info("dataforcalc: %s", dataforcalc)
    logger.info("dataname: %s", dataname)

    # Store results for all patterns
    all_results = []
    fraction = 1
    hide_lens = [1]

    dt_now = datetime.datetime.now()
    dt_now = dt_now.strftime("%Y%m%d%H%M%S")
    KMER = 3

    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        logger.info("Number of GPUs available: %d", num_gpus)
        for i in range(num_gpus):
            logger.info("GPU %d: %s", i, torch.cuda.get_device_name(i))
    else:
        logger.info("CUDA is not available")

    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("using GPU %s", device)

    config = load_config(dataname)

    # apply config
    path = dataforcalc
    raptpath = config["raptpath"]
    fwd = config["fwd"]
    rev = config["rev"]
    seq_col = config["seq_col"]
    fraction = config["fraction"]
    explanation = config["explanation"]
    save_varnames = config["save_varnames"]
    raptnum = dataname.split("t")[-1]
    raptdf = pd.read_csv(raptpath)

    all_round_nums = [
        int(col.split("_")[0][-1])
        for col in raptdf.columns
        if "Round" in col and "_Count" in col
    ]

    all_round_nums = all_round_nums + ["ALL"]

    # By default, scores are calculated for all patterns
    randonly_list = ["+", "-"]
    basemodel_list = ["Vnl", "Ptd"]
    dup_list = ["+", "log", "-"]
    exclude_special_token_list = ["+", "-"]

    # If a pattern is specified, only those matching the pattern are calculated
    if maxcoefpattern is not None:
        max_coef_csv = maxcoefpattern
        pattern = rf"{dataname}from(.*?)dup(.*?)_randonly(.*?)_strict(.*?)3merExsp(.*?)_Exsi(.*?)coef"
        logger.info("regex pattern %s", pattern)
        matches = re.findall(pattern, max_coef_csv)
        randonly_list = [matches[0][2]]
        basemodel_list = [matches[0][0]]
        dup_list = [matches[0][1]]
        exclude_special_token_list = [matches[0][4]]

    # If a round number is specified, only those matching the round are calculated
    if calc_round_nums is not None:
        calc_round_nums = [calc_round_nums]

    for hide_len in hide_lens:
        df = pd.read_csv(path)
        seq_list = df.loc[:, seq_col].values.tolist()
        max_seq_length = max(len(seq) for seq in seq_list)
        model_checkpoints_list = []
        strict = "+"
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
                        if model_dir is not None:
                            pattern = f"{model_dir}/"
                            model_checkpoints = sorted(glob.glob(pattern))
                        else:
                            pattern = f"models/outputDataset{raptnum}R*from{basemodel}dup{dup}_randonly{randonly}_strict{strict}{KMER}mergt1/"
                            model_checkpoints = sorted(glob.glob(pattern))

                            assert len(model_checkpoints) == len(all_round_nums), (
                                "the number of models are wrong."
                            )
                            if maxcoefpattern is not None:
                                model_checkpoints = sorted(
                                    extract_elements_with_substring(
                                        model_checkpoints, calc_round_nums
                                    )
                                )
                                assert len(model_checkpoints) == len(calc_round_nums), (
                                    "the number of models are wrong"
                                )

                        model_checkpoints_list.extend(model_checkpoints)
                        logger.info(
                            "pattern:from%sdup%s_randonly%s_strict%s%dmerExsp%s",
                            basemodel, dup, randonly, strict, KMER, exclude_special_token
                        )
                        if True:
                            checkpoints_result_list = []
                            for model_checkpoint in model_checkpoints:
                                model = BertForMaskedLM.from_pretrained(
                                    model_checkpoint, output_attentions=False
                                )
                                model.to(device)
                                tokenizer_name = "dna3"
                                tokenizer = DNATokenizer.from_pretrained(
                                    tokenizer_name, do_lower_case=False
                                )
                                result_loss_list = []
                                for seq in seq_list:
                                    loss_numpy = process_score(
                                        model,
                                        tokenizer,
                                        seq,
                                        hide_len,
                                        seq_col,
                                        fwd=fwd_,
                                        rev=rev_,
                                        max_seq_length=max_seq_length,
                                        exclude_special_token=exclude_special_token,
                                        device=device,
                                    )
                                    result_loss_list.append(loss_numpy)
                                checkpoints_result_list.append(
                                    np.stack(result_loss_list)
                                )
                            checkpoints_result = np.stack(checkpoints_result_list)

                            output_dir_path = f"out/loglikelihood/{dataname}/{dt_now}"

                            if not os.path.exists(output_dir_path):
                                os.makedirs(output_dir_path)

                            output_file_path = f"{output_dir_path}/from{basemodel}dup{dup}_randonly{randonly}_strict{strict}{KMER}merExsp{exclude_special_token}gt1frac{fraction}hlen{hide_len}_{explanation}vf.npy"

                            np.save(
                                output_file_path,
                                checkpoints_result,
                            )
                            logger.info(output_file_path)

                            # Add result to list
                            all_results.append(
                                {
                                    "basemodel": basemodel,
                                    "dup": dup,
                                    "randonly": randonly,
                                    "exclude_special_token": exclude_special_token,
                                    "output_dir_path": output_dir_path,
                                    "output_file_path": output_file_path,
                                    "pattern": f"from{basemodel}dup{dup}_randonly{randonly}_strict{strict}{KMER}merExsp{exclude_special_token}",
                                }
                            )

    saved_vars = {}
    for var_name in save_varnames:
        if var_name in locals():
            saved_vars[var_name] = locals()[var_name]

    with open(os.path.join(output_dir_path, f"{dt_now}saved_vars.json"), "w") as file:
        json.dump(saved_vars, file)

    end_time = time.time()
    execution_time = end_time - start_time

    logger.info("Execution time: %f seconds", execution_time)

    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataforcalc", type=str)
    parser.add_argument("--maxcoefpattern", type=str)
    parser.add_argument("--dataname", type=str)
    parser.add_argument("--calc_round_nums", type=int)
    parser.add_argument("--model_dir", type=str)

    args = parser.parse_args()

    assert args.dataforcalc is not None, ValueError("dataforcalc is not specified")
    assert args.dataname is not None, ValueError("dataname is not specified")

    result = calc_loglikelihood(
        args.dataforcalc,
        args.maxcoefpattern,
        args.dataname,
        args.calc_round_nums,
        args.model_dir,
    )
    logger.info(result)
