import os
import argparse
import glob
import json
import sys
from extractGlobpath import extract_paths, filter_latest_by_round

KMER = 3
STRICT = "+"
MODEL_PATH = "models/3-new-12w-0"
SOURCE = "third_party/DNABERT"
CONFIG_FILE = "config/pretrain_config.json"


def extract_number(file_content):
    """Extract the number or ALL from the 'R<number>' or 'RALL' part in the TRAIN_FILE."""
    import re

    # First try number pattern
    match = re.search(r"R(\d+)", file_content)
    if match:
        return int(match.group(1))  # Return number as int

    # Next try ALL pattern
    match = re.search(r"R(ALL)", file_content)
    if match:
        return match.group(1)  # Return "ALL" as is

    # If neither matches, raise error
    raise ValueError(f"Invalid file content: {file_content}")


def setup_dnabert_environment():
    """Set up PYTHONPATH for DNABERT transformers"""
    dnabert_src_path = "third_party/DNABERT/src"
    if dnabert_src_path not in sys.path:
        sys.path.insert(0, dnabert_src_path)


def create_pretrain_args(
    output_dir,
    model_type,
    tokenizer_name,
    model_name_or_path,
    train_data_file,
    eval_data_file,
    max_steps,
    config_name=None,
):
    """
    Create arguments object for run_pretrain.py
    Args:
        output_dir: Output directory for model
        model_type: Model type ("dna")
        tokenizer_name: Tokenizer name (e.g., "dna3")
        model_name_or_path: Path to pretrained model or None
        train_data_file: Path to training data file
        eval_data_file: Path to evaluation data file
        max_steps: Maximum training steps
        config_name: Optional config file path
    Returns:
        argparse.Namespace: Arguments object compatible with run_pretrain.py
    """
    args = argparse.Namespace()

    # Required parameters
    args.output_dir = output_dir
    args.model_type = model_type
    args.tokenizer_name = tokenizer_name
    args.model_name_or_path = model_name_or_path
    args.train_data_file = train_data_file
    args.eval_data_file = eval_data_file
    args.config_name = config_name

    # Training parameters
    args.do_train = True
    args.do_eval = True
    args.mlm = True
    args.overwrite_cache = True
    args.overwrite_output_dir = True
    args.line_by_line = True
    args.evaluate_during_training = True

    # Model parameters
    args.gradient_accumulation_steps = 2
    args.per_gpu_train_batch_size = 10
    args.per_gpu_eval_batch_size = 6
    args.learning_rate = 4e-4
    args.block_size = 512
    args.adam_epsilon = 1e-6
    args.weight_decay = 0.01
    args.beta1 = 0.9
    args.beta2 = 0.98
    args.mlm_probability = 0.025
    args.warmup_steps = 10000
    args.max_steps = max_steps
    args.save_steps = 500
    args.save_total_limit = 20
    args.logging_steps = 500
    args.n_process = 24

    # Default parameters
    args.cache_dir = None
    args.should_continue = False
    args.num_train_epochs = 1.0
    args.max_grad_norm = 1.0
    args.local_rank = -1
    args.no_cuda = False
    args.seed = 42
    args.fp16 = False
    args.fp16_opt_level = "O1"
    args.device = None  # Will be set automatically
    args.n_gpu = None  # Will be set automatically

    return args


def run_pretrain_direct(args):
    """
    Run pretraining directly without subprocess by building sys.argv
    Args:
        args: Arguments namespace for run_pretrain.py
    """
    # Setup DNABERT environment
    setup_dnabert_environment()

    # Save original sys.argv
    original_argv = sys.argv.copy()

    try:
        # Build command line arguments from args namespace
        cmd_args = ["run_pretrain.py"]

        # Add all arguments to sys.argv
        cmd_args.extend(["--output_dir", args.output_dir])
        cmd_args.extend(["--model_type", args.model_type])
        cmd_args.extend(["--tokenizer_name", args.tokenizer_name])

        if args.model_name_or_path:
            cmd_args.extend(["--model_name_or_path", args.model_name_or_path])

        if args.config_name:
            cmd_args.extend(["--config_name", args.config_name])

        cmd_args.extend(["--train_data_file", args.train_data_file])
        cmd_args.extend(["--eval_data_file", args.eval_data_file])

        # Boolean flags
        if args.do_train:
            cmd_args.append("--do_train")
        if args.do_eval:
            cmd_args.append("--do_eval")
        if args.mlm:
            cmd_args.append("--mlm")
        if args.overwrite_cache:
            cmd_args.append("--overwrite_cache")
        if args.overwrite_output_dir:
            cmd_args.append("--overwrite_output_dir")
        if args.line_by_line:
            cmd_args.append("--line_by_line")
        if args.evaluate_during_training:
            cmd_args.append("--evaluate_during_training")

        # Numeric parameters
        cmd_args.extend(
            ["--gradient_accumulation_steps", str(args.gradient_accumulation_steps)]
        )
        cmd_args.extend(
            ["--per_gpu_train_batch_size", str(args.per_gpu_train_batch_size)]
        )
        cmd_args.extend(
            ["--per_gpu_eval_batch_size", str(args.per_gpu_eval_batch_size)]
        )
        cmd_args.extend(["--learning_rate", str(args.learning_rate)])
        cmd_args.extend(["--block_size", str(args.block_size)])
        cmd_args.extend(["--adam_epsilon", str(args.adam_epsilon)])
        cmd_args.extend(["--weight_decay", str(args.weight_decay)])
        cmd_args.extend(["--beta1", str(args.beta1)])
        cmd_args.extend(["--beta2", str(args.beta2)])
        cmd_args.extend(["--mlm_probability", str(args.mlm_probability)])
        cmd_args.extend(["--warmup_steps", str(args.warmup_steps)])
        cmd_args.extend(["--max_steps", str(args.max_steps)])
        cmd_args.extend(["--save_steps", str(args.save_steps)])
        cmd_args.extend(["--save_total_limit", str(args.save_total_limit)])
        cmd_args.extend(["--logging_steps", str(args.logging_steps)])
        cmd_args.extend(["--n_process", str(args.n_process)])

        # Replace sys.argv temporarily
        sys.argv = cmd_args

        # Import and call run_pretrain main function
        sys.path.insert(0, "third_party/DNABERT/examples")
        from run_pretrain import main as run_pretrain_main

        # Call main function which will parse sys.argv
        run_pretrain_main()

    finally:
        # Restore original sys.argv
        sys.argv = original_argv


def load_config():
    with open(CONFIG_FILE, "r") as f:
        return json.load(f)


def main(dataname, debug):
    config = load_config()

    settings = config["Dataset" + dataname]
    r_num_array = settings["r_num_array"]
    csv_path = settings["csv_path"]
    duplication_array = settings["duplication_array"]
    randomonly_array = settings["randomonly_array"]
    basemodel_array = settings["basemodel_array"]
    strictlen = "+"
    fwd = settings["fwd"]
    rev = settings["rev"]
    targetlength = settings["targetlength"]

    max_steps = 10 if debug else 1000  # Set max_steps based on debug flag
    for randonly in randomonly_array:
        for basemodel in basemodel_array:
            for dup in duplication_array:
                basic_pattern = f"out/processed_pretrain_data/Dataset{dataname}_dup{dup}_randonly{randonly}_strict{STRICT}*/*/3_0.01/{{fname}}.tsv"

                all_train_paths = extract_paths(
                    dup, randonly, STRICT, str(dataname), "train", basic_pattern
                )
                train_paths = filter_latest_by_round(all_train_paths)

                all_test_paths = extract_paths(
                    dup, randonly, STRICT, str(dataname), "dev", basic_pattern
                )
                test_paths = filter_latest_by_round(all_test_paths)

                # Assert that train_paths and test_paths have the same length
                assert len(train_paths) == len(test_paths), (
                    f"Mismatch in lengths: train_paths ({len(train_paths)}) and test_paths ({len(test_paths)})"
                )

                train_array_length = len(train_paths)

                print(f"TRAIN_paths contains {train_array_length} elements.")
                print(
                    f"dup: {dup}, randonly: {randonly}, strict: {STRICT}, dataname: {dataname}, basic_pattern: {basic_pattern}"
                )

                for i in range(train_array_length):
                    train_file = train_paths[i]
                    test_file = test_paths[i]

                    round_number = extract_number(train_file)

                    # process only rounds specified in config file.
                    if round_number not in r_num_array:
                        continue

                    output_path = f"models/outputDataset{dataname}R{round_number}from{basemodel}dup{dup}_randonly{randonly}_strict{STRICT}{KMER}mergt1"

                    if basemodel == "Ptd":
                        # Create arguments for pretrained model (Ptd)
                        pretrain_args = create_pretrain_args(
                            output_dir=output_path,
                            model_type="dna",
                            tokenizer_name=f"dna{KMER}",
                            model_name_or_path=MODEL_PATH,
                            train_data_file=train_file,
                            eval_data_file=test_file,
                            max_steps=max_steps,
                        )
                    elif basemodel == "Vnl":
                        # Create arguments for vanilla model (Vnl)
                        config_path = f"{SOURCE}/src/transformers/dnabert-config/bert-config-{KMER}/config.json"
                        pretrain_args = create_pretrain_args(
                            output_dir=output_path,
                            model_type="dna",
                            tokenizer_name=f"dna{KMER}",
                            model_name_or_path=None,  # No pretrained model for Vnl
                            train_data_file=train_file,
                            eval_data_file=test_file,
                            max_steps=max_steps,
                            config_name=config_path,
                        )
                    else:
                        print(
                            "Error: Invalid value for basemodel. Please correct. Ptd or Vnl."
                        )
                        return

                    try:
                        run_pretrain_direct(pretrain_args)
                        print(f"Successfully completed pretraining for {output_path}")
                    except Exception as e:
                        print(f"Error during pretraining for {output_path}: {str(e)}")
                        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run pretraining with specified dataname."
    )
    parser.add_argument(
        "dataname",
        type=str,
        choices=["A", "B", "C"],
        help="The Dataset name to use for pretrain. Must be one of: A, B, C.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode. Sets max_steps to 10 instead of 1000.",
    )
    args = parser.parse_args()
    main(args.dataname, args.debug)
