import argparse
import csv
import os
import random
import numpy as np
from process_pretrain_data import get_kmer_sentence

# This script is based on DNABERT implementation


def create_raptscore_args(
    file_path, output_path, kmer, seq_index, label_index, test_ratio, noshuffle=False
):
    """
    Create arguments object for Process_raptscore function
    Args:
        file_path: Path to input data directory
        output_path: Path to output directory
        kmer: K-mer value
        seq_index: Index of sequence column
        label_index: Index of label column
        test_ratio: Test data ratio
        noshuffle: Whether to skip data shuffling
    Returns:
        argparse.Namespace: Arguments object compatible with Process_raptscore
    """
    args = argparse.Namespace()
    args.file_path = file_path
    args.output_path = output_path
    args.kmer = int(kmer)
    args.seq_index = int(seq_index)
    args.label_index = int(label_index)
    args.test_ratio = float(test_ratio)
    args.noshuffle = noshuffle
    args.seed = 24  # Default seed
    args.dev = False  # Default dev mode
    args.alldev = False  # Default alldev mode
    args.task = "raptscore"  # Task type
    return args


def write_file(
    lines, path, kmer, head=True, seq_index=0, label_index=1, duplication=None
):
    with open(path, "wt") as f:
        tsv_w = csv.writer(f, delimiter="\t")
        if head:
            tsv_w.writerow(["setence", "label"])
        for line in lines:
            if duplication:
                for i in range(0, kmer):
                    sentence = str(
                        get_kmer_sentence(
                            "".join(line[seq_index].split())[i:], kmer, stride=kmer
                        )
                    )
                    label = str(line[label_index])
                    tsv_w.writerow([sentence, label])
            else:
                if kmer == 0:
                    sentence = str(line[seq_index])
                else:
                    # sentence = str(get_kmer_sentence("".join(line[seq_index].split()), kmer, stride=2))
                    sentence = str(
                        get_kmer_sentence("".join(line[seq_index].split()), kmer)
                    )
                if label_index == None:
                    label = "0"
                else:
                    label = str(line[label_index])
                tsv_w.writerow([sentence, label])


def Process_raptscore(args):
    random.seed(args.seed)
    train_and_test = False
    train = os.path.join(args.file_path, "train.csv")
    train_file = open(train, "r", encoding="utf-8-sig")
    train_lines = list(csv.reader(train_file, delimiter=",", quotechar=None))[1:]
    lines = train_lines
    if train_and_test:
        test = os.path.join(args.file_path, "test.csv")
        test_file = open(test, "r", encoding="utf-8-sig")
        test_lines = list(csv.reader(test_file, delimiter=",", quotechar=None))[1:]
        lines = train_lines + test_lines

    max_length = 0
    for line in lines:
        if len(line[args.seq_index]) > max_length:
            max_length = len(line[args.seq_index])
    if not args.noshuffle:
        random.seed(args.seed)
        random.shuffle(train_lines)

    if args.alldev:
        train_lines = train_lines
    else:
        if not train_and_test:
            if args.dev:
                num_dev = int(len(train_lines) / 10)
                num_test = int(len(train_lines) / 5)
                dev_lines = train_lines[:num_dev]
                test_lines = train_lines[num_dev:num_test]
                train_lines = train_lines[num_test:]
            else:
                num_dev = int(len(train_lines) * args.test_ratio)
                train_lines = train_lines[num_dev:]
                test_lines = train_lines[:num_dev]

    print(train_lines[0])

    for kmer in range(args.kmer, args.kmer + 1):
        if args.dev:
            output_path = (
                args.output_path
                if args.output_path
                else os.path.join(args.file_path, str(kmer) + "dev")
            )
        else:
            output_path = (
                args.output_path
                if args.output_path
                else os.path.join(args.file_path, str(kmer))
            )
        if not os.path.exists(output_path):
            os.makedirs(output_path)
        if args.alldev:
            write_file(
                train_lines,
                os.path.join(output_path, "dev.tsv"),
                kmer,
                head=True,
                seq_index=args.seq_index,
                label_index=args.label_index,
            )
        else:
            write_file(
                train_lines,
                os.path.join(output_path, "train.tsv"),
                kmer,
                head=True,
                seq_index=args.seq_index,
                label_index=args.label_index,
            )
            if args.dev:
                write_file(
                    dev_lines,
                    os.path.join(output_path, "dev.tsv"),
                    kmer,
                    head=True,
                    seq_index=args.seq_index,
                    label_index=args.label_index,
                )
                os.makedirs(os.path.join(output_path, "test"))
                write_file(
                    test_lines,
                    os.path.join(output_path, "test", "dev.tsv"),
                    kmer,
                    head=True,
                    seq_index=args.seq_index,
                    label_index=args.label_index,
                )
                write_file(
                    test_lines,
                    os.path.join(output_path, "val_original.tsv"),
                    kmer=0,
                    head=True,
                    seq_index=args.seq_index,
                    label_index=args.label_index,
                )
            else:
                write_file(
                    test_lines,
                    os.path.join(output_path, "dev.tsv"),
                    kmer,
                    head=True,
                    seq_index=args.seq_index,
                    label_index=args.label_index,
                )
                write_file(
                    test_lines,
                    os.path.join(output_path, "val_original.tsv"),
                    kmer=0,
                    head=True,
                    seq_index=args.seq_index,
                    label_index=args.label_index,
                )

    print("max length: %d" % (max_length))
    print("output_path", output_path)


def Process(args):
    if args.output_path != None:
        output_path = args.output_path
    else:
        root_path = (
            "/".join(args.file_path.split("/")[:-1]) + "/" + str(args.kmer) + "/"
        )
        output_path = root_path + args.file_path.split("/")[-1]
        if not os.path.exists(root_path):
            os.makedirs(root_path)

    old_file = open(args.file_path, "r", encoding="utf-8-sig")
    lines = list(csv.reader(old_file, delimiter=args.delimiter, quotechar=None))

    write_file(
        lines,
        output_path,
        args.kmer,
        head=args.head,
        seq_index=args.seq_index,
        label_index=args.label_index,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--kmer",
        default=1,
        type=int,
        help="K-mer",
    )
    parser.add_argument(
        "--seed",
        default=24,
        type=int,
        help="Which random seed to use",
    )
    parser.add_argument(
        "--test_ratio",
        default=0.1,
        type=float,
        help="test_data_ratio",
    )
    parser.add_argument(
        "--task",
        default="",
        type=str,
        help="which task to do",
    )
    parser.add_argument(
        "--file_path",
        default=None,
        type=str,
        help="The path of the file to be processed",
    )
    parser.add_argument(
        "--output_path",
        default=None,
        type=str,
        help="The path of the processed data",
    )
    parser.add_argument(
        "--delimiter",
        default=",",
        type=str,
        help="The path of the processed data",
    )
    parser.add_argument(
        "--head",
        action="store_true",
        help="The path of the processed data",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Use this flag to split data as (8:1:1), else (9:1)",
    )
    parser.add_argument(
        "--train_and_test",
        action="store_true",
        help="Use this flag to split data as (8:1:1), else (9:1)",
    )
    parser.add_argument(
        "--alldev",
        action="store_true",
        help="Use this flag to treat all data as dev for prediction ",
    )
    parser.add_argument(
        "--noshuffle",
        action="store_true",
        help="do not shuffle data",
    )
    parser.add_argument(
        "--seq_index",
        default=2,
        type=int,
        help="index of seq in the original csv file",
    )
    parser.add_argument(
        "--label_index",
        default=3,
        type=int,
        help="index of label in the original csv file",
    )
    args = parser.parse_args()

    if args.task == "raptscore":
        Process_raptscore(args)
    else:
        raise ValueError(f"Invalid task name: {args.task}")


if __name__ == "__main__":
    main()
