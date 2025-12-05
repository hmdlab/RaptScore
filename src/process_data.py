import os
from process_finetune_data import Process_raptscore, create_raptscore_args


def process_data_function(data_path, out_path, kmer="3", seq_index="0"):
    """
    Process data for fine-tuning
    Args:
        data_path: Path to input data directory
        out_path: Path to output directory
        kmer: K-mer value (default: "3")
        seq_index: Index of sequence column (default: "0")
    """

    args = create_raptscore_args(
        file_path=data_path,
        output_path=out_path,
        kmer=kmer,
        seq_index=seq_index,
        label_index=-1,  
        test_ratio=0.01, 
        noshuffle=True,  
    )

    Process_raptscore(args)


def main():
    """
    Main function for backward compatibility with environment variable approach
    """
    data_path = os.getenv("DATA_PATH")
    out_path = os.getenv("OUT_PATH")
    seq_index = os.getenv("seq_index", "0")
    kmer = os.getenv("KMER", "3")

    if not data_path or not out_path:
        raise ValueError("DATA_PATH and OUT_PATH environment variables must be set")

    process_data_function(data_path, out_path, kmer, seq_index)


if __name__ == "__main__":
    main()
