import glob
import sys


def get_paths(pattern):
    paths = sorted(glob.glob(pattern))
    return paths


def extract_paths(dup, randonly, strict, raptnum, fname, pattern_template):
    """Extract paths using glob pattern with parameters."""
    pattern = pattern_template.format(
        Raptnum=raptnum, dup=dup, randonly=randonly, strict=strict, fname=fname
    )
    return sorted(glob.glob(pattern))


def filter_latest_by_round(paths):
    """Filter paths to keep only the latest timestamp for each round."""
    import re
    from collections import defaultdict

    # Group paths by round number
    round_groups = defaultdict(list)

    for path in paths:
        # Extract round number (R1, R2, RALL, etc.)
        round_match = re.search(r"_strict\+R([^/]+)/", path)
        if round_match:
            round_num = round_match.group(1)
            round_groups[round_num].append(path)

    # For each round, keep only the latest timestamp
    latest_paths = []
    for round_num, round_paths in round_groups.items():
        if not round_paths:
            continue

        # Extract timestamp and find the latest
        latest_path = None
        latest_timestamp = ""

        for path in round_paths:
            # Extract timestamp (YYYYMMDD_HHMMSS)
            timestamp_match = re.search(r"/(\d{8}_\d{6})/", path)
            if timestamp_match:
                timestamp = timestamp_match.group(1)
                if timestamp > latest_timestamp:
                    latest_timestamp = timestamp
                    latest_path = path

        if latest_path:
            latest_paths.append(latest_path)

    return sorted(latest_paths)


if __name__ == "__main__":
    dup = sys.argv[1]
    randonly = sys.argv[2]
    strict = sys.argv[3]
    Raptnum = sys.argv[4]
    fname = sys.argv[5]
    fstring_arg = sys.argv[6]

    pattern = fstring_arg.format(
        Raptnum=Raptnum, dup=dup, randonly=randonly, strict=strict, fname=fname
    )

    paths = get_paths(pattern)

    for path in paths:
        print(path)
