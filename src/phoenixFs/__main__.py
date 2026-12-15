"""Recover deleted baseline JPEG candidates from an MBR disk image."""
import argparse
import sys
from mmap import ACCESS_READ, mmap
from pathlib import Path

from .partition.mbr import find_fat32_partition_entries, parse_mbr_partition_table
from .recovery.fat32 import SearchLimitReached, iter_deleted_jpeg_candidates_in_fat32_partition


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="MBR disk image file")
    parser.add_argument("output", type=Path, help="new directory for recovered candidates")
    parser.add_argument("--max-clusters", type=int, default=3,
                        help="cluster limit for fragmented JPEGs only (default 3)")
    parser.add_argument("--max-attempts", type=int, default=20000,
                        help="fragment extensions per partition (default 20000)")
    parser.add_argument("--sector-size", type=int, choices=(512, 4096), default=512)
    args = parser.parse_args(argv)
    if args.max_clusters < 1:
        parser.error("--max-clusters must be positive")

    if args.max_attempts < 1:
        parser.error("--max-attempts must be positive")

    partial = False
    count = 0
    try:
        with args.image.open("rb") as source, mmap(source.fileno(), 0, access=ACCESS_READ) as disk:
            partitions = find_fat32_partition_entries(parse_mbr_partition_table(disk[:512]))
            if not partitions:
                raise ValueError("No supported FAT32 partition found.")
            args.output.mkdir(parents=True, exist_ok=False)
            for partition in partitions:
                try:
                    for candidate in iter_deleted_jpeg_candidates_in_fat32_partition(
                        disk, partition, args.max_clusters, args.sector_size, carve=True,
                        max_attempts=args.max_attempts,
                    ):
                        name = f"p{partition.entry_index + 1}-c{candidate.cluster_order[0]}-{count + 1}.jpg"
                        with (args.output / name).open("xb") as recovered:
                            recovered.write(candidate.jpeg_bytes)
                        count += 1
                        method = "directory" if candidate.directory_entry else "signature"
                        order = candidate.cluster_order
                        label = f"{order[0]}..{order[-1]}" if len(order) > 16 and all(
                            n == order[0] + i for i, n in enumerate(order)
                        ) else str(order)
                        print(f"{name}  clusters={label}  source={method}")
                except SearchLimitReached:
                    partial = True
                    print(f"Partition {partition.entry_index + 1}: fragmented search incomplete. "
                          "Increase --max-attempts to continue further.", file=sys.stderr)
    except (OSError, ValueError, EOFError) as exc:
        print(f"Recovery stopped after {count} candidate(s): {exc}", file=sys.stderr)
        return 1
    print(f"Recovered {count} candidate(s).")
    return 2 if partial else 0


if __name__ == "__main__":
    raise SystemExit(main())
