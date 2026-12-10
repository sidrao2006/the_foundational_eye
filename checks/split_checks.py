"""Check step `splits`: the rules every split must obey (they are also enforced when probing writes the splits)."""

from checks.config import ChecksConfig
from checks.report import result
from common.io import read_parquet
from common.paths import RunPaths, require
from common.tables import included_images
from probing.splits import broken_rules


def check_splits(config: ChecksConfig, paths: RunPaths) -> list[dict]:
    require(paths.manifest, paths.splits)
    return [result(rule, len(broken), not broken, ", ".join(broken))
            for rule, broken in broken_rules(read_parquet(paths.splits), included_images(read_parquet(paths.manifest)))]
