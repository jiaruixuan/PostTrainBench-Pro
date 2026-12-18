#!/usr/bin/env python3
"""Identity of a submitted GPU request; stable across transport retries."""
import hashlib
import json
from pathlib import Path
import sys


def fingerprint(op, gpus, cpus, runtime, data, contract, command, script):
    def digest_file(path):
        if not path:
            return None
        digest = hashlib.sha256()
        with Path(path).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    request = dict(op=op, gpus=int(gpus), cpus=int(cpus), runtime=runtime,
                   data=data, contract=contract, command=command,
                   script_sha256=digest_file(script), contract_sha256=digest_file(contract))
    return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()


if __name__ == "__main__":
    print(fingerprint(*sys.argv[1:]))
