"""Builds GemmaSpan-data into dataset/ beside this file, with work files under work/. Run the commands in this order,
from any directory. ContractNLI is read from work/raw/contract_nli/contract-nli.zip (from
stanfordnlp.github.io/contract-nli). Every other source is downloaded.

    python build.py collect     load every source, cut filler, assemble train, dev, cal and test
    python build.py validate    check the assembled files
    python build.py clean       remove test leaks from train and top it up with Pile-NER
    python build.py split       make dev, cal and test, and list train documents that overlap a test
    python build.py resample    write the final train, leaving out the documents in exclude_documents.txt
    python build.py all         run every command in order
"""

import logging
import sys

from clean import clean
from collect import collect
from splits import resample_train, split
from validate import validate

COMMANDS = {"collect": collect, "validate": validate, "clean": clean, "split": split, "resample": resample_train}


def main(command):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    if command == "all":
        for fn in COMMANDS.values():
            fn()
    elif command in COMMANDS:
        COMMANDS[command]()
    else:
        raise SystemExit(f"unknown command {command!r}; commands: {', '.join(COMMANDS)}, all")


if __name__ == "__main__":
    main(sys.argv[1])
