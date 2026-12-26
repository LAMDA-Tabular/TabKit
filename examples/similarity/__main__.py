"""Train this external family through the shared pretraining entry point."""

import sys

from examples.pretrain import main
from examples.similarity.tabkit_similarity import register

if __name__ == "__main__":
    register()
    main(["--model", "Similarity", *sys.argv[1:]])
