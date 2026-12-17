"""Build Atari Freeway source VLM/memory from frozen source-task policies."""

import sys

from train_target_atari import main


if __name__ == '__main__':
    if '--source_rebuild_only' not in sys.argv:
        sys.argv.append('--source_rebuild_only')
    main()
