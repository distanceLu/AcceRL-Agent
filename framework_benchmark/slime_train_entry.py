"""Private local Ray cluster; never joins or stops another job's cluster."""
import os
import runpy
import sys

import ray

from .runtime import SLIME

if __name__ == '__main__':
    async_train = sys.argv[1:2] == ['--async-train']
    if async_train:
        del sys.argv[1]
    ray.init(address='local', num_gpus=4, num_cpus=24, include_dashboard=False,
             _temp_dir=f'/tmp/slime-textworld-{os.getpid()}')
    try:
        if async_train:
            from .slime_async_train import main

            main()
        else:
            runpy.run_path(str(SLIME / 'train.py'), run_name='__main__')
    finally:
        ray.shutdown()
