import os
from typing import Union

import numpy as np

from bonsai.paths import get_models_path


def generate_unused_run_id(
    model_dir: str = get_models_path(), string_match="run_id_"
) -> Union[None, int]:
    global_used_ids = [0]
    for dirpath, _, _ in os.walk(model_dir):
        d = os.path.split(dirpath)[1]
        suffix = d.replace(string_match, "")
        # Named runs (e.g. run_id=pipeline_testing) can't clash with numeric ids
        if d.startswith(string_match) and suffix.isdigit():
            global_used_ids.append(int(suffix))

    # find a globally unique one
    run_id = 0
    while run_id in global_used_ids:
        run_id = int(np.random.randint(1000, 999999))

    return run_id
