"""Upload a training split to Adaption as a raw (training-ready) dataset.

Usage: uv run --env-file .env python data/upload_raw.py data/splits/<name>_train.jsonl
"""

import sys
import time

from adaption import Adaption


def main():
    path = sys.argv[1]
    c = Adaption()
    ds = c.datasets.upload_file(path, processing_mode="raw", column_mapping={"prompt": "prompt", "completion": "completion"})
    print("dataset_id:", ds.dataset_id)
    while True:
        st = c.datasets.get_status(ds.dataset_id)
        if st.status == "failed":
            raise SystemExit(f"ingestion failed: {st}")
        if st.row_count is not None:
            print("status:", st.status, "rows:", st.row_count)
            break
        time.sleep(5)


if __name__ == "__main__":
    main()
