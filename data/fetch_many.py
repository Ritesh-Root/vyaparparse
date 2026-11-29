"""Wait for several Adaption datasets and download each as JSONL when it succeeds.
Usage: uv run --env-file .env python data/fetch_many.py name=dataset_id [name=dataset_id ...]  -> data/raw/<name>.jsonl
"""
import sys, time
from adaption import Adaption
c = Adaption()
todo = dict(a.split("=") for a in sys.argv[1:])
while todo:
    for name, ds in list(todo.items()):
        st = c.datasets.get_status(ds)
        if st.status in ("succeeded", "failed"):
            del todo[name]
            print(name, ds, st.status, st.row_count, flush=True)
            if st.status == "succeeded":
                for a in range(6):
                    try:
                        c.datasets.download(ds, file_format="jsonl").write_to_file(f"data/raw/{name}.jsonl"); break
                    except Exception as e:
                        print("  retry", a, str(e)[:100], flush=True); time.sleep(20)
    if todo:
        time.sleep(90)
print("balance", c.datasets.invent(dataset_prompt="balance check", domains=["corporate_business"], rows=10, estimate=True).available_credits)
