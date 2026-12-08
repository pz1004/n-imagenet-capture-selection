"""Refit a path-specific Event Histogram batch-normalization state on 4,500 unlabeled sources."""
import argparse
import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
from extensions.multiseed import regenerate_histogram as training


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("condition",choices=("vertical","horizontal","square"))
    p.add_argument("--seed",type=int,choices=range(1,6),required=True)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--ev-tta",type=Path,required=True,help="Pinned upstream Ev-TTA repository")
    p.add_argument("--output",type=Path,required=True,help="New destination")
    args=p.parse_args()
    if args.output.exists() or not torch.cuda.is_available():
        p.error("Supply a new output directory and a CUDA-enabled PyTorch installation")
    torch.set_num_threads(2)
    releases={(r["kind"],r["condition_or_model"]):r for r in training.csv_rows(training.DATA/"input_releases.csv")
              if r["model_set"]=="full"}
    archive_spec=releases["event_archive","variant5" if args.condition=="square" else args.condition]
    objective=training.loss_components(args.ev_tta)
    adapt, groups, _, _=training.load_split()
    if len(adapt)!=4500:
        raise ValueError("Unlabeled adaptation subset changed")
    torch.manual_seed(args.seed)
    net=training.classifier(args.weights,"histogram",releases["checkpoint","histogram"],1000,"cuda")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with ExitStack() as ctx:
        z=training.checked_archive(ctx,args.archive,archive_spec,None)
        pool=ctx.enter_context(ThreadPoolExecutor(6))
        members=training.check_manifest(z,groups)
        cached=training.cache_adaptation(z,members,adapt,pool)
        state, receipt=training.fit(net,cached,args.seed,pool,objective)
        stage=Path(ctx.enter_context(tempfile.TemporaryDirectory(dir=args.output.parent)))/"weights"
        stage.mkdir()
        torch.save(state,stage/"bn.pt")
        (stage/"training.json").write_text(json.dumps(receipt,indent=2)+"\n")
        original=torch.load(HERE/"states"/args.condition/f"seed{args.seed}.pt",map_location="cpu",weights_only=True)
        if state.keys()!=original.keys():
            raise ValueError("Batch-normalization fields have changed")
        diff=max(float((state[k].double()-original[k].double()).abs().max()) for k in state)
        (stage/"comparison.json").write_text(json.dumps({"max_absolute_tensor_difference":diff,
            "released_state":f"{args.condition}/seed{args.seed}.pt","torch":str(torch.__version__)},indent=2)+"\n")
        stage.rename(args.output)
        print(f"Maximum absolute tensor difference from the distributed state: {diff:.8g}")


if __name__=="__main__":
    main()
