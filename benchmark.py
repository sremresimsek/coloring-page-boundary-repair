"""Re-run the selected pipeline against the paired synthetic dataset."""
import argparse,csv
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
from coloring_repair.io import read_gray
from coloring_repair.inference import load_session,predict_full_udf
from coloring_repair.repair import repair
from coloring_repair.metrics import evaluate


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--model',type=Path,default=Path('models/gap_closer_fp32.onnx'))
    parser.add_argument('--output',type=Path,default=Path('outputs/benchmark_cadmium.csv'))
    parser.add_argument('--limit',type=int)
    args=parser.parse_args();cv2.setNumThreads(4)
    session=load_session(args.model)
    with (args.dataset/'manifest.csv').open(encoding='utf-8-sig') as f: samples=list(csv.DictReader(f))
    if args.limit is not None: samples=samples[:args.limit]
    if not samples: parser.error('No samples')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w',newline='',encoding='utf-8') as f:
        writer=None
        for row in samples:
            name=row['name']; gt=np.load(args.dataset/'ground_truth'/f'{name}.npy',allow_pickle=False)
            clean=read_gray(args.dataset/'clean'/f'{name}.png')
            a=tuple(int(row[k]) for k in ('seed_a_x','seed_a_y')); b=tuple(int(row[k]) for k in ('seed_b_x','seed_b_y'))
            if not np.array_equal(gt,cv2.connectedComponents((clean>127).astype(np.uint8),connectivity=4)[1]):
                raise ValueError(f'Ground truth mismatch: {name}')
            for kind in ('damaged','clean'):
                img=read_gray(args.dataset/kind/f'{name}.png'); deleted=(clean<=127)&(img>127)
                start=perf_counter(); udf=predict_full_udf(img,session); inf=perf_counter()-start
                for method in ('baseline','cadmium'):
                    start=perf_counter()
                    if method=='baseline': repaired=img.copy(); labels=cv2.connectedComponents((img>127).astype(np.uint8),connectivity=4)[1]; bridges=0
                    else: repaired,labels,accepted,_=repair(img,udf);bridges=len(accepted)
                    post=perf_counter()-start; m_inf=inf if method=='cadmium' else 0.0
                    rec=dict(name=name,kind=kind,radius=row['radius'],method=method,bridges=bridges,inference_seconds=m_inf,postprocessing_seconds=post,total_seconds=m_inf+post,**evaluate(gt,labels,img,repaired,deleted,a,b))
                    if writer is None: writer=csv.DictWriter(f,fieldnames=list(rec));writer.writeheader()
                    writer.writerow(rec);f.flush()
                print(name,kind,'done',flush=True)

if __name__=='__main__':main()
