"""Run the evaluated Cadmium-only pipeline on PNG/JPEG/WEBP images."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
from coloring_repair.io import read_gray,write_png,fill
from coloring_repair.inference import load_session,predict_full_udf
from coloring_repair.repair import repair


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True,help='Image or directory')
    parser.add_argument('--output',type=Path,default=Path('outputs'))
    parser.add_argument('--model',type=Path,default=Path('models/gap_closer_fp32.onnx'))
    parser.add_argument('--udf-dir',type=Path,help='Optional aligned cached .npy maps, named by image stem; skips inference')
    parser.add_argument('--method',choices=['cadmium','hybrid'],default='cadmium')
    parser.add_argument('--flat-dir',type=Path,help='Optional aligned cached FlatMagic .npy maps')
    parser.add_argument('--flat-root',type=Path,default=Path('third_party/flat_magic_backend/src'))
    parser.add_argument('--flat-checkpoint',type=Path)
    parser.add_argument('--seed',nargs=2,type=int,metavar=('X','Y'),help='Optional fill preview (single image only)')
    parser.add_argument("--known-seeds", action="store_true", help="Use fixed evaluation points for the ten bundled images")
    args=parser.parse_args()
    if args.seed and args.known_seeds: parser.error("Choose --seed or --known-seeds, not both")
    cv2.setNumThreads(4)
    paths=sorted(f for f in args.input.iterdir() if f.suffix.lower() in {'.png','.jpg','.jpeg','.webp','.bmp'}) if args.input.is_dir() else [args.input]
    if not paths or any(not f.is_file() for f in paths): parser.error('No input images found')
    if args.seed and len(paths)!=1: parser.error('--seed requires one image')
    if len({f.stem for f in paths})!=len(paths): parser.error('Input filenames must have unique stems')
    if args.udf_dir is None and not args.model.is_file(): parser.error(f'Model not found: {args.model}')
    session=None if args.udf_dir else load_session(args.model)
    flat_model=None
    if args.method=='hybrid':
        from coloring_repair.hybrid import repair_hybrid
        if not args.flat_dir:
            from coloring_repair.flatmagic import load_model,predict_flatmagic
            flat_model=load_model(args.flat_root,args.flat_checkpoint)
    args.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    for path in paths:
        image=read_gray(path)
        seed=args.seed
        if args.known_seeds:
            from coloring_repair.evaluation import evaluation_seed
            seed=evaluation_seed(path.stem,image.shape)
        if seed is not None and (not (0 <= seed[0] < image.shape[1] and 0 <= seed[1] < image.shape[0]) or image[seed[1],seed[0]] <= 127):
            raise ValueError(f"Evaluation seed is not in a white region: {path.name}: {seed}")
        start=perf_counter()
        udf=np.load(args.udf_dir/f'{path.stem}.npy',allow_pickle=False) if args.udf_dir else predict_full_udf(image,session)
        if args.method=='hybrid':
            flat=np.load(args.flat_dir/f'{path.stem}.npy',allow_pickle=False) if args.flat_dir else predict_flatmagic(image,flat_model)
        inference=perf_counter()-start
        start=perf_counter()
        repaired,labels,accepted,logs=repair(image,udf) if args.method=='cadmium' else repair_hybrid(image,udf,flat,mode='hybrid')
        post=perf_counter()-start
        folder=args.output/path.stem;folder.mkdir(exist_ok=True)
        write_png(folder/'repaired.png',repaired)
        np.save(folder/'labels.npy',labels,allow_pickle=False)
        added=(image>127)&(repaired<=127)
        overlay=cv2.cvtColor(image,cv2.COLOR_GRAY2BGR); overlay[added]=(0,0,255)
        write_png(folder/'added_lines.png',overlay)
        (folder/'decisions.json').write_text(json.dumps(logs,indent=2),encoding='utf-8')
        if seed is not None:
            write_png(folder/'original.png',image)
            baseline=cv2.connectedComponents((image>127).astype(np.uint8),connectivity=4)[1]
            write_png(folder/'before_fill.png',fill(image,baseline,seed))
            write_png(folder/'after_fill.png',fill(repaired,labels,seed))
        row=dict(image=path.name,method=args.method,bridges=len(accepted),added_pixels=int(added.sum()),prediction_source=('cadmium_cache' if args.udf_dir else 'cadmium_onnx')+(' + flat_cache' if args.method=='hybrid' and args.flat_dir else ' + flat_pytorch' if args.method=='hybrid' else ''),prediction_or_load_seconds=inference,postprocessing_seconds=post,compute_seconds=inference+post)
        rows.append(row); print(row,flush=True)
    with (args.output/'metrics.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

if __name__=='__main__': main()
