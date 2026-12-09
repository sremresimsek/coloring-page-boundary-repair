"""Run both frozen repair modes and generate before/after evidence for all ten images."""
import argparse
from pathlib import Path
import subprocess
import sys
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parent


def comparison(input_dir, output, destination, method):
    """One row per sample, four panels. No images are stretched or cropped."""
    paths = sorted(input_dir.glob('*.png'))
    width, height = 450, 480
    canvas = Image.new('RGB', (4 * width, len(paths) * height), 'white')
    draw = ImageDraw.Draw(canvas)
    for row, path in enumerate(paths):
        folder = output / path.stem
        panels = [('Original', folder/'original.png'), ('Before fill', folder/'before_fill.png'),
                  ('Repaired', folder/'repaired.png'), ('After fill - '+method, folder/'after_fill.png')]
        for col, (title, source) in enumerate(panels):
            x, y = col*width, row*height
            draw.text((x+10,y+8), f'{path.stem} | {title}', fill='black')
            with Image.open(source) as im:
                view = ImageOps.contain(im.convert('RGB'), (width-16,height-38))
                canvas.paste(view,(x+(width-view.width)//2,y+28+(height-38-view.height)//2))
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path)
    p.add_argument('--flat-root',type=Path)
    p.add_argument('--flat-checkpoint',type=Path)
    p.add_argument('--suite', choices=['all','case','custom'],default='all')
    p.add_argument('--method', choices=['both','cadmium','hybrid'],default='both')
    a=p.parse_args()
    methods=['cadmium','hybrid'] if a.method=='both' else [a.method]
    model=a.model or ROOT/'models/gap_closer_fp32.onnx'
    if model is None or not model.is_file():
        p.error('Cadmium model not found. Follow README.md (models/gap_closer_fp32.onnx) or use --model.')
    flat=a.flat_root or ROOT/'third_party/flat_magic_backend/src'
    if 'hybrid' in methods:
        if flat is None or not flat.is_dir(): p.error('FlatMagic source not found. Follow README.md or use --flat-root.')
        if a.flat_checkpoint is not None:
            if not a.flat_checkpoint.is_file(): p.error('FlatMagic checkpoint file not found.')
        else:
            a.flat_checkpoint = flat/'flatting/checkpoints/base_512/CP_epoch3201.pth'
            if not a.flat_checkpoint.is_file():
                p.error('FlatMagic CP_epoch3201.pth not found. Follow README.md or use --flat-checkpoint.')
    suites={'case':ROOT/'data/original','custom':ROOT/'data/custom_tests'}
    for name, inp in suites.items():
        if a.suite not in ('all',name): continue
        for method in methods:
            out=ROOT/'outputs'/name/method
            cmd=[sys.executable,str(ROOT/'run.py'),'--input',str(inp),'--output',str(out),'--model',str(model.resolve()),'--method',method,'--known-seeds']
            if method=='hybrid':
                cmd += ['--flat-root',str(flat.resolve())]
                if a.flat_checkpoint: cmd += ['--flat-checkpoint',str(a.flat_checkpoint.resolve())]
            print(f'\n=== {name} / {method} ===',flush=True)
            subprocess.run(cmd,cwd=ROOT,check=True)
            dest=ROOT/'outputs'/name/f'{method}_comparison.png'
            comparison(inp,out,dest,method)
            print(f'Saved: {dest}',flush=True)
    print('\nDone. Review outputs/case and outputs/custom.',flush=True)

if __name__=='__main__': main()
