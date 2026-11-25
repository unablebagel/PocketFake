"""Run the detector on a source/case dataset and save a review contact sheet."""
import argparse
import json
from pathlib import Path
import sys
import time
import hashlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image, ImageDraw, ImageOps
from pocketfake.pipeline import analyze_image


def overview(root, output):
    cases = sorted(p for p in root.glob('*/*') if p.is_dir())
    sheet = Image.new('RGB', (1000, 210 * len(cases)), 'white')
    draw = ImageDraw.Draw(sheet)
    for row, case in enumerate(cases):
        draw.text((5, row * 210 + 5), str(case.relative_to(root)), fill='black')
        for col, kind in enumerate(('original', 'edited')):
            paths = [p for p in case.glob(kind + '.*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png')]
            if paths:
                with Image.open(paths[0]) as source:
                    im = ImageOps.exif_transpose(source).convert('RGB')
                im.thumbnail((410, 185))
                sheet.paste(im, (160 + col * 420, row * 210 + 20))
    output.mkdir(parents=True, exist_ok=True)
    sheet.save(output / 'dataset_overview.jpg')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--overview-only', action='store_true')
    parser.add_argument('--sources', nargs='+')
    parser.add_argument('--profile', choices=('balanced', 'legacy', 'contextual'), default='balanced')
    parser.add_argument('--resume', action='store_true', help='skip completed reports with the requested profile')
    args = parser.parse_args()
    overview(args.dataset, args.output)
    if args.overview_only:
        return
    summary = []
    for case in sorted(p for p in args.dataset.glob('*/*') if p.is_dir()):
        if args.sources and case.parent.name not in args.sources:
            continue
        paths = [p for p in case.glob('edited.*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png')]
        if not paths:
            paths = list(case.glob('original.jpg'))
        if not paths:
            continue
        destination = args.output / case.relative_to(args.dataset)
        if args.resume and (destination / 'report.json').exists():
            previous = json.loads((destination / 'report.json').read_text(encoding='utf-8'))
            if (previous.get('configuration', {}).get('residual_profile') == args.profile and
                previous.get('image', {}).get('sha256') == hashlib.sha256(paths[0].read_bytes()).hexdigest()):
                print(f'Skipping completed {case.relative_to(args.dataset)}', flush=True)
                continue
        start = time.monotonic()
        try:
            report = analyze_image(paths[0], destination, residual_profile=args.profile)
            item = {'case': str(case.relative_to(args.dataset)), 'input': str(paths[0]),
                    'report': str(destination / 'report.json'),
                    'control': paths[0].stem == 'original',
                    'regions': len(report['suspicious_regions'])}
        except Exception as exc:
            item = {'case': str(case.relative_to(args.dataset)), 'error': str(exc)}
        item['seconds'] = round(time.monotonic() - start, 2)
        summary.append(item)
        print(json.dumps(item), flush=True)
        suffix = '_' + '-'.join(args.sources) if args.sources else ''
        (args.output / f'run_summary{suffix}.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
