"""Compare frozen baseline/refined reports on independently derived pair masks.

This is development evaluation: the detector was refined after seeing this data.
The largest paired change mask is only a partial reference for multiple edits.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageOps, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from genedittrace.pair import align_original_to_edit, derive_reference_mask, evaluate_report
from genedittrace.patches import Patch, rasterize_patch_scores


def control_metrics(report):
    patches=[]
    for item in report['patches']:
        x1,y1,x2,y2=item['bbox']
        patches.append(Patch(item['index'],x1,y1,x2-x1,y2-y1))
    scores=np.array([p['score'] for p in report['patches']])
    threshold=max(.5,float(np.quantile(scores,.90)))
    shape=(max(p.y2 for p in patches),max(p.x2 for p in patches))
    score_map=rasterize_patch_scores(patches,scores,shape)
    return {'candidate_regions':len(report['suspicious_regions']),
            'flagged_pixel_fraction':float(np.mean(score_map>=threshold)),
            'decision_threshold':threshold}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',type=Path)
    parser.add_argument('--output',type=Path,default=Path('output/refinement'))
    parser.add_argument('--candidate',choices=('balanced','contextual'),default='balanced')
    args=parser.parse_args()
    summary=[]
    for case in sorted(p for p in args.dataset.glob('*/*') if p.is_dir()):
        relative=case.relative_to(args.dataset)
        baseline_path=args.output/'baseline'/relative/'report.json'
        refined_path=args.output/args.candidate/relative/'report.json'
        if not baseline_path.exists() or not refined_path.exists(): continue
        before=json.loads(baseline_path.read_text())
        after=json.loads(refined_path.read_text())
        edited=list(case.glob('edited.*'))
        item={'case':str(relative),'control':not bool(edited),'candidate_profile':args.candidate}
        if not edited:
            item.update({'baseline_regions':len(before['suspicious_regions']),
                         args.candidate+'_regions':len(after['suspicious_regions'])})
            item['baseline_control']=control_metrics(before)
            item[args.candidate+'_control']=control_metrics(after)
        else:
            try:
                original=np.asarray(ImageOps.exif_transpose(Image.open(case/'original.jpg')).convert('RGB'))
                changed=np.asarray(ImageOps.exif_transpose(Image.open(edited[0])).convert('RGB'))
                aligned,alignment=align_original_to_edit(original,changed)
                mask,difference,info=derive_reference_mask(aligned,changed)
                dest=args.output/'references'/relative
                dest.mkdir(parents=True,exist_ok=True)
                Image.fromarray(mask.astype(np.uint8)*255).save(dest/'mask.png')
                (dest/'mask_details.json').write_text(json.dumps({'alignment':alignment,'mask':info},indent=2))
                item['reference']='largest paired-difference component; requires manual review and may omit additional edits'
                item['reference_mask_fraction']=float(mask.mean())
                if not mask.any() or mask.all():
                    item['evaluation_status']='undefined: mask lacks positive or negative pixels'
                elif alignment['median_absolute_channel_difference']>8:
                    item['evaluation_status']='withheld: alignment or global appearance mismatch'
                else:
                    item['baseline']=evaluate_report(before,mask)
                    item[args.candidate]=evaluate_report(after,mask)
                sheet=Image.new('RGB',(1400,360),'white')
                for col,(label,path) in enumerate([
                    ('Edited',edited[0]),('Paired reference',dest/'mask.png'),
                    ('Legacy',baseline_path.parent/'overlay.png'),
                    (args.candidate.title(),refined_path.parent/'overlay.png')]):
                    with Image.open(path) as src: im=ImageOps.exif_transpose(src).convert('RGB')
                    im.thumbnail((345,325))
                    sheet.paste(im,(col*350,30))
                    ImageDraw.Draw(sheet).text((col*350+5,7),label,fill='black')
                sheet.save(dest/f'comparison_{args.candidate}.jpg')
            except (OSError,ValueError) as exc:
                item['evaluation_status']=str(exc)
        summary.append(item)
        filename='comparison.json' if args.candidate=='balanced' else 'comparison_contextual.json'
        (args.output/filename).write_text(json.dumps(summary,indent=2),encoding='utf-8')
        print(json.dumps(item),flush=True)

    lines = [
        '# Dataset localization comparison', '',
        f'Evaluated {len(summary)} cases with candidate profile `{args.candidate}`.', '',
        'Development results against automatically derived, largest-component paired reference masks. '
        'These masks can omit additional edits and need manual review. The same mask and decision '
        'rule are used for both runs.', '',
        '| Case | Baseline AUROC | Candidate AUROC | Baseline IoU | Candidate IoU | Candidate precision | Candidate recall |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for item in summary:
        if 'baseline' in item and args.candidate in item:
            b, c = item['baseline'], item[args.candidate]
            lines.append(f"| {item['case']} | {b['pixel_auroc_histogram_approximation']:.4f} | "
                         f"{c['pixel_auroc_histogram_approximation']:.4f} | {b['iou']:.4f} | "
                         f"{c['iou']:.4f} | {c['precision']:.4f} | {c['recall']:.4f} |")
    for item in summary:
        if item['control']:
            c = item[args.candidate+'_control']
            lines.extend(['', f"Control {item['case']}: {c['candidate_regions']} candidate regions; "
                          f"{c['flagged_pixel_fraction']:.2%} of pixels flagged."])
        elif 'evaluation_status' in item:
            lines.extend(['', f"{item['case']}: {item['evaluation_status']}."])
    name='comparison.md' if args.candidate=='balanced' else 'comparison_contextual.md'
    (args.output/name).write_text('\n'.join(lines)+'\n', encoding='utf-8')


if __name__=='__main__': main()
