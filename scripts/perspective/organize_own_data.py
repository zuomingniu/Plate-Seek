"""Convert the local alpr_collection_kit photos (V001_01 ...) into the team layout (L001_c, L001_p1 ...).

Writes a private, Drive-shaped folder: <output>/Yuxin Xie/raw/L/*.png, labels_L.csv, capture_info.csv,
plus <output>/local_mapping.csv (old ID -> new file) and validation.json. Never modifies source photos or labels.

    python scripts/perspective/organize_own_data.py --source C:/path/to/alpr_collection_kit --output private/drive_ready_L
"""
import argparse
import csv
import json
import io
import sys
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageOps

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src'))
from alpr.own import parse_name, capture_info

def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def write_csv(path, records, fields):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(records)

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', type=Path, required=True, help='local alpr_collection_kit folder')
    parser.add_argument('--output', type=Path, required=True, help='new private output folder (outside Git)')
    args = parser.parse_args()
    ROOT, OUT = args.source, args.output
    PERSON = OUT / 'Yuxin Xie'
    if OUT.exists():
        raise RuntimeError('Output already exists; refusing to overwrite')
    annotations = rows(ROOT / 'annotations/corners.csv')
    texts = {}
    for r in rows(ROOT / 'private/plate_text.csv'):
        key = (r.get('vehicle_id') or r.get('vihicle_id') or '').strip()
        text = r['plate_text'].strip().upper().replace(' ', '').replace('-', '')
        if key and text:
            assert text and (key not in texts or texts[key] == text)
            texts[key] = text
    originals = {p.stem:p for p in (ROOT/'data/originals').rglob('*.jpg')}
    assert len(annotations) == len(originals) == 73
    assert {r['image_id'] for r in annotations} == set(originals)
    vehicles = sorted({s.split('_')[0] for s in originals})
    assert len(vehicles) == 16
    assert all(v+'_01' in originals and v in texts for v in vehicles)
    prepared = []
    counters = {}
    rotated = 0
    for r in sorted(annotations, key=lambda r:r['image_id']):
        old = r['image_id']; vehicle, shot = old.split('_')
        new_vehicle = 'L'+vehicle[1:]
        clean = shot == '01'
        if not clean:
            counters[vehicle] = counters.get(vehicle,0)+1
        stem = new_vehicle + ('_c' if clean else '_p'+str(counters[vehicle]))
        assert parse_name(stem)['vehicle'] == new_vehicle
        src = originals[old]
        with Image.open(src) as im:
            orientation = im.getexif().get(274,1)
            upright = ImageOps.exif_transpose(im).convert('RGB')
            pixels = np.array(upright)
        with Image.open(ROOT/r['canonical_relpath']) as im:
            canonical = np.array(ImageOps.exif_transpose(im).convert('RGB'))
        assert pixels.shape == canonical.shape
        # Replay the old annotation tool's EXIF normalization, including its
        # JPEG encoding, to verify that the coordinate frame is identical.
        if not np.array_equal(pixels, canonical):
            assert orientation != 1, 'Unexpected canonical change: '+old
            buffer=io.BytesIO()
            upright.save(buffer,format='JPEG',quality=95,optimize=True)
            buffer.seek(0)
            assert np.array_equal(np.array(Image.open(buffer)),canonical), 'Canonical mismatch: '+old
            rotated += 1
        h,w = pixels.shape[:2]
        assert (w,h) == (int(r['width_px']),int(r['height_px']))
        points = np.array([[float(r[p+'_x']),float(r[p+'_y'])] for p in ('tl','tr','br','bl')],np.float32)
        assert np.isfinite(points).all() and cv2.isContourConvex(points) and cv2.contourArea(points)>1
        lo=points.min(0); hi=points.max(0); size=hi-lo
        # Match prepare_own.py's default native-resolution, one-plate margin.
        x0,y0=np.maximum(np.floor(lo-size).astype(int),0)
        x1,y1=np.minimum(np.ceil(hi+size).astype(int),[w,h])
        crop=pixels[y0:y1,x0:x1].copy(); q=points-[x0,y0]
        assert (q>=0).all() and (q[:,0]<crop.shape[1]).all() and (q[:,1]<crop.shape[0]).all()
        label=dict(image_id='own_'+stem,path='own/raw/L/'+stem+'.png',plate_text=texts[vehicle],plate_id=new_vehicle,split='',source='own',artifact='clean' if clean else 'perspective',severity='',corners=' '.join(f'{v:.3f}' for v in q.ravel()))
        audit=dict(original_id=old,new_file=stem+'.png',crop_x0=int(x0),crop_y0=int(y0),crop_x1=int(x1),crop_y1=int(y1),reference=int(clean))
        info=dict(file=stem+'.png',**capture_info(src.read_bytes()))
        prepared.append((crop,label,audit,info))
    raw=PERSON/'raw/L'; raw.mkdir(parents=True)
    for crop,label,_,_ in prepared:
        # PNG stores the decoded original pixels losslessly, with no EXIF.
        path=raw/Path(label['path']).name
        Image.fromarray(crop).save(path,format='PNG')
        with Image.open(path) as im:
            assert not im.getexif() and np.array_equal(np.array(im),crop)
    write_csv(PERSON/'labels_L.csv',[p[1] for p in prepared],['image_id','path','plate_text','plate_id','split','source','artifact','severity','corners'])
    write_csv(raw/'capture_info.csv',[p[3] for p in prepared],['file','exposure_s','iso','f_number','camera'])
    write_csv(OUT/'local_mapping.csv',[p[2] for p in prepared],list(prepared[0][2]))
    summary=dict(images=73,vehicles=16,clean_references=16,perspective_images=57,exif_images=0,originals_modified=0,canonical_coordinate_frames_verified=73,exif_rotated_sources=rotated,format='lossless PNG',margin='one plate bounding-box width/height on each side, clipped to source bounds',split='blank; assigned by team prepare_own.py',severity='blank; no true angle inferred',output=str(PERSON))
    (OUT/'validation.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (PERSON/'README.txt').write_text('Private self-collected dataset: Yuxin Xie (L)\n73 native-resolution plate-context crops, 16 vehicles.\nOriginal Vxxx_01 -> Lxxx_c; remaining shots -> Lxxx_p1, p2, ... in source filename order.\nThe c label denotes the user-selected frontal reference, not a measured zero yaw or a guarantee of perfect image quality.\nImages are lossless PNG crops (one plate-size margin per side), not perspective rectified or resized. EXIF is absent. Existing TL/TR/BR/BL annotations are translated to crop coordinates.\nPNG is accepted by alpr.own.parse_name and prepare_own.py. Existing labels are provided; do not rerun the JPG-only annotate.py discovery step.\nCopy raw/L to data/own/raw/L and labels_L.csv to data/own/labels_L.csv. Paths in labels are relative to the repository data directory.\nSplit and severity are blank; no physical yaw is fabricated. Team split assignment may differ from earlier standalone experiments.\nShared Drive for the three team members only. Never upload photos or labels to GitHub. Mask at least 3 plate characters in presentations. Delete the shared dataset after the course per team policy.\nOriginal local photos have not been deleted.\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))

if __name__ == '__main__':
    main()
