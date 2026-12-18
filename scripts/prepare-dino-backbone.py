"""Download the reviewed standard DINOv2-S/14 revision and weights, inbound only."""
import argparse
import json
import stat
import urllib.request
import zipfile
from pathlib import Path

from lettuce_ai.data import digest, write_json

REVISION = '2302b6bf46953431b969155307b9bed152754069'
ZIP_URL = f'https://codeload.github.com/facebookresearch/dinov2/zip/{REVISION}'
WEIGHT_URL = 'https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth'


def download(url, path):
    request = urllib.request.Request(url, headers={'User-Agent': 'local-lettuce-research'})
    with urllib.request.urlopen(request, timeout=120) as response, path.open('xb') as file:
        while block := response.read(1024*1024):
            file.write(block)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/'download-plan.json', {'revision': REVISION, 'code_url': ZIP_URL, 'weights_url': WEIGHT_URL,
               'model': 'standard dinov2_vits14, no registers', 'images_uploaded': False})
    archive = out/'source.zip'
    download(ZIP_URL, archive)
    destination = out/'vendor'
    destination.mkdir()
    with zipfile.ZipFile(archive) as bundle:
        if sum(info.file_size for info in bundle.infolist()) > 500*1024*1024:
            raise ValueError('unexpectedly large source archive')
        for info in bundle.infolist():
            target = (destination/info.filename).resolve()
            if not target.is_relative_to(destination) or stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError('unsafe archive member')
        bundle.extractall(destination)
    repo = destination/('dinov2-'+REVISION)
    license_text = (repo/'LICENSE').read_text(encoding='utf-8')
    card = (repo/'MODEL_CARD.md').read_text(encoding='utf-8')
    if 'Apache License' not in license_text or 'Apache License 2.0' not in card:
        raise ValueError('pinned license/model card mismatch')
    print(json.dumps({'phase': 'source_downloaded', 'revision': REVISION}), flush=True)
    weights = out/'dinov2_vits14_pretrain.pth'
    download(WEIGHT_URL, weights)
    files = sorted(p for p in repo.rglob('*') if p.is_file() and (p.suffix == '.py' or p.name in ('LICENSE', 'NOTICE', 'MODEL_CARD.md', 'README.md')))
    manifest = {'model': 'dinov2_vits14', 'revision': REVISION, 'repository_relative_path': str(repo.relative_to(out)),
                'weights_relative_path': weights.name, 'weights_sha256': digest(weights), 'source_zip_sha256': digest(archive),
                'code_and_notice_sha256': {p.relative_to(repo).as_posix(): digest(p) for p in files},
                'source_urls': {'code': ZIP_URL, 'weights': WEIGHT_URL}, 'stated_license': 'Apache-2.0',
                'scope': 'standard DINOv2 ViT-S/14 only', 'delivery_license_reviewed': False,
                'private_images_uploaded': False, 'third_party_code_executed_by_downloader': False}
    write_json(out/'artifact.json', manifest)
    print(json.dumps({'phase': 'complete', 'weights_bytes': weights.stat().st_size, 'weights_sha256': manifest['weights_sha256']}), flush=True)


if __name__ == '__main__':
    main()
