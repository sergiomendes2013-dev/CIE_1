"""Restore losslessly compressed CSV files from small parts and verify original bytes."""
from pathlib import Path
import gzip,hashlib,json,io,shutil
ROOT=Path(__file__).resolve().parent
for item in json.loads((ROOT/'compressed_data.json').read_text()):
    target=ROOT/item['restored']
    if not target.exists():
        compressed=b''.join((ROOT/name).read_bytes() for name in item['parts'])
        temporary=target.with_suffix(target.suffix+'.tmp')
        with gzip.GzipFile(fileobj=io.BytesIO(compressed),mode='rb') as inp,temporary.open('wb') as out:
            shutil.copyfileobj(inp,out)
        assert hashlib.sha256(temporary.read_bytes()).hexdigest()==item['sha256'],target
        temporary.rename(target)
    assert hashlib.sha256(target.read_bytes()).hexdigest()==item['sha256'],target
    print('Verified',item['restored'])
print('All replication CSV files are ready; the original scientific bytes are unchanged.')
