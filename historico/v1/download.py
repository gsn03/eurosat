"""Read only RGB JPEG members at the start of the public Kaggle archive."""
import struct,zlib,urllib.request as u,zipfile
from pathlib import Path

url='https://www.kaggle.com/api/v1/datasets/download/apollo2506/eurosat-dataset'


def download():
    with u.urlopen(u.Request(url,headers={'Range':'bytes=0-115343359'}),timeout=90) as src, zipfile.ZipFile('rgb.partial','w') as dst:
        if src.status not in (200,206):
            raise ValueError(src.status)
        for i in range(27000):
            sig,ver,flags,method,tm,date,crc,csize,size,ln,le=struct.unpack('<4s5H3I2H',src.read(30))
            name=src.read(ln).decode()
            extra=src.read(le)
            if csize==0xffffffff:
                size,csize=struct.unpack_from('<QQ',extra,4)
            if sig!=b'PK\x03\x04' or flags&9 or method!=8 or not name.startswith('EuroSAT/') or not name.endswith('.jpg') or csize>1000000:
                raise ValueError('Unexpected Kaggle archive layout. Use the complete ZIP instead.')
            raw=zlib.decompress(src.read(csize),-15)
            if len(raw)!=size or zlib.crc32(raw)!=crc:
                raise ValueError('Corrupt file '+name)
            dst.writestr(name,raw)
            if (i+1)%3000==0:
                print(i+1,name,flush=True)
    if Path('rgb.zip').exists():
        raise FileExistsError('rgb.zip')
    Path('rgb.partial').rename('rgb.zip')


if __name__=='__main__':
    download()
