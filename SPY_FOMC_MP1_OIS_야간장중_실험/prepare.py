"""Join each trading day to the Statements 30-minute market surprises and original adjusted daily bars."""
import argparse
import csv
from datetime import date, timedelta
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile

NS={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}

def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def signals(path):
    with ZipFile(path) as z:
        book=ET.fromstring(z.read('xl/workbook.xml'))
        sheets=book.findall('s:sheets/s:sheet',NS)
        assert sheets[1].get('name')=='Statements'
        ss=[]
        if 'xl/sharedStrings.xml' in z.namelist():
            ss=[''.join(t.text or '' for t in r.findall('.//s:t',NS)) for r in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        table=[]
        for row in ET.fromstring(z.read('xl/worksheets/sheet2.xml')).findall('s:sheetData/s:row',NS):
            r={}
            for c in row.findall('s:c',NS):
                v=c.findtext('s:v',None,NS)
                if v is None:v=''.join(t.text or '' for t in c.findall('.//s:t',NS))
                if c.get('t')=='s':v=ss[int(v)]
                if v:r[re.match('[A-Z]+',c.get('r')).group()]=v
            table.append(r)
    cols={v:k for k,v in table[0].items()};out={}
    for r in table[1:]:
        d=r.get(cols['Date'],'')
        try:d=(date(1899,12,30)+timedelta(days=int(float(d)))).isoformat()
        except ValueError:d=d[:10]
        if not d:continue
        try:mp,ois=(100*float(r[cols[k]]) for k in ('MP1','OIS1Y'))
        except (KeyError,ValueError):continue
        if math.isfinite(mp) and math.isfinite(ois):
            out.setdefault(d,[]).append((mp,ois))
    return out

def main():
    ap=argparse.ArgumentParser()
    for k in ('complete','enriched','usmpd','bars','output'):ap.add_argument(k,type=Path)
    a=ap.parse_args()
    src=rows(a.complete);rich=rows(a.enriched)
    datecol,pricecol,_,flagcol=list(src[0])[:4]
    bars=json.loads(a.bars.read_bytes())['bars']['SPY']
    bydate={r['t'][:10]:r for r in bars};assert len(bydate)==len(bars)
    quotes=signals(a.usmpd);out=[]
    assert len(src)==len(rich)==len(bydate)
    for r,m in zip(src,rich):
        d=r[datecol];b=bydate[d]; assert m[datecol]==d and abs(float(r[pricecol])-b['c'])<1e-8 and b['o']>0
        flag=int(r[flagcol])
        if flag:
            values=quotes[d];assert len(values)==1
            mp,ois=values[0]
            assert abs(mp-100*float(m['fomc_ffr_mp1_pp']))<1e-8
        else:
            mp,ois='',''
        out.append(dict(date=d,adjusted_open=b['o'],adjusted_close=b['c'],regular_fomc=flag,mp1_bp=mp,ois1y_bp=ois))
    assert sum(r['regular_fomc'] for r in out)==85
    with a.output.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    print('Matched',len(out),'bar closes and',85,'statement windows.')
    for k in ('mp1_bp','ois1y_bp'):
        vals=[r[k] for r in out if r['regular_fomc']]
        print(k,min(vals),max(vals))
if __name__=='__main__':main()
