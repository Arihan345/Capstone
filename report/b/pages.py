import subprocess,json,re,sys
sys.path.insert(0,'/tmp/rep/b')
n=int(re.search(r'Pages:\s+(\d+)',subprocess.run(['pdfinfo','out.pdf'],capture_output=True,text=True).stdout).group(1))
pg=[subprocess.run(['pdftotext','-f',str(i),'-l',str(i),'-layout','out.pdf','-'],capture_output=True,text=True).stdout for i in range(1,n+1)]
src=open('/tmp/rep/b/build.py').read()
import ast
ns={}
# pull TOC, FIGS, TABS definitions
for name in ('TOC','FIGS','TABS'):
    m=re.search(r'^%s=(\[.*?\])\s*$'%name,src,re.S|re.M)
    s=src.index(name+'=[');e=src.index('\n',src.index(']\n',s) ) 
exec(src[src.index('TOC=['):src.index('def toc')],ns)
exec(src[src.index('FIGS=['):src.index('def lof')],ns)
# body start: skip front matter pages (find page where '1.  INTRODUCTION' heading appears after TOC)
def norm(s): return re.sub(r'\s+',' ',s)
start=next(i for i,t in enumerate(pg) if 'INTRODUCTION' in t and i>3 and not re.search(r'INTRODUCTION\s+\d*\s*\n.*REQUIREMENT',t,re.S) and 'Project Overview' in t and '.....' not in t)
res={}
def find(key,frm=0):
    for i in range(frm,n):
        if '.....' in pg[i]: continue
        if norm(key) in norm(pg[i]): return i
    return None
for label,lvl,key in ns['TOC']:
    if label in('ABSTRACT','DECLARATION','ACKNOWLEDGEMENT','LIST OF FIGURES','LIST OF TABLES','LIST OF ABBREVIATIONS'):
        i=find(key,0); res[label]=i+1 if i is not None else ''; 
    else:
        i=find(norm(key),start); res[label]=i+1 if i is not None else ''
for a,b in ns['FIGS']:
    i=find(a+':',start) or find(a+' ',start) or find(a,start); res[a]=i+1 if i is not None else ''
for a,b in ns['TABS']:
    i=find(a+' '+b[:20],start); res[a]=i+1 if i is not None else ''
json.dump(res,open('/tmp/rep/b/pages.json','w'),indent=0); print(start,res)
