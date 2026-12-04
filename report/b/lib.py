import copy, re, docx
from docx.oxml.ns import qn, nsdecls
from docx.oxml import parse_xml
from docx.shared import Inches
from docx.text.paragraph import Paragraph
from xml.sax.saxutils import escape
W14='{http://schemas.microsoft.com/office/word/2010/wordml}'
def clean(el):
    for a in list(el.attrib):
        if a.startswith(W14) or a.endswith('rsidR') or a.endswith('rsidRDefault') or a.endswith('rsidP') or a.endswith('rsidRPr'): del el.attrib[a]
    for c in el.iter():
        for a in list(c.attrib):
            if a.startswith(W14) or a.split('}')[-1] in ('rsidR','rsidRDefault','rsidP','rsidRPr','rsidTr'): del c.attrib[a]
    return el
def strip_runs(p):
    for ch in list(p):
        if ch.tag!=qn('w:pPr'): p.remove(ch)
def run_xml(text,bold=False,italic=False,sz=None):
    rpr=''
    if bold: rpr+='<w:b/><w:bCs/>'
    if italic: rpr+='<w:i/><w:iCs/>'
    if sz: rpr+=f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>'
    rpr=f'<w:rPr>{rpr}</w:rPr>' if rpr else ''
    parts=text.split('\t'); out=''
    for i,t in enumerate(parts):
        if i>0: out+=f'<w:r>{rpr}<w:tab/></w:r>'
        if t: out+=f'<w:r>{rpr}<w:t xml:space="preserve">{escape(t)}</w:t></w:r>'
    return out
def runs_from(text,sz=None,bold=False,italic=False):
    # **bold** and _italic_ markers (only **)
    out=''; 
    for k,seg in enumerate(re.split(r'\*\*',text)):
        if seg=='' : continue
        out+=run_xml(seg,bold=(bold or k%2==1),italic=italic,sz=sz)
    return out
def add_runs(p,xml):
    frag=parse_xml(f'<w:p {nsdecls("w")}>{xml}</w:p>')
    for r in list(frag): p.append(r)
def mk(tmpl,text,sz=None,bold=False,italic=False,jc=None):
    p=clean(copy.deepcopy(tmpl)); strip_runs(p)
    if jc:
        ppr=p.find(qn('w:pPr')); j=ppr.find(qn('w:jc'))
        if j is None:
            j=parse_xml(f'<w:jc {nsdecls("w")} w:val="{jc}"/>'); ppr.append(j)
        else: j.set(qn('w:val'),jc)
    add_runs(p,runs_from(text,sz,bold,italic)); return p
def set_text(p,text):
    """replace text of paragraph, keeping drawings and first run's formatting"""
    runs=[r for r in p.findall(qn('w:r'))]
    first=None
    for r in runs:
        if r.find(qn('w:drawing')) is not None or r.find(qn('mc:AlternateContent') if False else qn('w:pict')) is not None: continue
        if first is None and (r.find(qn('w:t')) is not None or r.find(qn('w:tab')) is not None): first=r; continue
        if r.find(qn('w:t')) is not None or r.find(qn('w:tab')) is not None or r.find(qn('w:lastRenderedPageBreak')) is not None: p.remove(r)
    for ch in list(p):
        if ch.tag!=qn('w:pPr') and ch.tag!=qn('w:r'): 
            if ch.tag in (qn('w:hyperlink'),qn('w:proofErr'),qn('w:bookmarkStart'),qn('w:bookmarkEnd')): p.remove(ch)
    rpr=None
    if first is not None:
        rpr=first.find(qn('w:rPr')); rpr=copy.deepcopy(rpr) if rpr is not None else None; idx=list(p).index(first); p.remove(first)
    else: idx=len(p)
    frag=parse_xml(f'<w:p {nsdecls("w")}>{run_xml(text)}</w:p>')
    for k,r in enumerate(list(frag)):
        if rpr is not None: r.insert(0,copy.deepcopy(rpr))
        p.insert(idx+k,r)
def table(headers,rows,widths,sz=18,align=None,total=8642,boldfirst=False):
    ws=[int(total*w/sum(widths)) for w in widths]; ws[-1]+=total-sum(ws)
    align=align or ['left']*len(ws)
    def cell(t,w,hdr,al,bold=False):
        shd='<w:shd w:val="clear" w:color="auto" w:fill="D9D9D9"/>' if hdr else ''
        paras=''.join(f'<w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="264" w:lineRule="auto"/><w:jc w:val="{"left" if hdr else al}"/></w:pPr>{runs_from(x,sz,bold=(hdr or bold))}</w:p>' for x in str(t).split('\n'))
        return f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{shd}<w:tcMar><w:top w:w="50" w:type="dxa"/><w:left w:w="80" w:type="dxa"/><w:bottom w:w="50" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tcMar><w:vAlign w:val="center"/></w:tcPr>{paras}</w:tc>'
    x=f'<w:tbl {nsdecls("w")}><w:tblPr><w:tblW w:w="{total}" w:type="dxa"/><w:tblBorders>'+''.join(f'<w:{s} w:val="single" w:sz="4" w:space="0" w:color="000000"/>' for s in ('top','left','bottom','right','insideH','insideV'))+'</w:tblBorders><w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="10" w:type="dxa"/><w:right w:w="10" w:type="dxa"/></w:tblCellMar><w:tblLook w:val="0000"/></w:tblPr><w:tblGrid>'+''.join(f'<w:gridCol w:w="{w}"/>' for w in ws)+'</w:tblGrid>'
    x+='<w:tr><w:trPr><w:cantSplit/><w:tblHeader/></w:trPr>'+''.join(cell(h,w,True,'left') for h,w in zip(headers,ws))+'</w:tr>'
    for r in rows: x+='<w:tr><w:trPr><w:cantSplit/></w:trPr>'+''.join(cell(c,w,False,a,bold=(boldfirst and i==0)) for i,(c,w,a) in enumerate(zip(r,ws,align)))+'</w:tr>'
    return parse_xml(x+'</w:tbl>')
