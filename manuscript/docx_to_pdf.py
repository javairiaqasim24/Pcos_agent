from pathlib import Path
from io import BytesIO
from docx import Document
from docx.document import Document as DType
from docx.table import Table as DTable
from docx.text.paragraph import Paragraph
from docx.oxml.ns import qn
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph as RP, Spacer, PageBreak, Image, Table, TableStyle, KeepTogether
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
import html, re

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'PCOS_evidence_grounded_uncertainty_aware_manuscript_final.docx'
OUT=ROOT/'PCOS_evidence_grounded_uncertainty_aware_manuscript_final.pdf'

def blocks(parent):
    for child in parent.element.body.iterchildren():
        if child.tag.endswith('}p'): yield Paragraph(child,parent)
        elif child.tag.endswith('}tbl'): yield DTable(child,parent)

def safe(s): return html.escape(s or '').replace('\n','<br/>')
def footer(canvas,doc):
    canvas.saveState();canvas.setFont('Helvetica',8);canvas.setFillColor(colors.HexColor('#555555'))
    canvas.drawCentredString(letter[0]/2,0.38*inch,f'PCOS evidence-grounded reasoning manuscript  |  {doc.page}');canvas.restoreState()

doc=Document(SRC); ss=getSampleStyleSheet()
styles={
 'Normal':ParagraphStyle('Body',parent=ss['BodyText'],fontName='Helvetica',fontSize=10.4,leading=14.6,spaceAfter=7,textColor=colors.black),
 'Title':ParagraphStyle('TitleX',parent=ss['Title'],fontName='Helvetica-Bold',fontSize=18,leading=22,alignment=TA_CENTER,spaceAfter=14,textColor=colors.black),
 'Heading 1':ParagraphStyle('H1',parent=ss['Heading1'],fontName='Helvetica-Bold',fontSize=14,leading=17,spaceBefore=11,spaceAfter=7,textColor=colors.black),
 'Heading 2':ParagraphStyle('H2',parent=ss['Heading2'],fontName='Helvetica-Bold',fontSize=11.5,leading=14,spaceBefore=8,spaceAfter=5,textColor=colors.black),
 'Heading 3':ParagraphStyle('H3',parent=ss['Heading3'],fontName='Helvetica-Bold',fontSize=10,leading=12,spaceBefore=6,spaceAfter=4,textColor=colors.black),
 'Caption':ParagraphStyle('Cap',parent=ss['BodyText'],fontName='Helvetica-Oblique',fontSize=8,leading=10,alignment=TA_CENTER,spaceAfter=8,textColor=colors.HexColor('#333333')),
}
story=[]; last_was_page=False
for b in blocks(doc):
    if isinstance(b,Paragraph):
        text=b.text.strip(); style=b.style.name if b.style else 'Normal'
        # Preserve explicit page-break-only paragraphs.
        br=b._p.xpath('.//w:br[@w:type="page"]')
        if br:
            story.append(PageBreak());last_was_page=True
            if not text: continue
        drawings=b._p.xpath('.//a:blip')
        for blip in drawings:
            rid=blip.get(qn('r:embed')); part=doc.part.related_parts.get(rid)
            if part:
                bio=BytesIO(part.blob); img=Image(bio);maxw=6.7*inch;maxh=7.2*inch;scale=min(maxw/img.imageWidth,maxh/img.imageHeight)
                img.drawWidth=img.imageWidth*scale;img.drawHeight=img.imageHeight*scale;img.hAlign='CENTER';story.append(img);story.append(Spacer(1,4))
        if text:
            st=styles.get(style,styles['Normal']);story.append(RP(safe(text),st));last_was_page=False
    else:
        data=[]
        for row in b.rows:data.append([RP(safe(c.text),ParagraphStyle('cell',parent=styles['Normal'],fontSize=7.3,leading=9)) for c in row.cells])
        if not data:continue
        n=len(data[0]);avail=6.8*inch
        # Narrative final column gets more space.
        widths=[avail/n]*n
        if n==3: widths=[0.75*inch,1.45*inch,4.6*inch]
        t=Table(data,colWidths=widths,repeatRows=1,hAlign='CENTER')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#1F4E78')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('GRID',(0,0),(-1,-1),0.35,colors.HexColor('#D9D9D9')),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)]+[('BACKGROUND',(0,r),(-1,r),colors.HexColor('#EDF3F8')) for r in range(2,len(data),2)]))
        story.append(t);story.append(Spacer(1,8));last_was_page=False

pdf=SimpleDocTemplate(str(OUT),pagesize=letter,rightMargin=.82*inch,leftMargin=.82*inch,topMargin=.68*inch,bottomMargin=.68*inch,title='Evidence-grounded uncertainty-aware clinical reasoning for polycystic ovary syndrome with deterministic criterion assessment and auditable guideline retrieval.',author='')
pdf.build(story,onFirstPage=footer,onLaterPages=footer)
print(OUT)
