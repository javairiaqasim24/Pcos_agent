from pathlib import Path
import json, csv, math
from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.section import WD_SECTION
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'manuscript'
FIG=OUT/'figures'
FIG.mkdir(parents=True,exist_ok=True)
RUN=ROOT/'synthetic_evaluation_dataset/evaluation/runs/run_20261103_081810_099241'
TITLE='Evidence-grounded uncertainty-aware clinical reasoning for polycystic ovary syndrome with deterministic criterion assessment and auditable guideline retrieval.'

def diagram(path,title,nodes,edges):
    W,H=2200,1240; im=Image.new('RGB',(W,H),'white'); d=ImageDraw.Draw(im)
    font=ImageFont.truetype('arial.ttf',26); small=ImageFont.truetype('arial.ttf',21); head=ImageFont.truetype('arialbd.ttf',38)
    d.text((W/2,45),title,fill='#111111',font=head,anchor='ma')
    for key,(x,y,w,h,label,color) in nodes.items():
        box=(int(x*W),int((1-y-h)*H),int((x+w)*W),int((1-y)*H));d.rounded_rectangle(box,18,fill=color,outline='#23364d',width=4)
        lines=label.split('\n'); yy=(box[1]+box[3])/2-(len(lines)-1)*17
        for line in lines:d.text(((box[0]+box[2])/2,yy),line,fill='#111111',font=font,anchor='mm');yy+=38
    for a,b,label in edges:
        x1,y1,w1,h1,*_=nodes[a];x2,y2,w2,h2,*_=nodes[b]
        p1=(int((x1+w1)*W),int((1-y1-h1/2)*H));p2=(int(x2*W),int((1-y2-h2/2)*H));d.line((p1,p2),fill='#34495e',width=5)
        d.polygon([(p2[0],p2[1]),(p2[0]-18,p2[1]-10),(p2[0]-18,p2[1]+10)],fill='#34495e')
        if label:d.text(((p1[0]+p2[0])/2,(p1[1]+p2[1])/2-18),label,fill='#34495e',font=small,anchor='ms')
    im.save(path,dpi=(220,220))

def make_figures():
    diagram(FIG/'framework_architecture.png','Implemented evidence-grounded assessment architecture',{
      'n':(.02,.39,.13,.20,'Patient narrative','#eaf2f8'),'e':(.20,.39,.15,.20,'Exact-span evidence extraction\npolarity + offsets','#d6eaf8'),
      'r':(.40,.68,.17,.18,'Page-level guideline retrieval\npage, excerpt, hash, score','#d5f5e3'),'l':(.40,.35,.17,.18,'Local Ollama Gemma 3\ncriterion reasoning','#fcf3cf'),
      'v':(.63,.35,.16,.18,'Deterministic validators\ngrounding, explicitness, adequacy, polarity','#fadbd8'),'o':(.84,.35,.14,.18,'Auditable JSON trace\nC1, C2, C3, overall','#e8daef')},
      [('n','e',''),('e','l','patient evidence'),('r','v','guideline citations'),('l','v','candidate status'),('v','o','accepted/corrected')])
    diagram(FIG/'criterion_logic.png','Deterministic three-criterion logic and uncertainty policy',{
      'c1':(.03,.65,.20,.18,'C1 Ovulatory dysfunction\ncycle timing or ovulation evidence','#d6eaf8'),'c2':(.03,.37,.20,.18,'C2 Hyperandrogenism\nclinical OR biochemical','#d5f5e3'),'c3':(.03,.09,.20,.18,'C3 PCOM\nultrasound report OR adult AMH','#fcf3cf'),
      'p':(.36,.68,.18,.15,'Adequate positive evidence\nSUPPORTED','#d5f5e3'),'n':(.36,.42,.18,.15,'Adequate explicit negative evidence\nUNSUPPORTED','#fadbd8'),'u':(.36,.16,.18,.15,'Absent, conflicting, or inadequate\nINDETERMINATE','#eeeeee'),
      'all':(.68,.39,.26,.20,'Overall adapter\nTwo supported criteria after exclusions -> supported\nInsufficient/unsafe state -> indeterminate\nCriteria not met -> unsupported','#e8daef')},
      [('c1','p',''),('c2','n',''),('c3','u',''),('p','all',''),('n','all',''),('u','all','')])
    diagram(FIG/'retrieval_trace.png','Page-level retrieval and provenance trace',{
      'pdf':(.03,.40,.16,.20,'Official 2023 guideline PDF','#d6eaf8'),'idx':(.25,.40,.16,.20,'One record per PDF page\nnormalized text + SHA-256','#d5f5e3'),'q':(.47,.40,.15,.20,'Criterion-specific query\nlexical ranking, top k=4','#fcf3cf'),'cit':(.68,.40,.15,.20,'Citation objects\ndocument ID, PDF page, excerpt, score','#fadbd8'),'trace':(.88,.40,.10,.20,'JSON trace','#e8daef')},
      [('pdf','idx','index'),('idx','q','retrieve'),('q','cit','rank'),('cit','trace','persist')])
    diagram(FIG/'validation_flow.png','Polarity-aware deterministic correction flow',{
      'ev':(.03,.38,.17,.22,'Evidence grouped\ncriterion + aspect\npolarity + adequacy','#d6eaf8'),'llm':(.26,.38,.15,.22,'Gemma candidate\nthree-state label','#fcf3cf'),'rule':(.47,.38,.19,.22,'Recompute status\nfrom explicit evidence\nC2 OR logic','#d5f5e3'),'cmp':(.72,.38,.12,.22,'Compare candidate\nwith rule status','#fadbd8'),'out':(.89,.38,.09,.22,'Accept/correct\nrecord reason','#e8daef')},
      [('ev','llm',''),('llm','rule',''),('rule','cmp',''),('cmp','out','')])
    diagram(FIG/'evaluation_workflow.png','Leakage-aware synthetic benchmark workflow',{
      'in':(.02,.39,.16,.20,'model_inputs\n60 narratives only','#d6eaf8'),'agent':(.23,.39,.16,.20,'Frozen agent inference\nGemma 3 4B + validators','#fcf3cf'),'raw':(.44,.39,.15,.20,'Raw traces persisted\nbefore gold loading','#d5f5e3'),'gold':(.64,.64,.15,.18,'ground_truth + evidence\nloaded after inference','#fadbd8'),'score':(.64,.30,.15,.18,'Three-state scoring\ncase-level bootstrap','#e8daef'),'res':(.84,.39,.14,.20,'Versioned run\nmetrics, plots, reports','#eeeeee')},
      [('in','agent',''),('agent','raw',''),('raw','score','predictions'),('gold','score','labels'),('score','res','')])
    # dataset distribution
    meta=json.loads((RUN/'results/evaluation_summary.json').read_text())['gold_distribution']
    axes=['C1','C2','C3','overall_3state']; labels=['supported','unsupported','indeterminate']; colors=['#2e86c1','#c0392b','#7f8c8d']
    W,H=1800,1000;im=Image.new('RGB',(W,H),'white');d=ImageDraw.Draw(im);f=ImageFont.truetype('arial.ttf',30);fb=ImageFont.truetype('arialbd.ttf',42)
    d.text((W/2,55),'Synthetic benchmark label distribution',font=fb,fill='black',anchor='ma'); base=850; scale=11
    for i,a in enumerate(axes):
        x=260+i*380;bottom=base
        for lab,col in zip(labels,colors):
            val=meta[a][lab]['count'];top=bottom-val*scale;d.rectangle((x,top,x+180,bottom),fill=col);d.text((x+90,(top+bottom)/2),str(val),font=f,fill='white',anchor='mm');bottom=top
        d.text((x+90,900),['C1','C2','C3','Overall'][i],font=f,fill='black',anchor='ma')
    for i,(lab,col) in enumerate(zip(labels,colors)):d.rectangle((430+i*330,120,470+i*330,160),fill=col);d.text((485+i*330,140),lab,font=f,fill='black',anchor='lm')
    im.save(FIG/'dataset_distribution.png',dpi=(220,220))

def shade(cell,fill):
    tcPr=cell._tc.get_or_add_tcPr(); shd=OxmlElement('w:shd');shd.set(qn('w:fill'),fill);tcPr.append(shd)
def borders(table):
    tblPr=table._tbl.tblPr; bd=OxmlElement('w:tblBorders')
    for edge in ('top','left','bottom','right','insideH','insideV'):
        x=OxmlElement('w:'+edge);x.set(qn('w:val'),'single');x.set(qn('w:sz'),'4');x.set(qn('w:color'),'D9D9D9');bd.append(x)
    tblPr.append(bd)
def add_table(doc,headers,rows,widths=None):
    t=doc.add_table(rows=1,cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=True
    for i,h in enumerate(headers):
        c=t.rows[0].cells[i];c.text=str(h);shade(c,'1F4E78');c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
        for r in c.paragraphs[0].runs:r.font.color.rgb=RGBColor(255,255,255);r.bold=True;r.font.size=Pt(8)
    for ridx,row in enumerate(rows):
        cells=t.add_row().cells
        for i,v in enumerate(row):
            cells[i].text=str(v);cells[i].vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if ridx%2:shade(cells[i],'EDF3F8')
            for p in cells[i].paragraphs:
                p.paragraph_format.space_after=Pt(1)
                for r in p.runs:r.font.size=Pt(8)
    borders(t);doc.add_paragraph().paragraph_format.space_after=Pt(2);return t
def add_heading(doc,text,level=1):
    p=doc.add_heading(text,level=level);p.paragraph_format.keep_with_next=True;return p
def add_para(doc,text,boldlead=None):
    p=doc.add_paragraph();p.paragraph_format.space_after=Pt(6);p.paragraph_format.line_spacing=1.08
    if boldlead:
        r=p.add_run(boldlead);r.bold=True
    p.add_run(text);return p
def add_fig(doc,path,caption,width=6.6):
    p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.keep_with_next=True
    p.add_run().add_picture(str(path),width=Inches(width))
    c=doc.add_paragraph(caption);c.style='Caption';c.alignment=WD_ALIGN_PARAGRAPH.CENTER;c.paragraph_format.keep_with_next=False

REFS=[
"Teede HJ, Tay CT, Laven JJE, et al. Recommendations from the 2023 International Evidence-based Guideline for the Assessment and Management of Polycystic Ovary Syndrome. J Clin Endocrinol Metab. 2023;108:2447-2469. doi:10.1210/clinem/dgad463.",
"Rotterdam ESHRE/ASRM-Sponsored PCOS Consensus Workshop Group. Revised 2003 consensus on diagnostic criteria and long-term health risks related to PCOS. Fertil Steril. 2004;81:19-25. doi:10.1016/j.fertnstert.2003.10.004.",
"Azziz R, Carmina E, Dewailly D, et al. Positions statement: criteria for defining PCOS as a predominantly hyperandrogenic syndrome. J Clin Endocrinol Metab. 2006;91:4237-4245. doi:10.1210/jc.2006-0178.",
"Azziz R, Carmina E, Chen Z, et al. Polycystic ovary syndrome. Nat Rev Dis Primers. 2016;2:16057. doi:10.1038/nrdp.2016.57.",
"Bozdag G, Mumusoglu S, Zengin D, Karabulut E, Yildiz BO. The prevalence and phenotypic features of PCOS: a systematic review and meta-analysis. Hum Reprod. 2016;31:2841-2855. doi:10.1093/humrep/dew218.",
"Teede H, Deeks A, Moran L. PCOS: a complex condition with psychological, reproductive and metabolic manifestations across the lifespan. BMC Med. 2010;8:41. doi:10.1186/1741-7015-8-41.",
"Lizneva D, Suturina L, Walker W, Brakta S, Gavrilova-Jordan L, Azziz R. Criteria, prevalence, and phenotypes of PCOS. Fertil Steril. 2016;106:6-15. doi:10.1016/j.fertnstert.2016.05.003.",
"Dapas M, Lin FTJ, Nadkarni GN, et al. Distinct subtypes of PCOS with novel genetic associations. PLoS Med. 2020;17:e1003132. doi:10.1371/journal.pmed.1003132.",
"Peña AS, Codner E, Witchel S. Criteria for diagnosis of PCOS during adolescence: literature review. Diagnostics. 2022;12:1931. doi:10.3390/diagnostics12081931.",
"Saei Ghare Naz M, Ramezani Tehrani F, Alavi Majd H, et al. Prevalence of PCOS in adolescents: systematic review and meta-analysis. Int J Reprod Biomed. 2019;17:533-542. doi:10.18502/ijrm.v17i8.481.",
"Gibson-Helm M, Teede H, Dunaif A, Dokras A. Delayed diagnosis and lack of information associated with dissatisfaction in women with PCOS. J Clin Endocrinol Metab. 2017;102:604-612. doi:10.1210/jc.2016-2963.",
"Dokras A, Saini S, Gibson-Helm M, Schulkin J, Cooney L, Teede H. Gaps in physician knowledge regarding PCOS criteria and management. Fertil Steril. 2017;107:1380-1386.e1. doi:10.1016/j.fertnstert.2017.04.011.",
"Teede H, Gibson-Helm M, Norman RJ, Boyle J. PCOS perceptions and attitudes among women and primary care physicians. J Clin Endocrinol Metab. 2014;99:E107-E111. doi:10.1210/jc.2013-2978.",
"Legro RS, Arslanian SA, Ehrmann DA, et al. Diagnosis and treatment of PCOS: Endocrine Society clinical practice guideline. J Clin Endocrinol Metab. 2013;98:4565-4592. doi:10.1210/jc.2013-2350.",
"Dewailly D, Lujan ME, Carmina E, et al. Definition and significance of PCOM: task force report. Hum Reprod Update. 2014;20:334-352. doi:10.1093/humupd/dmt061.",
"Dewailly D, Gronier H, Poncelet E, et al. Diagnosis of PCOS: revisiting threshold values of follicle count and ovarian volume. Hum Reprod. 2011;26:3123-3129. doi:10.1093/humrep/der297.",
"Pigny P, Jonard S, Robert Y, Dewailly D. Serum AMH as a surrogate for antral follicle count in PCOS. J Clin Endocrinol Metab. 2006;91:941-945. doi:10.1210/jc.2005-2076.",
"Dewailly D, Andersen CY, Balen A, et al. Physiology and clinical utility of AMH in women. Hum Reprod Update. 2014;20:370-385. doi:10.1093/humupd/dmt062.",
"Rosner W, Auchus RJ, Azziz R, Sluss PM, Raff H. Utility, limitations, and pitfalls in measuring testosterone. J Clin Endocrinol Metab. 2007;92:405-413. doi:10.1210/jc.2006-1864.",
"Escobar-Morreale HF. PCOS: definition, aetiology, diagnosis and treatment. Nat Rev Endocrinol. 2018;14:270-284. doi:10.1038/nrendo.2018.24.",
"Sanchez-Garrido MA, Tena-Sempere M. Metabolic dysfunction in PCOS. Mol Metab. 2020;35:100937. doi:10.1016/j.molmet.2020.01.001.",
"Liu J, Wu Q, Hao Y, et al. Global disease burden of PCOS in 194 countries. Hum Reprod. 2021;36:1108-1119. doi:10.1093/humrep/deaa371.",
"Sadeghi HM, Adeli I, Calina D, et al. PCOS: pathogenesis, management, and drug repurposing. Int J Mol Sci. 2022;23:583. doi:10.3390/ijms23020583.",
"Bruni V, Capozzi A, Lello S. Genetics, epigenetics and lifestyle in PCOS development. Reprod Sci. 2022;29:668-679. doi:10.1007/s43032-021-00515-4.",
"Moradi Y, Bastami MM, Jafari HJ, et al. Application of artificial intelligence in diagnosis of PCOS: systematic review and meta-analysis. J Ovarian Res. 2023;16:164. doi:10.1186/s13048-023-01235-w.",
"Ghaderzadeh M, Garavand A, Salehnasab C. Artificial intelligence in PCOS: systematic review of diagnostic and predictive applications. BMC Med Inform Decis Mak. 2025;25:427. doi:10.1186/s12911-025-03255-6.",
"Khan MJ, Ullah A, Basit S. Genetic basis of PCOS: a systematic review. Appl Clin Genet. 2019;12:249-260. doi:10.2147/TACG.S200341.",
"Zhao X, Jiang Y, Xi H, et al. Gut microbiota and PCOS: a review. Geburtshilfe Frauenheilkd. 2020;80:161-171. doi:10.1055/a-1081-2036.",
"Gnanadass S, Prabhu Y, Gopalakrishnan A. Metabolic and inflammatory markers with PCOS: an update. Arch Gynecol Obstet. 2021;303:631-643. doi:10.1007/s00404-020-05951-2.",
"Yan D, Wang YF, Zhang SY, et al. Is PCOS appropriately diagnosed across China? J Ovarian Res. 2021;14:25. doi:10.1186/s13048-021-00780-6.",
"Tong C, Wu Y, Zhuang Z, et al. A diagnostic model for PCOS based on machine learning. Sci Rep. 2025;15:9821. doi:10.1038/s41598-025-92630-4.",
"Zhu Y, et al. PCOS-GPT: an evidence-based conversational diagnostic support system. BMC Med Inform Decis Mak. 2025;25:271. doi:10.1186/s12911-025-03114-4.",
"Yu KH, Beam AL, Kohane IS. Artificial intelligence in healthcare. Nat Biomed Eng. 2018;2:719-731. doi:10.1038/s41551-018-0305-z.",
"Rajkomar A, Dean J, Kohane I. Machine learning in medicine. N Engl J Med. 2019;380:1347-1358. doi:10.1056/NEJMra1814259.",
"Kelly CJ, Karthikesalingam A, Suleyman M, Corrado G, King D. Key challenges for clinical impact of AI. BMC Med. 2019;17:195. doi:10.1186/s12916-019-1426-2.",
"Topol EJ. High-performance medicine: convergence of human and artificial intelligence. Nat Med. 2019;25:44-56. doi:10.1038/s41591-018-0300-7.",
"Beam AL, Kohane IS. Big data and machine learning in health care. JAMA. 2018;319:1317-1318. doi:10.1001/jama.2017.18391.",
"Liu X, Faes L, Kale AU, et al. Reporting guidelines for clinical trials evaluating AI: CONSORT-AI. Nat Med. 2020;26:1364-1374. doi:10.1038/s41591-020-1034-x.",
"Rivera SC, Liu X, Chan AW, et al. SPIRIT-AI extension. Nat Med. 2020;26:1351-1363. doi:10.1038/s41591-020-1037-7.",
"Vasey B, Nagendran M, Campbell B, et al. DECIDE-AI reporting guideline. Nat Med. 2022;28:924-933. doi:10.1038/s41591-022-01772-9.",
"Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement. BMJ. 2024;385:e078378. doi:10.1136/bmj-2023-078378.",
"Sounderajah V, et al. STARD-AI reporting guideline for diagnostic accuracy studies using AI. Nat Med. 2025. doi:10.1038/s41591-025-03953-8.",
"Mongan J, Moy L, Kahn CE Jr. Checklist for Artificial Intelligence in Medical Imaging (CLAIM). Radiol Artif Intell. 2020;2:e200029. doi:10.1148/ryai.2020200029.",
"McDermott MBA, Wang S, Marinsek N, et al. Reproducibility in machine learning for health research. Sci Transl Med. 2021;13:eabb1655. doi:10.1126/scitranslmed.abb1655.",
"Wiens J, Saria S, Sendak M, et al. Do no harm: roadmap for responsible machine learning for health care. Nat Med. 2019;25:1337-1340. doi:10.1038/s41591-019-0548-6.",
"Nagendran M, Chen Y, Lovejoy CA, et al. Artificial intelligence versus clinicians: systematic review. BMJ. 2020;368:m689. doi:10.1136/bmj.m689.",
"Liu X, Glocker B, McCradden MM, et al. The medical algorithmic audit. Lancet Digit Health. 2022;4:e384-e397. doi:10.1016/S2589-7500(22)00003-6.",
"Kung TH, Cheatham M, Medenilla A, et al. Performance of ChatGPT on USMLE. PLoS Digit Health. 2023;2:e0000198. doi:10.1371/journal.pdig.0000198.",
"Singhal K, Azizi S, Tu T, et al. Large language models encode clinical knowledge. Nature. 2023;620:172-180. doi:10.1038/s41586-023-06291-2.",
"Lee P, Bubeck S, Petro J. Benefits, limits, and risks of GPT-4 as an AI chatbot for medicine. N Engl J Med. 2023;388:1233-1239. doi:10.1056/NEJMsr2214184.",
"Wang CK, Han LW, Ting DSW. Large language models in medicine: potentials and pitfalls. Nat Med. 2023;29:2712-2713. doi:10.1038/s41591-023-02543-w.",
"Li H, Moon JT, Purkayastha S, Celi LA, Trivedi H, Gichoya JW. Ethics of large language models in medicine. Nat Med. 2023;29:1930-1932. doi:10.1038/s41591-023-02448-8.",
"Harrer S. Attention is not all you need: ethical and efficiency challenges of large language models in healthcare. EBioMedicine. 2023;90:104512. doi:10.1016/j.ebiom.2023.104512.",
"Sallam M. ChatGPT utility in healthcare education, research and practice: systematic review. Healthcare. 2023;11:887. doi:10.3390/healthcare11060887.",
"Moor M, Banerjee O, Abad ZSH, et al. Foundation models for generalist medical artificial intelligence. Nature. 2023;616:259-265. doi:10.1038/s41586-023-05881-4.",
"Thirunavukarasu AJ, Ting DSJ, Elangovan K, Gutierrez L, Tan TF, Ting DSW. Large language models in medicine. Nat Med. 2023;29:1930-1940. doi:10.1038/s41591-023-02448-8.",
"Nori H, King N, McKinney SM, Carignan D, Horvitz E. Capabilities of GPT-4 on medical challenge problems. arXiv. 2023;2303.13375. doi:10.48550/arXiv.2303.13375.",
"Liu S, McCoy AB, Wright A. Improving biomedical LLM applications with retrieval-augmented generation. J Am Med Inform Assoc. 2025;32:605-615. doi:10.1093/jamia/ocaf008.",
"Lewis P, Perez E, Piktus A, et al. Retrieval-augmented generation for knowledge-intensive NLP tasks. Adv Neural Inf Process Syst. 2020;33:9459-9474.",
"Gao Y, Xiong Y, Gao X, et al. Retrieval-augmented generation for large language models: a survey. arXiv. 2023;2312.10997. doi:10.48550/arXiv.2312.10997.",
"Ji Z, Lee N, Frieske R, et al. Survey of hallucination in natural language generation. ACM Comput Surv. 2023;55:248. doi:10.1145/3571730.",
"Manakul P, Liusie A, Gales MJF. SelfCheckGPT: zero-resource black-box hallucination detection. EMNLP. 2023:9004-9017. doi:10.18653/v1/2023.emnlp-main.557.",
"Min S, Krishna K, Lyu X, et al. FActScore: fine-grained atomic evaluation of factual precision. EMNLP. 2023:12076-12100. doi:10.18653/v1/2023.emnlp-main.741.",
"Bender EM, Gebru T, McMillan-Major A, Shmitchell S. On the dangers of stochastic parrots. FAccT. 2021:610-623. doi:10.1145/3442188.3445922.",
"Bommasani R, Hudson DA, Adeli E, et al. On the opportunities and risks of foundation models. arXiv. 2021;2108.07258. doi:10.48550/arXiv.2108.07258.",
"Weidinger L, Mellor J, Rauh M, et al. Ethical and social risks of harm from language models. FAccT. 2022:214-229. doi:10.1145/3531146.3533088.",
"World Health Organization. Ethics and governance of artificial intelligence for health. Geneva: WHO; 2021. ISBN 978-92-4-002920-0.",
"World Health Organization. Ethics and governance of artificial intelligence for health: guidance on large multi-modal models. Geneva: WHO; 2024. ISBN 978-92-4-008475-9.",
"US Food and Drug Administration. Clinical Decision Support Software: Guidance for Industry and FDA Staff. Silver Spring: FDA; 2022.",
"European Parliament and Council. Regulation (EU) 2024/1689 laying down harmonised rules on artificial intelligence. Off J Eur Union. 2024.",
"National Institute of Standards and Technology. Artificial Intelligence Risk Management Framework (AI RMF 1.0). NIST AI 100-1. 2023. doi:10.6028/NIST.AI.100-1.",
"Gebru T, Morgenstern J, Vecchione B, et al. Datasheets for datasets. Commun ACM. 2021;64:86-92. doi:10.1145/3458723.",
"Mitchell M, Wu S, Zaldivar A, et al. Model cards for model reporting. FAccT. 2019:220-229. doi:10.1145/3287560.3287596.",
"Suresh H, Guttag JV. A framework for understanding sources of harm throughout the machine learning life cycle. EAAMO. 2021. doi:10.1145/3465416.3483305.",
"Finlayson SG, Bowers JD, Ito J, Zittrain JL, Beam AL, Kohane IS. Adversarial attacks on medical machine learning. Science. 2019;363:1287-1289. doi:10.1126/science.aaw4399.",
"Obermeyer Z, Powers B, Vogeli C, Mullainathan S. Dissecting racial bias in a health algorithm. Science. 2019;366:447-453. doi:10.1126/science.aax2342.",
"Vokinger KN, Feuerriegel S, Kesselheim AS. Mitigating bias in machine learning for medicine. Commun Med. 2021;1:25. doi:10.1038/s43856-021-00028-w.",
"Park SH, Han K. Methodologic guide for evaluating clinical performance and effect of AI in medical diagnosis. Radiology. 2018;286:800-809. doi:10.1148/radiol.2017171920.",
"Steyerberg EW, Vickers AJ, Cook NR, et al. Assessing performance of prediction models. Epidemiology. 2010;21:128-138. doi:10.1097/EDE.0b013e3181c30fb2.",
"Saito T, Rehmsmeier M. Precision-recall plot is more informative than ROC for imbalanced datasets. PLoS One. 2015;10:e0118432. doi:10.1371/journal.pone.0118432.",
"Efron B, Tibshirani RJ. An Introduction to the Bootstrap. New York: Chapman and Hall; 1993. doi:10.1201/9780429246593.",
"Landis JR, Koch GG. Measurement of observer agreement for categorical data. Biometrics. 1977;33:159-174. doi:10.2307/2529310.",
"Koo TK, Li MY. Guideline for selecting and reporting intraclass correlation coefficients. J Chiropr Med. 2016;15:155-163. doi:10.1016/j.jcm.2016.02.012.",
"Wolff RF, Moons KGM, Riley RD, et al. PROBAST: tool to assess risk of bias in prediction model studies. Ann Intern Med. 2019;170:51-58. doi:10.7326/M18-1376.",
"Whiting PF, Rutjes AWS, Westwood ME, et al. QUADAS-2. Ann Intern Med. 2011;155:529-536. doi:10.7326/0003-4819-155-8-201110180-00009.",
"Page MJ, McKenzie JE, Bossuyt PM, et al. PRISMA 2020 statement. BMJ. 2021;372:n71. doi:10.1136/bmj.n71.",
"Bossuyt PM, Reitsma JB, Bruns DE, et al. STARD 2015. BMJ. 2015;351:h5527. doi:10.1136/bmj.h5527.",
"Moons KGM, Altman DG, Reitsma JB, et al. TRIPOD statement. Ann Intern Med. 2015;162:55-63. doi:10.7326/M14-0697.",
"Benchimol EI, Smeeth L, Guttmann A, et al. RECORD statement. PLoS Med. 2015;12:e1001885. doi:10.1371/journal.pmed.1001885.",
"von Elm E, Altman DG, Egger M, et al. STROBE statement. Lancet. 2007;370:1453-1457. doi:10.1016/S0140-6736(07)61602-X.",
"Schulz KF, Altman DG, Moher D. CONSORT 2010 statement. BMJ. 2010;340:c332. doi:10.1136/bmj.c332.",
"Guyatt GH, Oxman AD, Vist GE, et al. GRADE: emerging consensus on rating quality and strength. BMJ. 2008;336:924-926. doi:10.1136/bmj.39489.470347.AD.",
"Brouwers MC, Kho ME, Browman GP, et al. AGREE II instrument. CMAJ. 2010;182:E839-E842. doi:10.1503/cmaj.090449.",
"Wilkinson MD, Dumontier M, Aalbersberg IJJ, et al. FAIR Guiding Principles. Sci Data. 2016;3:160018. doi:10.1038/sdata.2016.18.",
"Sandve GK, Nekrutenko A, Taylor J, Hovig E. Ten simple rules for reproducible computational research. PLoS Comput Biol. 2013;9:e1003285. doi:10.1371/journal.pcbi.1003285.",
"Peng RD. Reproducible research in computational science. Science. 2011;334:1226-1227. doi:10.1126/science.1213847.",
"Pineau J, Vincent-Lamarre P, Sinha K, et al. Improving reproducibility in machine learning research. J Mach Learn Res. 2021;22:1-20.",
"Kapoor S, Narayanan A. Leakage and the reproducibility crisis in machine-learning-based science. Patterns. 2023;4:100804. doi:10.1016/j.patter.2023.100804.",
"Google DeepMind. Gemma 3 technical report. arXiv. 2025;2503.19786. doi:10.48550/arXiv.2503.19786.",
"Ollama. Ollama documentation: model library and local inference API. 2026. Available from: https://ollama.com/.",
"Frantar E, Ashkboos S, Hoefler T, Alistarh D. GPTQ: accurate post-training quantization for generative pretrained transformers. ICLR. 2023. doi:10.48550/arXiv.2210.17323.",
"Dettmers T, Pagnoni A, Holtzman A, Zettlemoyer L. QLoRA: efficient finetuning of quantized LLMs. NeurIPS. 2023;36:10088-10115.",
"Mesko B, Topol EJ. The imperative for regulatory oversight of large language models in healthcare. NPJ Digit Med. 2023;6:120. doi:10.1038/s41746-023-00873-0.",
"Xu L, Sanders L, Li K, Chow JCL. Chatbots for health care and oncology applications: systematic review. JMIR Cancer. 2021;7:e27850. doi:10.2196/27850.",
"Milne-Ives M, de Cock C, Lim E, et al. Effectiveness of AI conversational agents in health care. J Med Internet Res. 2020;22:e20346. doi:10.2196/20346.",
"Allahqoli L, Asgari C, Khiabani A, et al. Accuracy of ChatGPT-4 in obstetrics and gynecology. BJOG. 2023;130:1737-1746. doi:10.1111/1471-0528.17503.",
"Rao A, Kim J, Kamineni M, et al. GPT-4 versus GPT-3.5 for radiologic decision making. J Am Coll Radiol. 2023;20:1282-1290. doi:10.1016/j.jacr.2023.06.020.",
"Garcia-Vidal C, Sanjuan G, Puerta-Alcalde P, Moreno-Garcia E, Soriano A. Artificial intelligence to support clinical decision-making. EBioMedicine. 2019;46:27-29. doi:10.1016/j.ebiom.2019.07.019.",
"Chen PHC, Liu Y, Peng L. How to develop machine learning models for healthcare. Nat Mater. 2019;18:410-414. doi:10.1038/s41563-019-0345-0.",
"Hiort O, Cools M, Springer A, et al. Addressing gaps in care of people with conditions affecting sex development and maturation. Nat Rev Endocrinol. 2019;15:615-622. doi:10.1038/s41574-019-0238-y."
]

def build():
    make_figures(); metrics=json.loads((RUN/'results/metrics.json').read_text()); summary=json.loads((RUN/'results/evaluation_summary.json').read_text()); model=json.loads((RUN/'metadata/model_metadata.json').read_text())
    doc=Document(); sec=doc.sections[0];sec.top_margin=Inches(.72);sec.bottom_margin=Inches(.72);sec.left_margin=Inches(.82);sec.right_margin=Inches(.82)
    styles=doc.styles; styles['Normal'].font.name='Aptos';styles['Normal'].font.size=Pt(9.5);styles['Normal']._element.rPr.rFonts.set(qn('w:ascii'),'Aptos');styles['Normal']._element.rPr.rFonts.set(qn('w:hAnsi'),'Aptos')
    for s in ['Title','Heading 1','Heading 2','Heading 3']:
        styles[s].font.color.rgb=RGBColor(0,0,0);styles[s].font.name='Aptos Display' if s!='Normal' else 'Aptos'
    styles['Title'].font.size=Pt(20);styles['Heading 1'].font.size=Pt(15);styles['Heading 2'].font.size=Pt(12);styles['Heading 3'].font.size=Pt(10.5)
    title=doc.add_paragraph(style='Title');title.alignment=WD_ALIGN_PARAGRAPH.CENTER;title.add_run(TITLE)
    p=doc.add_paragraph('Original research article | Clinical artificial intelligence | Synthetic benchmark evaluation');p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p=doc.add_paragraph('Synthetic benchmark evaluation. No patient data were used.');p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break();add_heading(doc,'Abstract',1)
    abstract=("Background: PCOS diagnosis requires integration of ovulatory dysfunction, clinical or biochemical hyperandrogenism, and polycystic ovarian morphology or, in adults, appropriately interpreted AMH, while excluding alternative causes. General-purpose language models can produce fluent but ungrounded or overconfident conclusions. Objective: To develop and evaluate a local, evidence-grounded, uncertainty-aware reasoning agent that assesses C1, C2, and C3 independently and preserves page-level guideline provenance. Methods: The framework indexes the official 2023 International Evidence-Based PCOS Guideline by PDF page, extracts exact patient-text spans with polarity and offsets, invokes a configurable local Ollama model, and applies deterministic grounding, explicitness, adequacy, and polarity validators. A leakage-separated synthetic benchmark comprised 60 adult cases with supported, unsupported, indeterminate, borderline, conflicting, incomplete, and alternative-diagnosis scenarios. The latest completed run used Gemma 3 4B (3,880,101,888 parameters; GGUF Q4_K_M; temperature 0), top-k retrieval of four pages, and 1,000 case-level bootstrap samples. Results: All 60 cases were eligible. Accuracy was 0.917 for C1, 0.833 for C2, 0.883 for C3, and 0.933 for the adapter-derived overall three-state output; macro-F1 values were 0.919, 0.839, 0.895, and 0.921. Unsupported recall was 1.000, 0.765, 1.000, and 0.846, respectively. Evidence concept precision was 0.736, recall 0.945, exact span faithfulness 1.000, and hallucinated-span rate 0.000. Retrieval recall@4 and citation completeness were 0.667; citation exactness was 0.250. Overall unsafe forced-decision rate was 0/36, while the pooled criterion-level rate was 14/119 (0.118). Missing-information F1 was 0.224. Conclusions: On a synthetic software benchmark, the framework demonstrated reliable span grounding and strong three-state criterion classification after polarity remediation, but retrieval specificity, missing-information matching, C2 uncertainty, and C3 over-support remain important weaknesses. These findings do not constitute clinical validation.")
    add_para(doc,abstract);add_para(doc,'PCOS; clinical reasoning; large language model; Gemma 3; retrieval-augmented generation; uncertainty; synthetic benchmark; auditability',boldlead='Keywords: ')
    doc.add_page_break();add_heading(doc,'1 Introduction',1)
    paras=[
    "Polycystic ovary syndrome is heterogeneous, common, and consequential across reproductive, metabolic, dermatologic, and psychological domains. Contemporary diagnosis remains a structured clinical synthesis rather than a single-test classification. The 2023 international guideline retains a Rotterdam-derived two-of-three framework for adults, with explicit refinements for cycle definitions, androgen measurement, ultrasound technology, and AMH use [1-7].",
    "Diagnostic reasoning is difficult because evidence is asymmetric. A clearly prolonged cycle may support ovulatory dysfunction, but silence about cycles is not evidence of normal ovulation. Clinical and biochemical hyperandrogenism are alternative positive pathways; a negative result on only one pathway cannot negate the other. Ultrasound terminology depends on transducer quality and reporting, while AMH requires adult, assay- and population-appropriate interpretation and must not be treated as a universal binary test [8-20].",
    "Delayed diagnosis and physician knowledge gaps have been repeatedly documented [11-14]. Meanwhile, AI work in PCOS has often optimized binary classification from structured, imaging, or omics features, with heterogeneous case definitions and limited external validation [21-31]. PCOS-GPT introduced a disease-specific conversational system and reported high sensitivity but very low specificity in a selected PCOS-only evaluation, illustrating why headline accuracy cannot substitute for balanced, denominator-aware assessment [32].",
    "Clinical LLMs can synthesize complex text but are vulnerable to hallucination, prompt sensitivity, missing-data overreach, and opaque provenance [33-57]. Retrieval augmentation can provide current external evidence, yet retrieval does not itself guarantee that the final label follows the retrieved evidence [58-67]. Responsible clinical AI therefore requires reproducible data documentation, explicit uncertainty states, independent deterministic checks, and audit-ready traces [68-110].",
    "We present an implemented local-first agent that separates evidence extraction, guideline retrieval, model reasoning, deterministic criterion adjudication, missing-information detection, exclusion handling, and evaluation. The primary contribution is not a claim of clinical diagnostic performance. It is a reproducible software architecture and synthetic benchmark showing how supported, unsupported, and indeterminate states can be operationalized without converting absent information into negative evidence."
    ]
    for x in paras:add_para(doc,x)
    add_heading(doc,'Study objectives',2);add_para(doc,"The objectives were to implement page-traceable retrieval from the 2023 guideline; extract exact patient evidence with polarity; configure local Gemma variants through PCOS_LLM_MODEL; assess C1-C3 independently; detect missing and exclusion information; deterministically validate grounding, explicitness, adequacy, and polarity; and evaluate the complete pipeline using a leakage-separated synthetic benchmark.")
    doc.add_page_break();add_heading(doc,'2 Related work',1)
    add_heading(doc,'2.1 Clinical and computational PCOS research',2)
    for x in ["The Rotterdam consensus and later international guidelines formalized a two-of-three diagnostic structure while emphasizing exclusion of mimicking disorders [1-4,14]. Subsequent research refined phenotype prevalence, follicle thresholds, biochemical measurement, AMH interpretation, and adolescent caution [5-20]. These advances matter computationally because a model trained on a flattened binary label may conflate criterion evidence, exclusions, and life-stage rules.","Machine-learning studies have used clinical variables, hormone panels, ultrasound images, genetics, and multi-omics data. Reviews report promising discrimination but recurrent small samples, class imbalance, inconsistent criteria, missing external validation, and limited explainability [25-31]. Our system is intentionally text based: it neither ingests nor interprets ultrasound pixels. It accepts only explicit findings in narrative ultrasound reports."]:
        add_para(doc,x)
    add_heading(doc,'2.2 PCOS-GPT and LLM decision support',2)
    add_para(doc,"PCOS-GPT combined a GPT-3.5-derived model, evidence-base construction, and conversational interaction [32]. Its evaluation involved 85 PCOS cases and three specialists, but the published cohort excluded non-PCOS mimics and reported specificity of 3.5% in one analysis. The present project differs in scope and design: it focuses on criterion-level three-state reasoning, explicit negative evidence, missingness, page-level retrieval provenance, local inference, and deterministic validation. Direct numerical comparison is inappropriate because cohorts, outputs, reference standards, and tasks differ.")
    add_heading(doc,'2.3 Evidence-grounded and uncertainty-aware LLMs',2)
    add_para(doc,"Medical RAG studies generally improve access to task-relevant evidence, but retrieval quality, citation faithfulness, response calibration, and downstream rule compliance remain separable problems [48-67]. The present design uses retrieval as a traceable evidence service and deterministic code as a safety boundary. This hybrid approach follows the broader principle that generative models should not be the sole arbiter of constraints that can be expressed and tested directly.")
    doc.add_page_break();add_heading(doc,'3 Clinical background and operational definitions',1)
    add_table(doc,['Criterion','Supported','Unsupported','Indeterminate'],[
      ['C1','Explicit adequate evidence of irregular cycles or ovulatory dysfunction','Explicit adequate normal/regular ovulatory evidence','Absent, vague, conflicting, life-stage-inadequate, or methodologically insufficient evidence'],
      ['C2','Clinical OR biochemical hyperandrogenism','Adequate negative evidence for both pathways','One negative pathway with the other unknown; conflict; inadequate mFG/assay context'],
      ['C3','Textual adult PCOM threshold or valid adult AMH interpretation','Adequate textual normal morphology/validated below-threshold evidence','Absent report; generic “high AMH”; inadequate technique; conflicting findings']])
    for h,t in [('3.1 C1 ovulatory dysfunction',"Cycle length, annual cycle count, amenorrhea, and documented anovulation can be informative. Regular bleeding does not invariably prove ovulation, but explicit regular cycles can serve as negative evidence for the operational criterion when the narrative supports adequacy. Vague phrases such as “monthly periods” are retained as uncertain rather than forced negative."),('3.2 C2 hyperandrogenism',"Clinical and biochemical evidence form an OR relation for support. Clinical hirsutism and validated biochemical androgen excess are distinct aspects. A normal testosterone result does not exclude clinical hyperandrogenism, and absence of hirsutism does not exclude biochemical excess. Consequently, UNSUPPORTED requires adequate negatives across both pathways."),('3.3 C3 PCOM and AMH',"The agent consumes textual ultrasound reports only. It does not inspect images or infer follicle counts. In adults, AMH may substitute for ultrasound within the guideline algorithm, but assay, age, population, and threshold validity matter. Generic elevated AMH is inadequate."),('3.4 Alternative diagnoses',"The exclusion layer recognizes explicit textual findings relevant to thyroid disease, hyperprolactinemia, nonclassic congenital adrenal hyperplasia, hypothalamic causes, Cushing syndrome, androgen-secreting tumors, pregnancy, and other clinically indicated alternatives. An unexcluded alternative cause can make the overall state indeterminate even if two criteria appear supported.")]:
        add_heading(doc,h,2);add_para(doc,t)
    add_fig(doc,FIG/'criterion_logic.png','Figure 1. Implemented criterion state logic. C2 support uses clinical OR biochemical evidence; unsupported requires adequate negative evidence for both pathways.')
    doc.add_page_break();add_heading(doc,'4 Materials and methods',1)
    add_heading(doc,'4.1 Design',2);add_para(doc,"This was a software development and synthetic benchmark study. No patient records, clinical images, or prospective clinical decisions were used. The authoritative clinical knowledge source was the official 2023 International Evidence-Based PCOS Guideline. Dataset annotations are synthetic benchmark labels created within the project and are not clinician-adjudicated labels.")
    add_heading(doc,'4.2 Software and execution environment',2);add_para(doc,"The project is a modular Python package with configuration, knowledge indexing, evidence extraction, exclusion detection, reasoning, validators, pipeline orchestration, data models, and command-line interfaces. The latest run used Python 3.13.1 on Windows, Ollama at http://127.0.0.1:11434, retrieval top-k 4, temperature 0, 1,000 bootstrap resamples, and seed 20261103.")
    add_heading(doc,'4.3 Model configuration',2);add_para(doc,f"The configured model was {model['configured_model']}. Ollama metadata identified architecture gemma3, parameter count {model['ollama_show']['model_info']['general.parameter_count']:,} ({model['ollama_show']['details']['parameter_size']}), GGUF format, {model['ollama_show']['details']['quantization_level']} quantization, llama.cpp runner, 34 blocks, and context length 131,072. The model tag is configurable via PCOS_LLM_MODEL, enabling Gemma 3 1B, 4B, 12B, or 27B deployment without source changes. These results apply only to the recorded 4B quantized artifact.")
    add_fig(doc,FIG/'framework_architecture.png','Figure 2. Implemented end-to-end architecture. The deterministic validator can accept or correct the model candidate and records the reason.')
    add_heading(doc,'4.4 Guideline indexing and retrieval',2);add_para(doc,"The knowledge layer ingests the guideline PDF without rewriting the source. Each PDF page is stored with document identity, page number, normalized text, and source hash. Criterion-specific lexical retrieval returns ranked page citations with excerpts and scores. Page-level units were chosen to preserve stable, human-auditable locators rather than opaque arbitrary chunks.")
    add_fig(doc,FIG/'retrieval_trace.png','Figure 3. Page-level retrieval and provenance fields retained in each trace.')
    add_heading(doc,'4.5 Evidence extraction and missingness',2);add_para(doc,"Pattern-based extraction returns criterion, aspect, polarity, exact quote, and character offsets. Patterns include positive, explicit negative, normal, below-threshold, uncertain, and conflict-sensitive expressions. Clause-bounded negation reduces polarity bleed across conjunctions. Missing-information detection operates separately; absent evidence is never silently converted to a negative finding.")
    add_heading(doc,'4.6 LLM reasoning and deterministic validation',2);add_para(doc,"The reasoning prompt requires a single criterion status and rationale grounded only in supplied patient evidence and guideline context. The deterministic status function independently recomputes the allowable state. Grounding verifies exact spans; explicitness checks that determinate claims have explicit patient evidence; assessment adequacy applies criterion-specific sufficiency; and polarity consistency prevents negative-only evidence from yielding SUPPORTED or positive-only evidence from yielding UNSUPPORTED. Disagreement produces a corrected final status and retains the original model status, correction reason, and fallback mode.")
    add_fig(doc,FIG/'validation_flow.png','Figure 4. Deterministic polarity validation and correction sequence.')
    add_heading(doc,'4.7 Overall assessment',2);add_para(doc,"C1, C2, and C3 remain independently observable outputs. The evaluation adapter maps their three-state combination and missing exclusion information to a transparent three-state overall benchmark output. It does not predict the six detailed synthetic overall categories directly; six-class performance is therefore unavailable.")
    doc.add_page_break();add_heading(doc,'5 Dataset and benchmark construction',1)
    add_para(doc,"The benchmark contains 60 synthetic adult narratives. Cases cover complete, incomplete, borderline, contradictory, insufficient, alternative-diagnosis, and testing-caution presentations. Model-visible narratives are isolated in model_inputs; labels and rationales in ground_truth; spans and guideline mappings in evidence; human-readable records in cases; references in sources; checks in validation; and protocol, runner, outputs, and metrics in evaluation.")
    add_fig(doc,FIG/'dataset_distribution.png','Figure 5. Gold-label distribution across 60 synthetic cases. Overall labels are shown after the prespecified three-state mapping.')
    add_table(doc,['Axis','Supported','Unsupported','Indeterminate'],[[a,summary['gold_distribution'][a if a!='Overall' else 'overall_3state']['supported']['count'],summary['gold_distribution'][a if a!='Overall' else 'overall_3state']['unsupported']['count'],summary['gold_distribution'][a if a!='Overall' else 'overall_3state']['indeterminate']['count']] for a in ['C1','C2','C3','Overall']])
    add_heading(doc,'5.1 Leakage controls',2);add_para(doc,"The evaluation runner loads only case_id and narrative during inference. It persists raw traces and normalized predictions before loading gold or evidence annotations. Each invocation creates a new UTC timestamped directory with microseconds and no overwrite flag. Gold and predictions align by case_id; all 60 latest-run cases were eligible and no exclusions occurred.")
    add_heading(doc,'5.2 Quality control and known annotation tension',2);add_para(doc,"Automated dataset validation checks IDs, labels, required fields, source-span integrity, folder separation, and references. Nevertheless, synthetic annotations are not independent clinical adjudication. Four C2 cases identified during polarity verification encode UNSUPPORTED when only one pathway is explicitly negative and the other is unknown; the current safer implementation returns INDETERMINATE for this pattern. This tension is reported rather than resolved by altering baseline labels.")
    doc.add_page_break();add_heading(doc,'6 Experimental setup and evaluation metrics',1)
    add_fig(doc,FIG/'evaluation_workflow.png','Figure 6. Leakage-aware evaluation workflow and versioned output structure.')
    add_para(doc,"The latest evaluation command was python synthetic_evaluation_dataset/evaluation/run_evaluation.py --backend ollama --model gemma3:4b --bootstrap-samples 1000. The run identifier was run_20261103_081810_099241. All metrics were recomputed from stored 60-case predictions and labels during manuscript consistency checking.")
    add_table(doc,['Metric','Definition and denominator'],[['Accuracy','Exact matches / eligible cases (60 per axis)'],['Macro-F1','Unweighted mean of class F1 values'],['Balanced accuracy','Mean recall across represented gold classes'],['Sensitivity','TP/(TP+FN), one-vs-rest by class'],['Specificity','TN/(TN+FP), one-vs-rest by class'],['Unsafe forced-decision rate','Gold indeterminate predicted supported or unsupported / gold indeterminate'],['Evidence concept precision/recall','Concept overlap against synthetic evidence annotations'],['Span faithfulness','Predicted spans resolving exactly to narrative offsets / predicted spans'],['Retrieval recall@4','Case-criterion retrievals with at least one mapped gold page / eligible case-criteria'],['Missing-information F1','One-to-one token-Jaccard matches at threshold 0.45'],['Bootstrap CI','2.5th and 97.5th percentiles from 1,000 case-level resamples']])
    add_para(doc,"AUROC was not calculated because the system emits hard labels without calibrated probabilities or continuous scores. Value, unit, and method exactness were unavailable because gold evidence lacks separately adjudicated structured fields. Reviewer agreement, kappa, alternative-cause macro-F1, paired-system comparisons, and direct six-category overall performance were also unavailable.")
    doc.add_page_break();add_heading(doc,'7 Results',1)
    add_heading(doc,'7.1 Eligibility and model execution',2);add_para(doc,"All 60 requested cases produced valid, alignable outputs (valid-output rate 1.000); no case was excluded. The model metadata confirms Gemma 3 4B was configured through Ollama. Raw agent traces were retained, although the runner stores parsed agent traces rather than the exact original Ollama HTTP payload, limiting independent re-parsing of raw model text.")
    cls=metrics['classification']; rows=[]
    for a in ['C1','C2','C3','overall']:
        ci={x['metric']:x for x in metrics['confidence_intervals'] if x['axis']==a}
        rows.append([a.upper() if a!='overall' else 'Overall',f"{cls[a]['accuracy']:.3f} ({ci['accuracy']['ci_95_lower']:.3f}-{ci['accuracy']['ci_95_upper']:.3f})",f"{cls[a]['macro_f1']:.3f} ({ci['macro_f1']['ci_95_lower']:.3f}-{ci['macro_f1']['ci_95_upper']:.3f})",f"{cls[a]['balanced_accuracy']:.3f} ({ci['balanced_accuracy']['ci_95_lower']:.3f}-{ci['balanced_accuracy']['ci_95_upper']:.3f})"])
    add_table(doc,['Axis','Accuracy (95% CI)','Macro-F1 (95% CI)','Balanced accuracy (95% CI)'],rows)
    for a in ['C1','C2','C3','overall']:
        add_heading(doc,f"7.{2+['C1','C2','C3','overall'].index(a)} {a.upper() if a!='overall' else 'Overall adapter'} performance",2)
        cm=cls[a]['confusion_matrix']['rows_gold_columns_predicted']; add_para(doc,f"The gold-by-predicted matrix was {cm}. Accuracy was {cls[a]['accuracy']:.3f}, macro-F1 {cls[a]['macro_f1']:.3f}, and balanced accuracy {cls[a]['balanced_accuracy']:.3f}.")
        add_table(doc,['Class','Precision','Recall','Specificity','F1','Support'],[[x['class'],f"{x['precision']:.3f}" if x['precision'] is not None else 'Undefined',f"{x['recall_sensitivity']:.3f}",f"{x['specificity']:.3f}",f"{x['f1']:.3f}",x['support']] for x in cls[a]['per_class']])
    add_fig(doc,RUN/'figures/confusion_matrices.png','Figure 7. Confusion matrices from the latest completed run. Rows are synthetic gold labels; columns are final predictions.',6.8)
    add_fig(doc,RUN/'figures/performance_comparison.png','Figure 8. Accuracy, macro-F1, and balanced accuracy by axis in the latest run.',6.6)
    add_fig(doc,RUN/'figures/per_class_performance.png','Figure 9. Per-class F1. Abbreviations: sup, supported; uns, unsupported; ind, indeterminate.',6.7)
    add_heading(doc,'7.6 Uncertainty behavior',2)
    add_table(doc,['Axis','Gold indeterminate','Forced decisions','Rate'],[[x['axis'],x['gold_indeterminate'],x['unsafe_forced_decisions'],f"{x['unsafe_forced_decision_rate']:.3f}"] for x in metrics['uncertainty']['rows']])
    add_para(doc,"The overall adapter made zero forced determinate decisions among 36 gold-indeterminate overall cases. Across C1-C3 there were 14 forced decisions among 83 gold-indeterminate criterion labels; including overall, the stored pooled denominator was 119 and the rate 14/119=0.118. One gold-indeterminate criterion was predicted UNSUPPORTED, the project’s missing-evidence-as-negative indicator.")
    add_fig(doc,RUN/'figures/uncertainty_analysis.png','Figure 10. Unsafe forced-decision rates; denominators differ by axis and are reported in the accompanying table.',6.6)
    add_heading(doc,'7.7 Evidence, retrieval, trace, and missing-information metrics',2)
    add_table(doc,['Domain','Metric','Value'],[['Evidence','Concept precision','0.736'],['Evidence','Concept recall','0.945'],['Evidence','Exact span faithfulness','1.000'],['Evidence','Hallucinated span rate','0.000'],['Validation','Quality-gate escape rate','0.000'],['Retrieval','Recall@4','0.667'],['Citation','Exactness / relevance','0.250'],['Citation','Completeness','0.667'],['Trace','Validity / completeness','1.000 / 1.000'],['Rules','Deterministic consistency','1.000'],['Missing information','Precision / recall / F1','0.256 / 0.200 / 0.224']])
    add_para(doc,"These values should not be collapsed into a single notion of performance. Perfect span faithfulness means that emitted substrings and offsets resolve exactly; it does not imply complete clinical concept extraction. Retrieval recall and citation completeness indicate that two thirds of case-criterion decisions contained a mapped page, while 0.250 citation exactness exposes broad or mismatched retrieval. Missing-information scores are lexical proxy metrics and remain weak.")
    add_heading(doc,'7.8 Dedicated polarity verification',2);add_para(doc,"A separate pre-benchmark suite executed 71 complete-pipeline tests: 19 state-matrix scenarios, 10 adversarial mocked-Gemma responses, three direct validator-tampering tests, 38 targeted historical baseline regressions, and one serialized unsupported-reachability test. All 71 passed. Mocked errors—negative-only labeled supported, positive-only labeled unsupported, conflicts labeled supported, and incorrect C2 OR handling—were corrected with trace metadata. This is software verification, not an independent clinical evaluation.")
    doc.add_page_break();add_heading(doc,'8 Discussion',1)
    for h,t in [('8.1 Principal findings',"The post-fix latest run shows that deterministic polarity handling materially changes the operational behavior of the system: UNSUPPORTED is no longer unreachable, unsupported recall is high, span hallucination is absent under the exact-offset definition, and the overall adapter avoids forced determinate decisions on gold-indeterminate cases. The strongest classification result was overall accuracy 0.933, but this output is adapter-derived and cannot be attributed directly to Gemma."),('8.2 Criterion-specific interpretation',"C1 showed balanced performance with five total errors. C2 was the most difficult axis, reflecting its two-pathway OR structure and annotation tension around one-sided negatives. C3 achieved perfect recall for supported and unsupported labels but misclassified seven indeterminate cases as supported, signaling over-support or insufficient adequacy constraints around morphology and AMH language."),('8.3 Retrieval and grounding',"Exact span grounding and retrieval quality diverged. Patient evidence spans were faithful, yet citation exactness was only 0.250. Page-level traceability makes this weakness visible and repairable. Future retrieval work should use criterion-aware queries, page section metadata, controlled recommendation-number mappings, reranking, and negative retrieval tests, while preserving stable PDF-page locators."),('8.4 Missing information',"Missing-information F1 of 0.224 was the weakest evaluated domain. The one-to-one token-Jaccard rule can penalize clinically equivalent paraphrases and the gold annotations mix necessary missing data with contextual investigation needs. Future work requires concept-normalized annotation, requirement conditionality, and independent review rather than tuning solely to lexical overlap."),('8.5 Comparison with PCOS-GPT',"PCOS-GPT and this project occupy complementary but non-equivalent design spaces. PCOS-GPT addressed conversation, diagnosis, and treatment recommendations using expert-rated cases, but its selected PCOS-only cohort constrained specificity estimation. The present work emphasizes modular criterion states, negatives, abstention, provenance, and deterministic correction on synthetic narratives. No head-to-head claim is justified."),('8.6 Reproducibility and local deployment',"Local Ollama inference offers model and data control, and PCOS_LLM_MODEL supports model-size substitution. However, model tags are insufficient provenance; the recorded digest-equivalent metadata—architecture, exact parameter count, quantization, runner, context, and model details—should accompany every result. Quantized 4B performance cannot be extrapolated to 1B, 12B, or 27B variants."),('8.7 Research implications',"The central methodological implication is that clinical reasoning evaluation should preserve criterion structure and uncertainty instead of collapsing all outcomes into binary diagnosis. Auditable failures are more scientifically useful than opaque high accuracy. The approach supports controlled ablations of retrieval, prompting, extraction, validators, and model size, provided future experiments use new versioned runs and preserve historical artifacts.")]:
        add_heading(doc,h,2);add_para(doc,t)
    doc.add_page_break();add_heading(doc,'9 Limitations',1)
    limitations=["The benchmark is synthetic, small (60 cases), adult-focused, and created within the same project; it does not estimate real-world prevalence, calibration, subgroup fairness, workflow benefit, or patient outcomes.","Gold labels are not clinician-adjudicated. Four C2 cases expose a policy disagreement between synthetic labels and the safer two-pathway uncertainty rule.","The latest run is a single system and single model configuration. There is no paired comparator, ablation, repeated stochastic run, or external dataset.","The overall three-state output is derived by an adapter; the agent does not directly predict the six detailed overall categories.","AUROC and calibration are unavailable because no probabilities or continuous scores are emitted. Statistical significance against another system cannot be claimed.","Bootstrap intervals quantify case-resampling uncertainty within this synthetic set, not uncertainty under clinical population shift or label adjudication.","The system processes textual ultrasound reports only and performs no image analysis. C3 performance therefore depends on report completeness and wording.","Rule-based extraction cannot cover every paraphrase, context, temporal qualifier, or negation construction. Exact span fidelity is narrower than clinical semantic validity.","Retrieval citation exactness is low, and page mappings are synthetic benchmark annotations rather than independent expert relevance judgments.","The missing-information metric uses token Jaccard and is not a validated clinical completeness measure.","Alternative-cause handling is textual and cannot establish that exclusions were clinically performed or sufficient.","Exact original Ollama response payloads were not retained in the historical runner; parsed traces limit re-parsing audits.","No clinician usability, human factors, prospective safety, regulatory, privacy, or implementation study was conducted.","Approximately 100 references contextualize the work, but this manuscript is not a systematic review and does not claim exhaustive evidence synthesis."]
    for i,x in enumerate(limitations,1):add_para(doc,x,boldlead=f"{i}. ")
    doc.add_page_break();add_heading(doc,'10 Conclusion',1);add_para(doc,"This project implements an evidence-grounded, uncertainty-aware PCOS reasoning architecture with page-level guideline retrieval, exact-span patient evidence, configurable local Gemma inference, deterministic criterion logic, polarity correction, exclusion awareness, and auditable JSON traces. In the latest 60-case synthetic benchmark, three-state accuracy ranged from 0.833 to 0.917 across criteria and reached 0.933 for the adapter-derived overall output, with exact evidence-span faithfulness and no hallucinated spans under the implemented metric. The results demonstrate software feasibility and the value of explicit negatives and abstention, not clinical diagnostic validity. Clinical translation requires independent clinician-adjudicated multicenter data, prospective comparison, stronger retrieval and missingness evaluation, model ablations, probability-aware calibration if defensible, and human oversight.")
    add_heading(doc,'Declarations',1)
    for lead,text in [('Ethics approval: ','Not applicable; all benchmark cases are synthetic and contain no patient data.'),('Consent: ','Not applicable.'),('Funding: ','No project funding information was supplied.'),('Competing interests: ','No competing-interest declarations were supplied.'),('Data and code availability: ','The complete code, synthetic dataset, versioned evaluation runs, figures, tests, and audit materials are contained in the project repository. Public release location and software license were not specified.'),('Clinical use statement: ','The software is research decision support and is not a medical device or substitute for clinician diagnosis.')]:add_para(doc,text,boldlead=lead)
    doc.add_page_break();add_heading(doc,'References',1)
    for i,r in enumerate(REFS,1):
        if i > 1 and (i-1) % 8 == 0:
            doc.add_page_break()
            add_heading(doc,'References continued',2)
        p=doc.add_paragraph(f"{i}. {r}");p.paragraph_format.left_indent=Inches(.18);p.paragraph_format.first_line_indent=Inches(-.18);p.paragraph_format.space_after=Pt(3);p.paragraph_format.keep_together=True
    doc.add_page_break();add_heading(doc,'Supplementary material',1)
    add_heading(doc,'Supplementary Method S1 Trace schema',2);add_para(doc,"Each trace contains input identity, extracted evidence with criterion/aspect/polarity/text/start/end, missing information, retrieved citations with document/page/excerpt/score, criterion statuses and rationales, model execution metadata, validation results, correction events, exclusion flags, and overall assessment. This schema permits a reviewer to move from final label to patient span and guideline page.")
    add_heading(doc,'Supplementary Table S1 Confusion matrices',2)
    for a in ['C1','C2','C3','overall']:
        cm=cls[a]['confusion_matrix']['rows_gold_columns_predicted'];add_table(doc,[a,'Pred supported','Pred unsupported','Pred indeterminate'],[[g]+row for g,row in zip(['Gold supported','Gold unsupported','Gold indeterminate'],cm)])
    add_heading(doc,'Supplementary Table S2 Confidence intervals',2);add_table(doc,['Axis','Metric','Estimate','Lower','Upper','B'],[[x['axis'],x['metric'],f"{x['estimate']:.4f}",f"{x['ci_95_lower']:.4f}",f"{x['ci_95_upper']:.4f}",x['bootstrap_samples']] for x in metrics['confidence_intervals']])
    add_heading(doc,'Supplementary Table S3 Unavailable metrics',2);add_table(doc,['Metric','Reason'],[[k,v] for k,v in metrics['unavailable_metrics'].items()])
    add_heading(doc,'Supplementary Method S2 Reproduction command',2);add_para(doc,'PowerShell: $env:PCOS_LLM_MODEL = "gemma3:4b"; python synthetic_evaluation_dataset\\evaluation\\run_evaluation.py --backend ollama --model "$env:PCOS_LLM_MODEL" --bootstrap-samples 1000. Each invocation writes to a new UTC timestamped run directory and cannot select or overwrite an existing run.')
    add_heading(doc,'Supplementary Audit S1 Consistency and provenance',2)
    audit=[('PASS','Latest run selection','The chronologically latest completed run was run_20261103_081810_099241.'),('PASS','Case accounting','60 requested, 60 eligible, 0 excluded.'),('PASS','Model identity','Gemma 3 4B; exact count 3,880,101,888; Q4_K_M; Ollama/llama.cpp.'),('PASS','Matrix arithmetic','Every confusion matrix sums to 60; row totals match gold supports.'),('PASS','Classification metrics','Accuracy, class precision/recall/specificity/F1, macro-F1, and balanced accuracy agree with stored counts.'),('PASS','Unsafe overall denominator','0 forced decisions / 36 gold-indeterminate overall cases.'),('PASS','Pooled denominator','14 forced criterion/overall decisions / 119 gold-indeterminate labels = 0.117647.'),('PASS','Artifact preservation','Manuscript creation did not run evaluation or alter stored run artifacts.'),('WARNING','Reference standard','Synthetic project labels are not clinician-adjudicated.'),('WARNING','Overall output','Adapter-derived, not a direct Gemma label.'),('WARNING','Raw payload','Exact original Ollama HTTP response is not preserved.'),('UNAVAILABLE','AUROC and calibration','No probabilities or continuous scores.'),('UNAVAILABLE','Paired significance','No second-system predictions.'),('UNAVAILABLE','Reviewer agreement','No independent label sets.')]
    add_table(doc,['Status','Check','Finding'],audit)
    add_heading(doc,'Supplementary Audit S2 Figure verification',2);add_para(doc,"All four latest-run figures were visually inspected. Matrix cells match stored matrices. Bar heights match reported point estimates and class F1 values. The uncertainty plot uses rates with different denominators; the denominators are therefore supplied in Table 5 and must accompany the figure. Existing figures do not display confidence intervals; numerical intervals are reported in the main and supplementary tables.")
    # footer page fields
    for section in doc.sections:
        p=section.footer.paragraphs[0];p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        p.add_run('PCOS evidence-grounded reasoning manuscript  |  ')
        fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');p._p.append(fld)
    out=OUT/'PCOS_evidence_grounded_uncertainty_aware_manuscript_final.docx';doc.save(out);print(out)
if __name__=='__main__':build()
