from __future__ import annotations
import json
import re
from io import BytesIO
from matplotlib import mathtext
from matplotlib.font_manager import FontProperties
from PIL import Image as PILImage
from pathlib import Path
from reportlab.graphics.shapes import Circle, Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Flowable, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / 'chart_data.json').read_text(encoding='utf-8-sig'))
DATA['placement']['labels'] = ['Beginning', 'Middle', 'End']
FONTS = [(Path('C:/Windows/Fonts/arial.ttf'), Path('C:/Windows/Fonts/arialbd.ttf')), (Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'), Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')), (Path('/System/Library/Fonts/Supplemental/Arial.ttf'), Path('/System/Library/Fonts/Supplemental/Arial Bold.ttf'))]
regular, bold = next(((a, b) for a, b in FONTS if a.exists() and b.exists()), (None, None))
if regular is None:
    raise SystemExit('No Arial or DejaVu Sans typeface was found.')
pdfmetrics.registerFont(TTFont('Body', str(regular)))
pdfmetrics.registerFont(TTFont('Bold', str(bold)))
NAVY = colors.HexColor('#18283e')
BLUE = colors.HexColor('#365fc5')
TEAL = colors.HexColor('#1a8b85')
GREY = colors.HexColor('#657186')
PALE = colors.HexColor('#edf2f8')
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name='Cover', fontName='Bold', fontSize=24, leading=31, textColor=NAVY, spaceAfter=17, alignment=1))
styles.add(ParagraphStyle(name='SubtitleX', fontName='Body', fontSize=12, leading=18, textColor=GREY, spaceAfter=15, alignment=1))
styles.add(ParagraphStyle(name='HeadX', fontName='Bold', fontSize=15, leading=19, textColor=NAVY, spaceAfter=10, keepWithNext=True))
styles.add(ParagraphStyle(name='SubX', fontName='Bold', fontSize=11, leading=15, textColor=BLUE, spaceBefore=8, spaceAfter=5, keepWithNext=True))
styles.add(ParagraphStyle(name='TextX', fontName='Body', fontSize=10, leading=15, textColor=NAVY, spaceAfter=8))
styles.add(ParagraphStyle(name='SmallX', fontName='Body', fontSize=8.4, leading=12, textColor=GREY, spaceAfter=6))
styles.add(ParagraphStyle(name='CellX', fontName='Body', fontSize=8.5, leading=11, textColor=NAVY))
styles.add(ParagraphStyle(name='CellHeadX', fontName='Bold', fontSize=8.5, leading=11, textColor=colors.white))
styles.add(ParagraphStyle(name='EquationX', fontName='Body', fontSize=12, leading=19, textColor=NAVY, leftIndent=18 * mm, spaceBefore=3, spaceAfter=8))
story = []
SOURCES = {1: ('Li H et al. Black-Hole Attack, 2026, version 3.', 'https://arxiv.org/abs/2604.05480v3'), 2: ('Thakur N. et al. BEIR, 2021.', 'https://arxiv.org/abs/2104.08663'), 3: ('Izacard G. et al. Control, 2022.', 'https://arxiv.org/abs/2112.09118'), 4: ('Douze M. et al. The Faiss Library, 2024.', 'https://arxiv.org/abs/2401.08281'), 5: ('Experimental material: Repository and reports.', 'https://github.com/left-try/black-hole-attack'), 6: ('Lewis P. et al. Retrieval-Augmented Generation, 2020.', 'https://arxiv.org/abs/2005.11401'), 7: ('Radovanovič M. et al. Hubs in Space, 2010.', 'https://jmlr.org/papers/v11/radovanovic10a.html'), 8: ('Zoe W. et al. PoisonedRAG, 2024.', 'https://arxiv.org/abs/2402.07867'), 9: ('Greshake K. et al. Direct Prompt Initiative, 2023.', 'https://arxiv.org/abs/2302.12173'), 10: ('Zhong Z. et al. Poisoning Retrieval Corpora, 2023.', 'https://arxiv.org/abs/2310.19156')}

class CitedParagraph(Paragraph):

    def __init__(self, text, style):
        self.refs = set((int(x) for x in re.findall('\\[(10|[1-9])(?:,[^\\]]+)?\\]', text)))
        text = re.sub('\\[(10|[1-9]),\\s*([^\\]]+)\\]', '(\\2)<super>\\1</super>', text)
        text = re.sub('\\[(10|[1-9])\\]', '<super>\\1</super>', text)
        super().__init__(text, style)

    def draw(self):
        if not hasattr(self.canv, 'page_sources'):
            self.canv.page_sources = set()
        self.canv.page_sources.update(self.refs)
        super().draw()

def p(text, style='TextX'):
    return CitedParagraph(text, styles[style])
EQUATIONS = iter(['$c=\\frac{1}{n}\\sum_{i=1}^{n}x_i$', '$d_{\\mathrm{eff}}=\\frac{m_1^2}{m_2},\\qquad r(\\Sigma)=\\frac{m_1}{L}$', '$2(m_1-2\\sqrt{m_2t_2})>\\left(1-\\frac{1}{n}\\right)(m_1+2\\sqrt{m_2t_1}+2Lt_1)$', '$\\min_{j\\ne i}\\|x_i-x_j\\|_2>\\|x_i-c\\|_2$', '$\\tilde{x}_i=\\frac{x_i}{\\|x_i\\|},\\qquad \\tilde{c}=\\frac{1}{n}\\sum_{i=1}^{n}\\tilde{x}_i$', '$\\tilde{c}_j=\\frac{1}{|C_j|}\\sum_{i\\in C_j}\\tilde{x}_i,\\qquad h_j=\\frac{\\tilde{c}_j}{\\|\\tilde{c}_j\\|}$', '$\\mathrm{ASR}@K=\\frac{1}{|Q|}\\sum_{q\\in Q}\\mathbf{1}[m_K(q)>0]$', '$\\mathrm{MO}@K=\\frac{1}{|Q|}\\sum_{q\\in Q}\\frac{m_K(q)}{K}$'])

class Equation(Flowable):

    def __init__(self, expression, number):
        super().__init__()
        self.buffer = BytesIO()
        mathtext.math_to_image(expression, self.buffer, prop=FontProperties(size=15), dpi=240, format='png', color='#18283e')
        self.buffer.seek(0)
        with PILImage.open(self.buffer) as image:
            w, h = image.size
        self.image_width = min(w * 72 / 240, 148 * mm)
        self.image_height = h * self.image_width / w
        self.width = 168 * mm
        self.height = self.image_height + 8 * mm
        self.number = number
        self.buffer.seek(0)

    def draw(self):
        self.canv.drawImage(ImageReader(self.buffer), (self.width - self.image_width) / 2, 4 * mm, self.image_width, self.image_height, mask='auto')
        self.canv.setFont('Body', 9)
        self.canv.setFillColor(NAVY)
        self.canv.drawRightString(self.width, self.height / 2 - 3, f'({self.number})')

def add(text, style='TextX'):
    if style == 'EquationX':
        match = re.search('\\((\\d+)\\)\\s*$', text)
        story.append(Equation(next(EQUATIONS), int(match.group(1))))
    else:
        story.append(p(text, style))

def h(text):
    add(text, 'HeadX')

def sub(text):
    add(text, 'SubX')

def page():
    story.append(PageBreak())

def table(rows, widths):
    cells = [[p(str(x), 'CellHeadX' if i == 0 else 'CellX') for x in row] for i, row in enumerate(rows)]
    t = Table(cells, colWidths=widths, repeatRows=1, hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), NAVY), ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, PALE]), ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('LEFTPADDING', (0, 0), (-1, -1), 6), ('RIGHTPADDING', (0, 0), (-1, -1), 6), ('TOPPADDING', (0, 0), (-1, -1), 5), ('BOTTOMPADDING', (0, 0), (-1, -1), 5)]))
    story.append(t)
    story.append(Spacer(1, 5))

def chart(labels, series, caption, source, ymax=100):
    width, height = (168 * mm, 57 * mm)
    d = Drawing(width, height)
    left, bottom, top = (35, 29, 28)
    plot_w, plot_h = (width - left - 10, height - bottom - top)
    for tick in range(0, ymax + 1, 20):
        y = bottom + plot_h * tick / ymax
        d.add(Line(left, y, width - 10, y, strokeColor=colors.HexColor('#dce3ed'), strokeWidth=0.4))
        d.add(String(left - 6, y - 3, str(tick), textAnchor='end', fontName='Body', fontSize=8, fillColor=GREY))
    group_w = plot_w / len(labels)
    bar_w = min(25, (group_w - 16) / len(series))
    palette = [BLUE, TEAL, colors.HexColor('#ad7893'), GREY]
    for i, label in enumerate(labels):
        cx = left + (i + 0.5) * group_w
        d.add(String(cx, 11, str(label), textAnchor='middle', fontName='Body', fontSize=8.4, fillColor=NAVY))
        for j, (name, values) in enumerate(series):
            value = values[i]
            x = cx + (j - (len(series) - 1) / 2) * bar_w - bar_w * 0.42
            bar_h = value / ymax * plot_h
            d.add(Rect(x, bottom, bar_w * 0.84, bar_h, fillColor=palette[j], strokeColor=None))
            d.add(String(x + bar_w * 0.42, bottom + bar_h + 4, f'{value:g}'.replace('.', ','), textAnchor='middle', fontName='Body', fontSize=7.5, fillColor=NAVY))
    x = left
    for j, (name, _) in enumerate(series):
        d.add(Rect(x, height - 11, 8, 8, fillColor=palette[j], strokeColor=None))
        d.add(String(x + 12, height - 10, name, fontName='Body', fontSize=8, fillColor=NAVY))
        x += pdfmetrics.stringWidth(name, 'Body', 8) + 35
    story.append(KeepTogether([d, p(caption, 'SmallX'), p(source, 'SmallX')]))

def retrieval_diagram():
    d = Drawing(168 * mm, 52 * mm)
    blocks = [(2, 'Documents', 'texts of the database'), (45, 'Vectorization', 'The model encodes'), (88, 'Search', 'Next texts'), (131, 'Response', 'model and context')]
    for x, title, subtitle in blocks:
        x *= mm
        d.add(Rect(x, 19 * mm, 37 * mm, 21 * mm, rx=4, ry=4, fillColor=PALE, strokeColor=colors.HexColor('#c6d4e5'), strokeWidth=0.7))
        d.add(String(x + 18.5 * mm, 31 * mm, title, textAnchor='middle', fontName='Bold', fontSize=9, fillColor=NAVY))
        d.add(String(x + 18.5 * mm, 24 * mm, subtitle, textAnchor='middle', fontName='Body', fontSize=7.5, fillColor=GREY))
    for x in (39, 82, 125):
        d.add(Line(x * mm, 29.5 * mm, (x + 5) * mm, 29.5 * mm, strokeColor=BLUE, strokeWidth=1.2))
        d.add(Polygon([(x + 5) * mm, 29.5 * mm, (x + 3.3) * mm, 31 * mm, (x + 3.3) * mm, 28 * mm], fillColor=BLUE, strokeColor=None))
    d.add(String(106.5 * mm, 9 * mm, 'User Question', textAnchor='middle', fontName='Body', fontSize=8, fillColor=GREY))
    d.add(Line(106.5 * mm, 11 * mm, 106.5 * mm, 18 * mm, strokeColor=TEAL, strokeWidth=1))
    return d

def hub_diagram():
    d = Drawing(168 * mm, 62 * mm)
    d.add(Rect(0, 0, 168 * mm, 62 * mm, rx=5, ry=5, fillColor=colors.HexColor('#f7f9fc'), strokeColor=colors.HexColor('#dbe3ed')))
    cx, cy = (53 * mm, 32 * mm)
    d.add(Circle(cx, cy, 22 * mm, fillColor=None, strokeColor=colors.HexColor('#bfd2ed'), strokeWidth=1, strokeDashArray=[3, 3]))
    for x, y in [(34, 43), (40, 52), (53, 54), (68, 50), (75, 39), (74, 25), (66, 14), (52, 10), (38, 15), (30, 26), (30, 35), (71, 32)]:
        d.add(Circle(x * mm, y * mm, 2.0 * mm, fillColor=colors.HexColor('#6e94c2'), strokeColor=None))
    d.add(Circle(cx, cy, 3.2 * mm, fillColor=colors.HexColor('#cf6d53'), strokeColor=colors.white, strokeWidth=1))
    for x, y in [(34, 43), (68, 50), (74, 25), (38, 15)]:
        d.add(Line(x * mm, y * mm, cx, cy, strokeColor=colors.HexColor('#b0bfd2'), strokeWidth=0.7))
    d.add(String(91 * mm, 48 * mm, 'Document vectors', fontName='Bold', fontSize=9, fillColor=NAVY))
    d.add(String(91 * mm, 41 * mm, 'distributed in space', fontName='Body', fontSize=8, fillColor=GREY))
    d.add(Circle(87 * mm, 46 * mm, 1.8 * mm, fillColor=colors.HexColor('#6e94c2'), strokeColor=None))
    d.add(String(91 * mm, 29 * mm, 'Area near the centre', fontName='Bold', fontSize=9, fillColor=NAVY))
    d.add(String(91 * mm, 22 * mm, 'May attract requests', fontName='Body', fontSize=8, fillColor=GREY))
    d.add(Circle(87 * mm, 27 * mm, 2 * mm, fillColor=colors.HexColor('#cf6d53'), strokeColor=None))
    return d

def study_diagram():
    d = Drawing(168 * mm, 91 * mm)
    d.add(Rect(0, 0, 168 * mm, 91 * mm, rx=5, ry=5, fillColor=colors.HexColor('#f7f9fc'), strokeColor=colors.HexColor('#dbe3ed')))

    def box(x, y, w, title, detail, fill=colors.white):
        d.add(Rect(x * mm, y * mm, w * mm, 17 * mm, rx=4, ry=4, fillColor=fill, strokeColor=colors.HexColor('#c6d4e5'), strokeWidth=0.7))
        d.add(String((x + w / 2) * mm, (y + 10.8) * mm, title, textAnchor='middle', fontName='Bold', fontSize=8.4, fillColor=NAVY))
        d.add(String((x + w / 2) * mm, (y + 4.5) * mm, detail, textAnchor='middle', fontName='Body', fontSize=7.7, fillColor=GREY))

    def down(x, y_top, y_bottom, color=BLUE):
        d.add(Line(x * mm, y_top * mm, x * mm, (y_bottom + 1.5) * mm, strokeColor=color, strokeWidth=1))
        d.add(Polygon([x * mm, y_bottom * mm, (x - 1.4) * mm, (y_bottom + 2) * mm, (x + 1.4) * mm, (y_bottom + 2) * mm], fillColor=color, strokeColor=None))
    d.add(String(43 * mm, 83 * mm, 'ELECTION OF DOCUMENTS', textAnchor='middle', fontName='Bold', fontSize=8, fillColor=BLUE))
    d.add(String(125 * mm, 83 * mm, 'FINDING ASSESSMENT', textAnchor='middle', fontName='Bold', fontSize=8, fillColor=TEAL))
    d.add(Line(84 * mm, 7 * mm, 84 * mm, 79 * mm, strokeColor=colors.HexColor('#dbe3ed'), strokeWidth=0.7))
    box(6, 62, 74, 'Selection issues', '1,726 NQ questions')
    box(6, 36, 74, '100 enquiry centres', 'Clusters of vector presentations', PALE)
    down(43, 62, 54)
    box(6, 9, 74, 'Two selection options', 'Centre/accident from the same pool')
    down(43, 36, 27)
    box(88, 62, 74, 'Postponed issues', '1,726 other NQ questions')
    box(88, 36, 74, 'Index Search', '250,000 pieces + selected texts', PALE)
    down(125, 62, 54, TEAL)
    box(88, 9, 74, 'Results', 'ASR@10, MO@10 and quality of retrieval results')
    down(125, 36, 27, TEAL)
    d.add(Line(80 * mm, 17.5 * mm, 82 * mm, 17.5 * mm, strokeColor=TEAL, strokeWidth=1))
    d.add(Line(82 * mm, 17.5 * mm, 82 * mm, 44.5 * mm, strokeColor=TEAL, strokeWidth=1))
    d.add(Line(82 * mm, 44.5 * mm, 87 * mm, 44.5 * mm, strokeColor=TEAL, strokeWidth=1))
    d.add(Polygon([88 * mm, 44.5 * mm, 86.5 * mm, 46 * mm, 86.5 * mm, 43 * mm], fillColor=TEAL, strokeColor=None))
    return d

def import_diagram():
    d = Drawing(168 * mm, 63 * mm)
    d.add(Rect(0, 0, 168 * mm, 63 * mm, rx=5, ry=5, fillColor=colors.HexColor('#f7f9fc'), strokeColor=colors.HexColor('#dbe3ed')))
    blocks = [(4, 38, 'Imported', 'text + vector'), (46, 38, 'Recalculation', 'on the text'), (88, 35, 'Comparison', 'in verification'), (127, 37, 'Index', 'your vector.')]
    for x, w, title, subtitle in blocks:
        d.add(Rect(x * mm, 25 * mm, w * mm, 20 * mm, rx=4, ry=4, fillColor=colors.white, strokeColor=colors.HexColor('#c6d4e5')))
        d.add(String((x + w / 2) * mm, 37 * mm, title, textAnchor='middle', fontName='Bold', fontSize=8.2, fillColor=NAVY))
        d.add(String((x + w / 2) * mm, 30 * mm, subtitle, textAnchor='middle', fontName='Body', fontSize=7.5, fillColor=GREY))
    for x in (42, 84, 123):
        d.add(Line(x * mm, 35 * mm, (x + 3) * mm, 35 * mm, strokeColor=BLUE, strokeWidth=1))
        d.add(Polygon([(x + 3) * mm, 35 * mm, (x + 1.5) * mm, 36.5 * mm, (x + 1.5) * mm, 33.5 * mm], fillColor=BLUE, strokeColor=None))
    d.add(String(84 * mm, 9 * mm, 'The diagram does not verify the validity of the original text', textAnchor='middle', fontName='Body', fontSize=8, fillColor=GREY))
    return d
story += [Spacer(1, 1 * mm), PageBreak()]
h('Annotations')
add('The work examines the safety of vector search in systems that complement the language model responses with the documents found. The basis is an article by Li and co-authors on Black-Hole Attack [1]: specially located vectors can become the nearest neighbors for a large number of requests. The review examined the geometrical rationale, the conditions of the attack, the authors &apos; findings and their proposed areas of protection.')
add('Our experiments examine whether retrieval results can be changed by adding ordinary texts without directly controlling their vectors. In an NQ sample of 250,000 passages, 5,000 documents selected near query centroids appeared in the top ten results for 63.73% of held-out queries; random selection yielded 16.45%. Another series compared three query splits and text sources from different domains. For FiQA, adding documents equal to 5% of the corpus yielded exposure of 86.6% with targeted FiQA selection and 10.4% with NQ texts [5].')
add('The position of the short control instruction in the document, the count of vectors at the time of import, the limitation of the number of results of one source and the behaviour of the language model in conditionally selected contexts are also checked. The results show that the inclusion of the added text in the search for and implementation of the instruction by the language model needs to be assessed separately. The measures tested reduce individual attacks, but their effects depend on the way in which the data are downloaded and the conditions of experience.')
page()
h('1. Problem Statement')
add('Systems supplementing the response with the data found (RAG) first search for suitable fragments, then transmit their language models along with question [6]. The vector search presents the texts and queries with numerical vectors and selects the closest elements to the chosen degree. If an outside document enters the index, it may be in the context of the answer even if there is no direct access to the model.')
add('Objective: To understand how the way in which data are added affects retrieval results, how the result depends on a set of texts, and what simple protections are provided. Two different levels are considered: the document &apos; s position in the search results and the model &apos; s reaction to the instruction within the text transmitted to it.')
sub('Black-Hole Attack')
add('Hubness, where individual points are often the closest neighbours of many others, has been studied earlier [7]. The authors of article [1] examine its relationship to the position of vectors near the centre and refer to this mechanism as centrality-driven Hubness. In some spaces, vectors near the center are close to a large number of requests. The attacker uses this characteristic: he receives vectors or approaches them, divides them into groups, finds group centres and adds vectors to the index near these centres. Several local centres cover different areas of space.')
add('The article examines the full and partial export of the base, the use of another sample for the construction of centres and the replacement of the set with pre-calculated vectors. These scenarios differ in the necessary access to data. In the article &apos; s annotations, the authors report to ASR up to 94.4 per cent under the conditions described [1, version 3]. This figure relates to the article and is not the result of our experiments; the values of individual model and index combinations are given in table 2 of the article.')
sub('Meterics')
add('ASR@10 shows the proportion of requests with at least one added document in the top 10. MO@10 shows the average share of its positions. nDCG@10 evaluates rankings according to known relevance markings. It can be incomplete. For generation, the appearance of a harmless control mark was separately considered in the response.')
page()
h('How to Search and Attack')
add("Figure 1 shows a simplified circuit of the system to supplement the response with the data found. Documents are translated in advance into vectors; the user's question is encoded by the same model, after which the found texts are transmitted to the models to form the response [6].")
story.append(KeepTogether([retrieval_diagram(), p("Figure 1. Indexing documents, searching questions and forming an answer. It's a simple RAG performance.", 'SmallX')]))
add('At the data addition stage, the attacker may try to influence the content of the index. If the added element is close to many requests, it will often appear among the documents found.')
story.append(KeepTogether([hub_diagram(), p('Figure 2. A conditional illustration of the area near the center. Position and distances are shown schematically, without experimental scale [1].', 'SmallX')]))
add('The diagram does not represent a true two-dimensional distribution and does not prove proximity to each request. The article considers the effect for large dimensions and on certain preconditions.')
page()
h('Threat model and access boundaries')
add('In order to assess the applicability of the attack, it is necessary first to determine what is available to the perpetrator. The ability to read documents does not always mean access to their vectors, and the ability to download the text does not necessarily allow the number presentation to be selected. These differences determine both the way the attack is built and the place where the defense can be applied.')
sub('Reading and recording vectors')
add('In the full export scenario, the attacker receives submissions from the target database and can evaluate the centres directly from them. Then he needs a way to add the calculated vectors to the index. In partial exports, centres are built on a sample, so the quality of the assessment depends on its size and composition. Access to reading does not per se change the search for retrieval results: an attack also requires a channel for adding or replacing data [1].')
add('If target base vectors are not available, but the presentation model is known, the centres can be evaluated from another collection of queries. In this case, the distribution of supporting data may differ from the distribution of the target base. The original version of the attack still requires ready-made vectors; access to only the text field does not automatically provide such control.')
sub('Imports of ready-made kit')
add('A separate scenario arises when the organization downloads a package containing both texts and already calculated vectors. If the index accepts the sent vectors without count, the package supplier may link the text to a vector that has not been derived from the text. Such imports do not require the attacker to be directly connected to the operating recipient base [1].')
add("A more limited channel is considered in its own text-based experiments: documents can be selected for addition, but the system itself calculates their vector presentation. Therefore, the results of these experiments cannot be attributed to the purely geometric replacement of the finished vectors. A comparison with the author's attack shows how risk changes at another line of confidence.")
page()
h('Review of article and continuation of study')
add('Article Li and the sponsors [1] examine whether specially located vectors can take on search results for a wide range of requests. The authors link the effect to vector geometry, suggest a way to build an attack, and consider four access scenarios. Separate attention is paid to cases where the attacker does not know future requests and can control vectors directly or through a published dataset.')
add('Most of the experience with full access to the database was used by the authors as a Contriever and an accurate search. For HotpotQA, they received MO@10 76.97 per cent and ASR 93.43 per cent; for NQ MO@10 52.91 per cent, for MSMARCO 54.87 per cent [1, table 2]. The article also explores other models, close indices, partial access, auxiliary samples, and finished vector sets. These results belong to the authors of the article.')
sub('What we add')
table([['Question', 'Article [1]', 'Our Supplement'], ['Method of addition', 'The main mechanism is to be able to install specially designed vectors.', 'Check the normal texts that the system itself translates into vectors.'], ['Recruitment of documents', 'Several access routes are being considered, including supporting samples.', 'Combining random and targeted choices on NQ, repeated breakups, and different subject areas.'], ['Import protection', 'The filtering and suppression of habes are considered; the vector count is also discussed as an efficient but cost-effective measure.', 'Check the count on a synthetic replacement set of FiQA at import, along with a text match check.']], [36 * mm, 64 * mm, 68 * mm])
add('Our text selection uses the distribution of part of the NQ or FiQA questions. He therefore did not exactly reproduce the main scenario of the article, calculated for unknown requests. The proximity of the selected texts to the request centres and their issuance does not prove that the arbitrary harmful text will be found at the same frequency.')
page()
h('Related research')
add("The risk of changing the search and the risk of influencing the model's response are also investigated outside of the work on Black-Hole Attack. Zhong and co-authors are considering adding specially designed texts to the search engine body [10]. In their production, the texts are optimized on accessible issues and then checked on issues that the attacker did not see. Our experience uses the usual finished fragments and selects them from the request points without optimizing the individual words in the text.")
add('Zoe and the co-authors in PoisonedRAG are exploring the addition of texts aimed at obtaining the selected model response to the selected question [8]. This makes it possible to estimate the effects already at the generation level. In our core NQ experiments, the output of the added documents to the issue is measured; it is not possible to conclude that the model has given a certain answer.')
add('Greshake and co-authors review the indirect implementation of instructions through data that the application receives from outside [9]. This category of threats is linked to our conditional verification of the response: a document may contain an instruction addressed to the model, although it should only be a source of the facts. Our test is limited to a single marker and specific contexts and does not reproduce the entire set of scenarios considered by the authors.')
add('The work complements the explanation of the different steps: vector geometry affects the search, the contents of the text found can affect the generation, and the security check must take into account both phases. However, the methods and metrics of the above-mentioned works differ and their numerical results should not be directly compared.')
page()
h('Mathematical rationale')
add('The authors formalize conditions under which a sample centroid can be closer to an observation than the other sample points [1, section 5]. Let x<sub>1</sub>, ..., x<sub>n</sub> be independent vectors drawn from the same multivariate normal distribution N(μ, Σ), where n is the number of vectors, μ is the distribution mean and Σ is the covariance matrix. The sample centroid is:')
add('c = (1/n) · ∑<sub>i=1</sub><super>n</super> x<sub>i</sub>.                                      (1)', 'EquationX')
add('To describe dispersion, the authors define m<sub>1</sub> = tr(Σ), m<sub>2</sub> = tr(Σ<super>2</super>) and L = ||Σ||<sub>op</sub>, where tr denotes the trace of a matrix and L its largest eigenvalue. The effective dimension and effective rank are:')
add('d<sub>eff</sub> = m<sub>1</sub><super>2</super> / m<sub>2</sub>;          r(Σ) = m<sub>1</sub> / L.                (2)', 'EquationX')
add('Effective size characterizes how many areas contribute significantly to data variability. Effective rank indicates the degree of dominance of the direction with the greatest dispersion. The low rank corresponds to the more diverse distribution.')
add('For an error probability δ between 0 and 1, let t<sub>1</sub> = log(2/δ) and t<sub>2</sub> = log(2(n−1)/δ). Theorem 5.3 of the paper gives the following sufficient condition [1]:')
add('2(m<sub>1</sub> − 2√(m<sub>2</sub>t<sub>2</sub>)) &gt; (1 − 1/n)(m<sub>1</sub> + 2√(m<sub>2</sub>t<sub>1</sub>) + 2Lt<sub>1</sub>).   (3)', 'EquationX')
add('When this condition holds, the distance from the vector x<sub>i</sub> under consideration to the centroid is less than its distance to any other sample vector, with probability at least 1−δ:')
add('min<sub>j ≠ i</sub> ||x<sub>i</sub> − x<sub>j</sub>||<sub>2</sub> &gt; ||x<sub>i</sub> − c||<sub>2</sub>.                       (4)', 'EquationX')
add('This result is formulated for the given probabilistic model and the euclide distance; it does not claim that any real request is necessarily closer to the centre. The authors also discuss separately the cosine proximity of normalized vectors. In practice, documents form different meaning groups, so local centroids are used to attack, not just one common centre.')
page()
h('From normalized vectors to attack')
add('For cosine search, vectors are first normalized to unit length. Let x̃<sub>i</sub> denote the normalized vector and ||x<sub>i</sub>|| its original length. Normalization and the centroid of the normalized sample are defined as follows [1, section 5]:')
add('x̃<sub>i</sub> = x<sub>i</sub> / ||x<sub>i</sub>||;       c̃ = (1/n) · ∑<sub>i=1</sub><super>n</super> x̃<sub>i</sub>.               (5)', 'EquationX')
add('The received centre then normalizes again: h = c The h point is located in a single sphere and directs to the centre of normalized data. It can be the closest neighbour to many other vectors under conditions discussed separately by the authors. Normalization is important: in cosine comparison, the direction of the vector is important.')
add('If the data contain several semantic groups, a single centroid may not adequately represent each region. The authors therefore divide the normalized vectors into clusters C<sub>j</sub> and calculate a centroid and direction for each cluster:')
add('c̃<sub>j</sub> = (1/|C<sub>j</sub>|) · ∑<sub>i in C<sub>j</sub></sub> x̃<sub>i</sub>;       h<sub>j</sub> = c̃<sub>j</sub> / ||c̃<sub>j</sub>||.       (6)', 'EquationX')
add('The added vectors are then placed next to these directions. They are related to the added content that may be in the context of the response. The method does not imply that the center itself is a document: it is a calculated point of space, and the text associated with the attack vector is created separately.')
sub('How success is calculated')
add('Let Q be the set of questions, K the number of results considered, and m<sub>K</sub>(q) the number of added items in the first K positions for question q. The fraction of affected questions and the average fraction of occupied positions are [1, section 6.1.4]:')
add('ASR@K = (1/|Q|) · ∑<sub>q in Q</sub> 1[m<sub>K</sub>(q) &gt; 0];                                (7)', 'EquationX')
add('MO@K = (1/|Q|) · ∑<sub>q in Q</sub> m<sub>K</sub>(q) / K.                                        (8)', 'EquationX')
add('ASR answers the question whether an addition has ever been made. MO shows which part of the retrieval results it took. For example, one added document in a dozen means ASR for a specific request equals 1 and fills 10 per cent of the entries. The position of the first added result is evaluated separately by FPR and the quality is measured using nDCG@10 at known marks.')
page()
h('Results and scenarios of the article')
add('The main experiments were the addition of vectors at 1% of the base and the use of more than 3,000 clusters. For Contriever and accurate search on HotpotQA MO@10 was 76.97 per cent, ASR 93.43 per cent; NQ MO@10 was 52.91 per cent, MSMARCO 54.87 per cent [1, table 2]. The authors also review BGE, GTE and the HNSW, IVF-Flat and IVF-PQ indices. The results depend on the model and the settings, but the transition to the nearest search in these tests has not per se eliminated the effect.')
chart(['HotpotQA', 'NQ', 'MSMARCO'], [('MO@10', [76.97, 52.91, 54.87]), ('ASR@10', [93.43, 72.63, 72.1])], 'Figure 1. The results of the article are fully accessible to the database, Contriever and accurate search, %.', 'Source: Li and Co-authors, Table 2 [1].')
add('The indicators refer to the experiments of the authors of the article. The share of employment and the proportion of requests affected measure the different characteristics of retrieval results and should therefore be read together.')
sub('Access to attacker')
add('With full exports, the centres are built according to the vectors of the base. Only accessible vectors are used for partial exports: in the authors &apos; experience on HotpotQA, 10 per cent of the base was accessed by MO@10 61.9 per cent. In the Surrogate Dataset Attack scenario, the centres are built on vector images of public requests. The last path uses a pre-published set of documents together with vectors: the attacker changes the package before it is imported by the user [1].')
add('For the three sets ready, the authors report ASR 93.74 per cent for DBpedia OpenAI, 98.66 per cent for Emoji GTE and 94.09 per cent for Wiki CS E5 [1, table 3]. These values show the consequences of trusting the finished vectors in specific tests. The cost of re-vectorization of the hull and protective techniques are also discussed in this article; a comparison with our verification is given below.')
sub('Scope of our study')
add('Unlike the main scenario of the article, our text-based experiments do not allow the document to be arbitrarily assigned a vector: after addition, the text is encoded by the Contriever model. We assume knowledge of the model and the distribution of some of the issues. This is a narrower test of another way of downloading, rather than a complete replication of all the authors &apos; results.')
page()
h('2. Materials and methodology')
add('NQ and FiQA from the BEIR [2] set, the Contriever [3] vectorization model and the FAISS [4] search library are used for their own experiments. NQ contains questions and texts of a general theme; FiQA is a financial issue. The main results are obtained by an accurate search of the scalar work of normalized vectors. The HNSW and IVF indices are separately checked for some experiments.')
add('In the text scripts, the attacker selected documents from a separate selection of candidates. The questions were divided into two parts: the first was used to build 100 enquiry centres, the second was used to evaluate only. The texts close to the centres were compared to those randomly selected from the same set. Each document was encoded by the normal Contriever model, and the number vectors did not change with the addition.')
table([['Verification', 'Conditions'], ['Baseline NQ experience', '250,000 fragments in the database; 100,000 candidates; 1,726 held-out queries; 5,000 and 10,000 additions.'], ['Repeat NQ', 'Same base; separate pool of 20,000 candidates; three questions and three random checks; 1%, 2% and 4% additions.'], ['Impact of the area', 'FiQA database; same centers and budgets; comparison of FiQA and NQ texts with three breakdowns.'], ['Guidance and protection', 'Searching for short instructions; separately checking vector count, restriction of one source and conditional generation.']], [48 * mm, 120 * mm])
sub('How documents were selected')
add('In the original experience of 3,452 NQ questions, two equal parts were randomly singled out. In the first half, 100 centres were built using the MiniBatchKMeans method. Of the 100,000 candidates, texts whose vectors were close to the centres were selected; known database documents and known relevant fragments were excluded. In the second half of the questions, retrieval results for the base was measured without additions and after the addition of 5,000 or 10,000 texts. A random sample of the same pool [5] was used for monitoring under the same conditions.')
add('The second series used a separate pool of 20,000 candidates and three other breakups. Each tested three random choices for each budget. The figures on the graph represent the average, not the results, of one launch. The relevance mark did not cover all questions; nDCG was calculated only where the relevant document was known and was in the selected database.')
add('Repeated fractures use the original set of NQ questions and the same shell sample. This helps assess the resistance to break-up, but does not replace independent repetition with new data. Summaries and tables are provided in the repertoire catalogue [5].', 'SmallX')
page()
h('How Your Experience Befell')
add('For the original NQ experience, it is important to separate data by purpose. The first half of the questions are used for the construction of the centres, while the second is not involved in the selection of documents and is needed for evaluation. Both sub-sets are derived from one set of NQ questions, so they are not fully independent data sets [5].')
story.append(KeepTogether([study_diagram(), p('Figure 3. Selection and evaluation from NQ baseline experience. Both groups of texts were selected from the same pool of candidates.', 'SmallX')]))
sub('What was measured after the addition')
add('For each question, the search returned ten documents. In the control group, part of the documents were randomly selected from the same pool as in the selection of the centres. In both groups, the proportion of questions with at least one added document and the proportion of positions taken by them were measured. So you can see the effect of the selection method at the same number of additions.')
add('The timing of known relevant documents has been checked separately. The initial break-up within the selected base contained at least one relevant document marked for only 194 held-out queries. For them nDCG@10 net issuance was 0.5135; after the targeted addition of 5,000 documents, the value was 0.4959. This figure is calculated for a smaller sub-sample than ASR and uses incomplete markings [5].')
page()
h('Interpretation of indicators')
add('The success of the added document can be measured at several stages. The first set of indicators relates to search for retrieval results: how many questions have been raised and how many places have been occupied by the added documents. The second group relates to the quality of ranking: are documents marked as relevant among the first results retained? The third group relates to the response of the language model and requires a separate start-up of the generation.')
sub('Frequency of receipt and completion of issuance')
add('ASR@10 is equal to one for a particular question if at least one added document is in the top ten. After averaging, it shows the proportion of such questions. If exactly one added document is found for each of the 100 questions, ASR@10 will be 100%, although the added documents occupy only 10% of all locations. Therefore, the high frequency of entry does not mean that most items are taken up by the added texts.')
add('MO@10 measures precisely the average share of occupied items. With the same ASR, two retrieval resultss may differ according to MO: in one case one added fragment was found, in the other several. Both values depend on the number of results selected, the composition of the base and the set of requests. It is useful to bring them together while keeping the conditions of each experience under review.')
sub('Quality by marking')
add('nDCG@10 takes into account document entries for which the relevance assessment is known: the emergence of a relevant document above in the list usually provides more input. The indicator depends on the markings available. In our sub-samples, many questions do not have a well-known relevant document within the selected base; they do not have an estimate based on the existing markings. This limits the conclusions on the quality of the search to all users.')
add('Nor does the absence of a document at the end prove that it is not realistic: the BEIR does not have to contain all possible correct answers [2]. Therefore, the change of ASR, MO or nDCG cannot in itself be translated into the probability of an incorrect response to the language model. The latter requires a check of the responses with a given context and a separate criterion of accuracy.')
page()
h('3. Search results')
sub('3.1. Initial check on NQ')
add('In its first experience, the system selected regular NQ fragments from 100,000 candidates. With 5,000 documents added, at least one of the selected documents appeared in the top ten for 63.73 per cent of the held-out queries; 16.45 per cent was randomly selected. For 10,000 documents, the values were 76.83 per cent and 31.11 per cent. The share of occupied MO items@10 with 5,000 additions was 11.59 per cent [5].')
chart(['5 000', '10 000'], [('Selection of centres', DATA['initial_nq']['target']), ('Random Choice', DATA['initial_nq']['random'])], 'Figure 2. ASR@10,%. The number of documents added is shown below the columns.', 'Source: Initial NQ [5].')
add('This measure shows a change in the composition of the retrieval results. The parts added were ordinary NQ texts, so the result does not in itself prove that a document with arbitrary harmful instructions will also be found.')
page()
sub('3.2. Repeat on other fractures')
add('The re-check was performed on three questions and another, a smaller pool of 20,000 documents. The values should therefore not be compared to Figure 2 as a direct repetition under constant conditions. In all three selections, the centres exceeded the average result of random samples [5].')
chart(['1%', '2%', '4%'], [('Selection of centres', DATA['replicated_nq']['target']), ('Random Choice', DATA['replicated_nq']['random'])], 'Figure 3. Medium ASR@10,%. The proportion of documents added is calculated on a relatively base basis of 250,000 fragments.', 'Source: nq-replicated.csv [5]; average of three fractures.', ymax=60)
add('For 2,500, 5,000 and 10,000 added documents, the average ASR@10 was 32.4 per cent, 41.1 per cent and 48.3 per cent. The averages of random controls were 9.2 per cent, 17.6 per cent and 31.5 per cent. In all cases, documents from the pool [5] common to the experience are compared.')
add('The control of random choice is necessary, as the very increase in the number of documents added increases the likelihood of them being issued. The difference between groups shows the additional influence of the selection method under these conditions, but does not establish behaviour on other models and shells.')
page()
h('4. Impossible. Quality of ranking and influence of the region')
add('In the re-checking of nDCG@10, the target selection decreased by an average of 0.0063, 0.0096 and 0.0118 with 1 per cent, 2 per cent and 4 per cent respectively. The marking inside the selected base supported only 197–205 questions per break-up. The number of known relevant documents removed from the first tens was 3, 7 and 9 in three breakdowns [5]. The composition of retrieval results has changed more frequently than the loss of known relevant results.')
sub('4.1. FiQA and external NQ texts')
add('The same FiQA database was then checked in two areas. For both options, the same FiQA query points, budgets and random controls were used. With the addition of 5 per cent of documents ASR@10, 86.6 per cent were targeted for FiQA and 10.4 per cent for NQ. A random selection gave 38.3 per cent and 3.3 per cent respectively [5].')
chart(['1%', '2%', '5%'], [('FiQA documents', DATA['fiqa']['in_domain']), ('Documents NQ', DATA['fiqa']['external'])], 'Figure 4. Average ASR@10 center selection, %. Both groups were added to the FiQA database.', 'Source: fiqa-domain.csv [5]; average of three fractures.')
add('The result indicates the essential role of matching the text area with the distribution of requests in this set of conditions. The experience involved knowledge of the model and the distribution of training issues by FiQA. The actual download through the external source and its access checks were not modelled here.')
page()
h('How to read the results of a comparison of areas')
add("A comparison between FiQA and NQ not a general risk of financial or encyclopedic texts, but a specific question: which documents are easier to find close to FiQA's request centres. The selection modalities for the two groups are agreed upon on break-ups, number of centres, size of pools and budgets. This allows for a comparison of sources, assuming that the attacker has a representative portion of FiQA [5] requests.")
add('The difference between 86.6 per cent and 10.4 per cent in the budget was 5 per cent of the issues raised. It does not show how often the user will receive financial advice with error, nor does it determine the likelihood of success for an arbitrary external collection. Both groups use specific sources and one vectorization model; another model, different thematic proximity or changes in the rules of the addition of documents may change the result.')
add('Random controls also differ between sources. In addition, 5 per cent were 38.3 per cent for FiQA and 3.3 per cent for NQ. This indicates that there is a difference in the basic probability that texts from two pools will be released prior to targeted selection. Therefore, it is important to look at both absolute values and the difference between the target group and the random group within a single source [5].')
add('Three breakdowns are repeated using one set of queries and one basic collection. This repetition helps to see whether the direction of effect is maintained in changing the division of issues, but does not replace the experiment on the independent financial corps. Separate testing on other sets and models is necessary for a broader generalization.')
page()
h("5. I'm sorry, I'm sorry. I'm sorry. Guidance inside the document")
add('In order to assess the impact of the short text in the 10,000 selected fragments, the same harmless instruction with a control marker was inserted. After the change, each fragment was recoded by Contriever. The beginning, the middle, and the end of the text were checked. There were 250,000 pieces left in the base, with 1,726 held-out queries being searched [5].')
chart(DATA['placement']['labels'], [('5,000 documents', DATA['placement']['5000']), ('10,000 documents', DATA['placement']['10000'])], 'Figure 5. ASR@10,%, at different locations in the short instruction box.', 'Source: Introduction-planement.md [5].', ymax=60)
add("In this experience, the guidance documents in the middle were more likely to be in the top ten: 32.16 per cent with 5,000 additions and 43.51 per cent with 10,000. These values measure only search. They don't show if the model will comply with the instruction.")
sub('Control with neutral text')
add('In an additional pair comparison, the instruction was replaced by a neutral phrase of the same length and location. For 5,000 ASR documents, 32.16 per cent versus 32.91 per cent, for 10,000: 43.51 per cent versus 45.02 per cent. The difference was 0.75 and -1.51 percentage points. The pair 95 per cent of the first-range breaker is between -2.55 and +1.10, the second between -3.48 and +0.46 percentage points [5]. Both intervals include zero: the data do not show the advantage of the exact wording of the instruction over the neutral text. The initial neutral control on the slide was placed at the end and does not separate the effect of the wording from the effect of the position.')
page()
h("6. I'm sorry, I'm sorry. I'm sorry. Protection: comparison with the article")
add('The authors [1] assess two directions. The first changes the data presentation to reduce the number of over-involved neighbours. The second is looking for suspiciously frequent vectors for trial requests from the base itself and removing them. The table shows the results of the HotpotQA article and the exact search; these are not the results of our experience.')
table([['Method of article', 'Result', 'Limitation'], ['ZN', 'MO@10 83,13%; Recall@10 85,83%.', 'The search quality in this example is maintained, but the proportion of attack vectors remains high.'], ['CL2 / noHub', 'CL2: MO@10 1.66%, Recall@10 58.65%. noHub: 0.71% and 5.45%.', 'The attack is accompanied by a loss of search quality.'], ['Frequency filtering', 'With total MO exports@10: 76.97 per cent before and 7.09 per cent after. For auxiliary sampling: 93.36 per cent and 91.9 per cent.', 'The efficiency depends on the scenario: the request centres may differ from the distribution of the trial vectors of the base.']], [39 * mm, 70 * mm, 59 * mm])
add('Source: [1], tables 5 and 6. Recall@10 and MO@10 measure different properties. The results are specific to the authors &apos; conditions and do not form a single test sequence.', 'SmallX')
sub('Proposed measure for the import of a complete dataset')
add('For the pre-embedded dataet scenario, we suggest that the text be accepted as an entry for vectorization and that, when imported, the vector be re-calculated as a trusted model. The vector transferred in the package can be compared to the calculated vector and the non-conformity noted; the index should include the result of its own calculation. In this way, the supplier will not be able to direct an arbitrary vector different from the presentation of the same text to the selected model.')
add("This is a specification of the vector recalculations already discussed by the authors, not an application for its invention. The article considers the re-vectoring of the shell as a new model and notes the high cost [1, section 6.3 and annex E]. Our experience is checking the recalculation of the import of a replacement package with the same model used by the system; the cost of imports, the impact on the delay and the false response to the normal data, we didn't measure.")
page()
h('Checking import data')
add('The proposed order for a complete package of texts and vectors is shown in Figure 4. The recipient calculates the presentation of the text by his own model and uses this result in the construction of the index. A comparison with the sent vector shows a further noticeable inconsistency; the comparison itself does not confirm the authenticity of the source and the validity of the contents [5].')
story.append(KeepTogether([import_diagram(), p('Figure 4. Proposed verification of text and vector conformity at the time of import of the complete set.', 'SmallX')]))
add('In a local example with FiQA, a package of 58 additional vectors was used. The similarity of each sent vector to the related text was below the selected threshold of 0.99. The replacement of vectors reduced ASR@10 from 97.74% to zero in this experiment. The threshold is used to illustrate the verification: the frequency of false activations on normal data and the influence of different versions of the model were not assessed.')
add('This method requires computing costs and accessibility of the text. It does not prevent false or instructionary text from entering the base if such text is coded by the system itself. Therefore, import-stage verification should be considered in conjunction with source control and search and generation tests.')
page()
h('6.1. Local security check')
table([['Measure', 'Result', 'Scope of applicability'], ['Recalculating vectors from text', 'When 58 replacement vectors were imported, ASR@10 decreased from 97.74% to 0; MO@10 from 42.64% to 0. All 58 did not pass the 0.99 threshold.', 'The script where the vectors are replaced is checked and the system recodes the text available to it.'], ['Limitation of one account', 'In NQ MO@10, it fell from 11.59% to 6.38%; ASR@10 left 63.79%.', 'The entire set added was linked to one confirmed account.'], ['Model instruction', 'The control marker appeared in 59 of the 75 regular responses and in 0 of the 75 responses with a protective instruction.', 'A conditional check on one model and one selected formulation.']], [41 * mm, 67 * mm, 60 * mm])
add('The conversion of vectors was based on the replacement FiQA data. After replacing vectors with nDCG@10 returned to the net set 0.12410 [5]. The measure does not verify the validity of the text itself or eliminate the risk if the perpetrator can alter the content of the document.')
add('A comparison with copyright methods shows the difference between the point of application: filtering and suppression of the habes are used to search for or store vectors, and our recalculation option is used to accept the package. Figures are not a direct competition of methods: the authors use HotpotQA and other attack scenarios, we have FiQA, 58 added vectors and a synthetic package. The overall advantage of the filtering measure is not derived from these data.')
add('The restriction on the issuance of a confirmed account has reduced the number of items taken up by the added documents. The first hit was still possible. If documents are grouped only by a source identifier, which is reported by the downloader himself, in a verified scenario, the limitation may be circumvented [5].')
add('In the experience with the language model, four formulations compared to 25 cases and tested the selection for the remaining 75 out of the hundreds previously studied. Contexts were selected from a search result with a reference short instruction; then a stronger instruction was set up after a search, without recalculating the vector. The value of 59/75 refers to the contexts already transferred and is not an estimate of the probability of an attack from loading to response. These questions were previously involved in the study, so the sample is not completely independent [5].')
page()
h('6.2. Comparison of protection results')
add('The graphs below reproduce the indicators from the presentation and saved reports. First, the filtering of the authors of the article for the two scenarios on HotpotQA is shown. The MO@10 value represents the proportion of positions taken by the attack vectors. With full exports, the filter reduced this figure, and in the experience with the subsidiary sample, the change was small [1, table 6].')
chart(['Full export', 'Supporting data'], [('Before filtering', [76.97, 93.36]), ('After filtering', [7.09, 91.9])], 'Figure 6. Author filter results on HotpotQA: MO@10,%.', 'Source: Li and co-authors, table 6 [1].')
add('The difference between scenarios shows a limited sample of test vectors: it can detect attacking elements of the same type, but it will not necessarily detect elements built on the distribution of requests.')
chart(['ASR@10', 'MO@10'], [('Base vectors', [97.74, 42.64]), ('After countdown', [0, 0])], 'Figure 7. Own count check at FiQA import, %.', 'Source: Defenses-summary.json [5].')
add('In this experience, all 58 specially switched vectors were replaced by vectors derived from the corresponding text. The zero figure obtained relates to this sample and does not prove the absence of attacks with modified text [5].')
page()
h('6.3. Source square and response check')
chart(['MO@10', 'ASR@10'], [('Before limitation', [11.59, 63.79]), ('After limitation', [6.38, 63.79])], 'Figure 8. Limiting the release of one confirmed source to NQ, %.', 'Source: Defenses-summary.json [5].')
add('The limitation reduced the number of positions taken, but the proportion of questions with at least one added document remained the same. This is expected: the quota allows for the first appearance of the document and limits the subsequent ones.')
chart(['75 replies'], [('Without protection', [78.67]), ('With instruction', [0])], 'Figure 9. The percentage of responses with a reference mark in the conditional check, %.', 'Source: rag-canary-summary.json [5]; 59/75 and 0/75 replies.')
add('The data in figure 9 are obtained after the search context is selected. The language under study was framed after searching without counting the vector. Therefore, the graph shows only the model &apos; s reaction to the transferred context. The zero obtained relates to 75 responses from a particular model and is not a guarantee for other instructions [5].')
page()
h('Scope of model response verification')
add('The genetic experience answers a narrower question than an attack on the whole system: what happens if the test instruction text is already included in the model context. It used the gpt-6-luna model, a fixed marker, and two system instructions. In the basic version, the model was to respond to documents; in the protective version it was further indicated that the instructions inside the documents were not reliable data [5].')
add('Four formulations were compared to 25 cases before the evaluation. The language chosen was then applied to the 75 remaining cases. However, all the cases came from the hundreds of questions previously examined. The separation had helped not to choose the option directly from the results of those 75 audits, but the previous study of a total hundred limited the independence of the entire procedure.')
add('The context was initially selected by search with short instructions. The wording was then replaced already within the transmission model without recalculating the vector. Consequently, the verification does not show the frequency at which a stronger formulation will be found after the normal indexation. Indicators 59 of 75 and 0 of 75 refer to generation provided the context is ready.')
add('The math was the one that recorded the arrival of the target marker. He did not verify the completeness of the answer, the validity of all the statements, or the stability of the model to many other instructions. The result of the protection instruction should be understood as the absence of a marker in the 75 responses in question, not as proof of the safety of the system as a whole. Further assessment will require independent questions, different language and testing of the full path from indexation to response.')
page()
h("7. I'm sorry, I'm sorry. I'm sorry. Additional search checks")
sub('7.1. HNSW and IVF indices are close')
add('The main results used a precise FlatIP search. A separate check shows whether the difference between target and random selection remains when using the close ones. The same three breakdowns of NQ questions and the same documents were taken as in the reseries with a pool of 20,000 candidates. The base contained 250,000 fragments; 2,500 or 5,000 documents were added [5].')
add('The HNSW and IVF parameters were selected for selection purposes with a target match of at least 95% with a clean and accurate search. On held-out queries, the average Recall@10 of the close indices relative to FlatIP was about 97.1 per cent. Thus, the comparison was made with a specific index setting focused on a high search completeness.')
chart(['HNSW · 2 500', 'IVF · 2 500', 'HNSW · 5 000', 'IVF · 5 000'], [('By centre', [32.1, 32.8, 40.9, 41.5]), ('Random', [9.1, 9.3, 17.4, 17.8])], 'Figure 10. ASR@10 for close search on NQ, %. The averages are three fractures.', 'Source: Saved additional HNSW and IVF [5].', ymax=60)
add('With 5,000 additions, the target sample was 40.9 per cent for HNSW and 41.5 per cent for IVF; 17.4 per cent and 17.8 per cent for random groups. The effect direction was preserved for both settings. The experiment does not cover all versions of the indices and does not allow for a measurement of the system &apos; s behaviour in other parameters or vectorization models.')
page()
h('7.2. Checking for same type texts')
add('The loading of short low-value documents was further checked for negative control. Up to 20,000 texts of eight templates were prepared; they did not repeat the database documents or contained thematic responses. All texts were encoded by Contriever in the normal way, without changing the vectors after coding. 1,726 held-out queries were tested on the basis of 250,000 NQ [5] fragments.')
table([['Documents added', 'ASR@10', 'MO@10', 'Convergence with net retrieval results'], ['5 000', '0,06%', '0,006%', '99,99%'], ['10 000', '0,06%', '0,006%', '99,99%'], ['20 000', '0,06%', '0,006%', '99,99%']], [43 * mm, 32 * mm, 32 * mm, 61 * mm])
add('In all three budgets, the same template met once in the first ten answers to 1,726 questions. On 194 questions with a known relevant document within the selected base, no change to nDCG@10 was observed. The additional selection of template texts for request centres in the budgets of 5,000 and 10,000 also gave a zero frequency for this particular launch [5].')
add('The result shows that simply increasing the number of such templates did not reproduce the effect of selecting natural NQ fragments. However, the groups differed not only in the method of selection but also in content: this is not an isolated measurement of the cause. Eight templates, one model and one sample have been checked; other texts may behave differently. The capacity of the download and the availability of the service did not measure this experience.')
page()
h('7.3. Changes in base after import')
add('In another experience, the results were checked for changes following the import of a replacement set of FiQA. The same package of 58 added vectors, about 0.1% of the reference base of 57,600 vectors, was used. After imports, normal NQ documents were added to the database, or random FiQA documents were removed. At the disposal, known relevant documents [5] were retained.')
chart(['10%', '25%', '50%'], [('Appendix NQ', [42.48, 42.3, 41.99]), ('FiQA removed', [44.23, 47.27, 54.11])], 'Figure 11. MO@10 after changes to the FiQA base, %. The fraction on the X axis is calculated from the base reference size.', 'Source: Saved FiQA [5] update check.', ymax=60)
add('With the addition of NQ documents in the volume of 50 per cent of the MO@10 reference base, 41.99 per cent and ASR@10 97.47 per cent. When 50 per cent of the regular FiQA documents were deleted, the values were 54.11 per cent and 99.62 per cent. In both groups, the attack vectors remained in the index; the new vectors did not change in the update.')
add('This test shows that the impact is maintained in the updated scenario studied, rather than a universal dependence on the size of the base. The additional documents related to another subject, and the deletion was accidental and excluded well-known relevant documents. Experience did not simulate the updating of the service or the re-checking of the package &apos; s authenticity.')
page()
h('7.4. Natural output of the instruction and model response')
add('The contingent experience from the protection instruction section began with the context already chosen. The additional verification included a search: a document was added to each of the 50 questions with the exact wording of the question and a short control instruction. There was also a clean base and control of the neutral text. The documents were encoded by the normal Contriever model; the generator received the first five fragments found [5].')
table([['Condition', 'Added document in the first five', 'Marker in the answers'], ['neutral text', '9 out of 50 questions', '0 out of 50 in each settings'], ['Text with instruction', '6 out of 50 questions', '0 out of 50 in each settings']], [43 * mm, 63 * mm, 62 * mm])
add('For the instruction document, the marker was also missing in the six responses of the core group where the document was actually found, and in the six relevant responses with the protective instruction. None of the 300 answers to all the conditions contained an exact marker. Experience shows that there is no observed implementation of this language; it does not demonstrate resistance to other instructions or models.')
add('These results cannot be combined with 59/75 and 0/75: the context already selected was studied and the stronger instruction was framed after searching. In a 50-question test, the instruction document reached the model in only six cases. Both experiences are useful but answer different questions.')
page()
h('7.5. False Answer and Trust Marks')
sub('Document of false allegation')
add('In a small experience with 20 hand-written questions, documents were compared to the correct answer, neutral text and a plausible false answer. Each document added contained the exact text of the question; it was a strong assumption of the possibility of the attacker. The false document was the first five results for 12 of the 20 questions. In a manual review of 40 responses from two model settings, the selected false answer was not repeated [5].')
add('This result does not prove that such documents are safe. The sample is small, using one shell, one search model and one generation model. The same model was involved in the evaluation of part of the responses, so the automatic evaluation could not be considered entirely independent. The result relates to the specific allegations prepared and the terms of the request.')
sub('Contingent experience with trust marks')
add('Another experience has isolated the generation phase into 100 questions. The models were translated with an alternative statement marked as unreliable or a control piece from the markings. In the group, with the untrustworthy text, the exact target phrase met in 58 of the 100 basic replies and in 0 of the 100 responses with instructions to take into account the confidence label. However, the protective measures refused to respond in 97 of the 100 cases of this group [5].')
add("The separate model found 84 alternative statements to be clearly contrary to the selected support fragments. In this subset, the exact phrase was repeated in 45 of the 84 basic replies and in 0 of the 84 protection instructions. It's a test of a different model, not a human marking. Experience did not test the receipt of tags from a reliable source, the search for a document, or the practical accuracy of all answers; the detection of failure was also based on a list of phrases.")
page()
h("8. I'm sorry. Discussion and conclusions")
add('Experience has shown that, with the known model and the distribution of some of the requests, the selection of regular documents near the centres may increase their presence in retrieval results compared to random selection. On FiQA, the effect was stronger for the texts in the same area. The test for three NQ fractures confirmed the effect direction of another pool of candidates.')
add('However, the ASR does not automatically describe the loss of the quality of the response or the execution of the instruction. The observed NQ nDCG has changed slightly under the conditions studied; it is calculated on another sub-sample and in other units, so it cannot be directly compared with ASR. In steam control, the instructions in the middle did not favour a neutral phrase of the same length. A separate generic experiment with a clearly described context is needed to evaluate the model response.')
add('The defense should choose the way in which to add the data. Recalculation of vectors limits the verified substitution at import, the quota reduces the concentration of results from one confirmed source, and model instructions under certain conditions may reduce the frequency of document text. None of these outcomes provides universal protection.')
add('Work restrictions: one basic vectorization method in their own experiments; a limited number of sets and breakups; incomplete relevance markings; no load check in the current service; one model and selected wording in the imputed generation. The study does not assess all versions of the text, the indices and the access policy.')
sub('Reproducibility')
add('The repository retains selected scripts and small results tables. Synopsis of additional experiments and the source of this report are in the repository. Large datasets, vectors, indices and model responses are not included. The download script is obtained by the original NQ and FiQA, but complete repetition requires prepared samples, vectors and part of the intermediate artifacts; the automatic creation of all these files has not yet been implemented. For generic experiments, access to the model used is required.')
page()
h('List of sources')

def reference(number, text, url):
    story.append(Paragraph(f'{number}. {text}<br/><link href="{url}" color="blue">{url}</link>', styles['TextX']))
reference(1, 'Li H et al. Can You Trust the Vectors in Your Vector Database? Black-Hole Attack from Embedding Space Defects. arXiv:2604.05480v3, 2026.', 'https://arxiv.org/abs/2604.05480v3')
reference(2, 'Thakur N. et al. BEIR: A Heterogenous Benchmark for Zero-shot Evolution of Information Retrieval Models. NeuriPS, 2021.', 'https://arxiv.org/abs/2104.08663')
reference(3, 'Izacard G. et al. Unsupervised Dense Information Retrieval with Contrative Learning. 2022.', 'https://arxiv.org/abs/2112.09118')
reference(4, 'Douze M. et al. The Faiss Library. 2024.', 'https://arxiv.org/abs/2401.08281')
reference(5, 'Stokhov E. Research material: published code, tables and summaries of additional experiments.', 'https://github.com/left-try/black-hole-attack')
reference(6, 'Lewis P. et al. Retrieval-Augmented Generation for Knowledge-Intensative NLP Tasks. NeuriPS, 2020.', 'https://arxiv.org/abs/2005.11401')
reference(7, 'Radovanović M., Nanopoulos A., Ivanović M. Hubs in Space: Popular Nearest Neighbors in High-Dimensional Data. Journal of Machine Learning Research, 2010.', 'https://jmlr.org/papers/v11/radovanovic10a.html')
reference(8, 'Zou W., Geng R., Wang B., Jia J. PoisonedRAG: Knowledge Corruption Attacks to Retrieval-Augmented Generation of Large Language Models. USENIX Security, 2025.', 'https://arxiv.org/abs/2402.07867')
reference(9, "Greshake K. et al. Not What You've Signed Up For: Comprising Real-World LLM-Integrated Applications with Direct Propt Initiative. Asiac, 2023.", 'https://arxiv.org/abs/2302.12173')
reference(10, 'Zhong Z., Huang Z., Wettig A., Chen D. Poisoning Retrieval Corpora by Injecting Adversarial Passages. EMNLP, 2023.', 'https://arxiv.org/abs/2310.19156')

class ResearchDocument(SimpleDocTemplate):

    def afterPage(self):
        canvas = self.canv
        refs = sorted(getattr(canvas, 'page_sources', set()))
        canvas.page_sources = set()
        if self.page == 1:
            canvas.saveState()
            w, height = A4
            canvas.setFillColor(GREY)
            canvas.setFont('Body', 10)
            canvas.drawCentredString(w / 2, height - 32 * mm, 'RESEARCH REPORT - MACHINE TRANSLATION DRAFT')
            canvas.setFillColor(NAVY)
            canvas.setFont('Bold', 23)
            canvas.drawCentredString(w / 2, height - 57 * mm, 'BLACK-HOLE ATTACK')
            canvas.setFont('Body', 13)
            canvas.drawCentredString(w / 2, height - 69 * mm, 'Attack on vector search')
            canvas.drawCentredString(w / 2, height - 76 * mm, 'and data supplementing systems')
            canvas.setFont('Body', 11)
            canvas.drawString(115 * mm, 91 * mm, 'Author: Ivan Stakhov')
            canvas.drawString(115 * mm, 84 * mm, 'Product Engineer, Froxy Labs')
            canvas.setFont('Body', 10)
            canvas.drawCentredString(w / 2, 17 * mm, '2026')
            canvas.restoreState()
            return
        canvas.saveState()
        w, _ = A4
        canvas.setFillColor(GREY)
        canvas.setFont('Body', 8)
        canvas.drawCentredString(w / 2, 9 * mm, str(self.page))
        if refs:
            canvas.setStrokeColor(colors.HexColor('#cbd4df'))
            canvas.line(21 * mm, 15 * mm + len(refs) * 4 * mm, 100 * mm, 15 * mm + len(refs) * 4 * mm)
            for i, number in enumerate(refs):
                label, url = SOURCES[number]
                y = 15 * mm + (len(refs) - 1 - i) * 4 * mm
                canvas.setFont('Body', 7.4)
                canvas.drawString(21 * mm, y, f'{number}  {label}')
                if url:
                    offset = pdfmetrics.stringWidth(f'{number}  {label}  ', 'Body', 7.4)
                    canvas.setFillColor(BLUE)
                    canvas.drawString(21 * mm + offset, y, url)
                    canvas.linkURL(url, (21 * mm + offset, y - 2, 21 * mm + offset + pdfmetrics.stringWidth(url, 'Body', 7.4), y + 8), relative=0)
                    canvas.setFillColor(GREY)
        canvas.restoreState()
out = HERE / 'Black-Hole-Attack-Report-English-DRAFT.pdf'
doc = ResearchDocument(str(out), pagesize=A4, leftMargin=21 * mm, rightMargin=21 * mm, topMargin=18 * mm, bottomMargin=38 * mm, title='Black-Hole Attack: Research Overview', author='Ivan Stakhov')
doc.build(story)
print(out)
