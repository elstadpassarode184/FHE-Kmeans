import csv
from pathlib import Path

from reportlab.lib import colors
from fonts import register_fonts
from reportlab.pdfgen import canvas

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
FIG = HERE.parent / "figures"
INK=colors.HexColor('#192c39')
MUTED=colors.HexColor('#455969')
GRID=colors.HexColor('#c7d1d6')
BLUE=colors.HexColor('#25617e')
PALE=colors.HexColor('#bccdd2')
ORDER=['iris','wine','breast_cancer','twodiamonds']
NAMES=['Iris','Wine','Breast Cancer','TwoDiamonds']


def records(name):
    with (DATA/name).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def label(can,x,y,text,size=9,anchor='left',ink=INK,face='FigureSans'):
    can.setFont(face,size)
    can.setFillColor(ink)
    getattr(can,{'left':'drawString','middle':'drawCentredString','right':'drawRightString'}[anchor])(x,y,text)


def line(can,x,y,x1,y1,color=GRID,width=.5):
    can.setStrokeColor(color)
    can.setLineWidth(width)
    can.line(x,y,x1,y1)


def backend_plot():
    can=canvas.Canvas(str(FIG/'backend_phase1.pdf'),pagesize=(500,177),invariant=1, initialFontName='FigureSans')
    can.setTitle('Training and full-process speedups on matched backends')
    label(can,9,161,'Speedup (mean CPU time / mean GPU time)',10)
    for x,c,title in [(270,BLUE,'Five-iteration training'),(402,PALE,'Full process')]:
        can.setFillColor(c)
        can.rect(x,161,12,7,stroke=0,fill=1)
        label(can,x+17,160,title,9)
    baseline=25
    scale=1.55
    for tick in range(0,81,20):
        y=baseline+scale*tick
        label(can,28,y-2.6,str(tick),8,'right',MUTED,'FigureSans')
        line(can,33,y,495,y,GRID if tick else MUTED,.5 if tick else .85)
    data = records('backend.csv')
    if [r['dataset'] for r in data] != ORDER[:3]:
        raise ValueError('Unexpected backend dataset order')
    for i,r in enumerate(data):
        x=110+153*i
        for dx,k,c in [(-15,'train_ratio',BLUE),(15,'process_ratio',PALE)]:
            v=float(r[k])
            can.setFillColor(c)
            can.rect(x+dx-12,baseline,24,v*scale,stroke=0,fill=1)
            label(can,x+dx,baseline+v*scale+3.5,f'{v:.2f}',8.5,'middle',INK,'FigureSans')
        label(can,x,9,NAMES[i],9.4,'middle',INK,'FigureSans')
    can.showPage()
    can.save()


if __name__ == '__main__':
    register_fonts()
    FIG.mkdir(exist_ok=True)
    backend_plot()
