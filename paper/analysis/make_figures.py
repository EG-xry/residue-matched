"""Draw Figures 1 to 5 and S1 to S3 in the colours of the paper.

    python3 analysis/make_figures.py

a4_figures.py supplies the data, panel positions, category order, sampling seeds, symbols
and estimates. Only display attributes change here. Files go to figures/.
"""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
FIG = BASE / 'figures'
FIG.mkdir(exist_ok=True)
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
import a4_figures as plots
from matplotlib.patches import FancyBboxPatch

ORDER = ('1','2','3','4','5','S1','S2','S3')
TAB = '#1B395B'
NAVY, MID, SKY, LIGHT = '#08306B', '#2172B4', '#4292C5', '#9DCAE1'
TEAL, GOLD = '#00B0BF', '#C89A38'
DARK_TEAL, DARK_GOLD = '#0A7A85', '#A38137'
GREY, TEXT = '#9AA4AD', '#121C24'
STROKE = {TEAL:DARK_TEAL, GOLD:DARK_GOLD, SKY:MID, LIGHT:MID, GREY:'#667787'}
original_save, original_interval, original_key = plots.save, plots.interval, plots.key
original_bars = plots.call_bars

def panel(fig, left, top, letter, title):
    width, height = fig.get_size_inches()*72
    # The tabs, including their rounded corners, occupy the original letter gutter.
    x, y = left-1.3, top-1.7
    w, h = 14.6, 12.8
    tab = FancyBboxPatch((x,height-y-h),w,h,boxstyle='round,pad=0,rounding_size=1.5',
                         transform=plots.mpl.transforms.Affine2D().scale(1/72) + fig.dpi_scale_trans,
                         linewidth=0,facecolor=TAB)
    fig.add_artist(tab)
    fig.text((x+w/2)/width,1-(y+h/2)/height,letter,weight='bold',fontsize=9.1,
             color='white',ha='center',va='center')
    fig.text((left+17.5)/width,1-(top+8.6)/height,title,color=TEXT,weight='bold',fontsize=9.5)

def edge(colour):
    return STROKE.get(colour,colour)

def interval(ax, estimate, y, colour, marker, filled, size=3.9):
    original_interval(ax, estimate, y, edge(colour), marker, filled, size)
    if filled:
        ax.lines[-1].set_markerfacecolor(colour)

def key(label, colour, shape, filled=True, line=True):
    item = original_key(label,edge(colour),shape,filled,line)
    if filled:
        item.set_markerfacecolor(colour)
    return item

def bars(ax,rows,labels,annotate=False):
    original_bars(ax,rows,labels,annotate)
    # Teal and gold both need dark numbers at this size.
    for mark in ax.texts:
        mark.set_color(TEXT)

def save(fig,number):
    if number == 'S1':
        ax = fig.axes[0]
        im = ax.images[0]
        im.set_cmap('Blues')
        for t in ax.texts:
            x,y = map(int,t.get_position())
            rgb = np.asarray(im.cmap(im.norm(im.get_array()[y,x]))[:3])
            lum = np.dot(np.where(rgb <= .04045,rgb/12.92,((rgb+.055)/1.055)**2.4),[.2126,.7152,.0722])
            t.set_color('white' if lum < .179 else 'black')
    if number == 'S3':
        for bar in fig.axes[-1].patches:
            bar.set_facecolor(LIGHT)
    if number == 5:
        # The neutrality comparator uses a blue square in B, distinct from
        # the normal biological class shown in the KCNQ4 assay figures.
        for ax in fig.axes[-2:]:
            for line in ax.lines:
                if line.get_color()==edge(GREY):
                    line.set_color(MID)
                    if line.get_marker()=='s':
                        line.set_markerfacecolor(LIGHT)
                        line.set_markeredgecolor(MID)
        mark=fig.legends[-1].get_lines()[0]
        mark.set_color(MID)
        mark.set_markeredgecolor(MID)
        mark.set_markerfacecolor(LIGHT)
    original_save(fig,number)

def render():
    plots.OUT = FIG
    old = {plots.GAIN:GOLD,plots.LOSS:TEAL,plots.NORMAL:GREY}
    plots.CLASSES = [(k,a,old[c],m,f) for k,a,c,m,f in plots.CLASSES]
    plots.CALLS = [(k,a,old[c]) for k,a,c in plots.CALLS]
    plots.GAIN,plots.LOSS,plots.NORMAL = GOLD,TEAL,GREY
    plots.INK,plots.RULE = TAB,'#AAB6C1'
    plots.ALPHA,plots.FOLD,plots.INTERFACE = NAVY,SKY,NAVY
    plots.panel,plots.key,plots.interval = panel,key,interval
    plots.call_bars,plots.save = bars,save
    plots.mpl.rcParams.update({'text.color':TEXT,'axes.edgecolor':TEXT,
                               'xtick.color':TEXT,'ytick.color':TEXT,'axes.labelcolor':TEXT})
    for draw in (plots.fig3,plots.fig4,plots.permutation,plots.fig5,plots.replication,plots.fig1,plots.fig2,plots.fig6):
        try:
            draw()
        except FileNotFoundError as missing:   # a per variant table that is not in the repository
            print(f'skipped {draw.__name__}: {missing.filename} is not here')


if __name__ == '__main__':
    render()
