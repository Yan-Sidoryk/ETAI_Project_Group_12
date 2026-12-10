"""Regenerate the report's vector timeline: .venv/bin/python Report/Graphics/generate_train_test_gap.py."""
from pathlib import Path
from datetime import datetime, timedelta
import csv
import tempfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[2]
def purchase_dates(name):
    with (ROOT / 'data' / name).open() as source:
        return [datetime.fromisoformat(row['purchase_date']) for row in csv.DictReader(source)
                if row['purchase_date']]
train, test = purchase_dates('train.csv'), purchase_dates('test.csv')
t0, t1, s0, s1 = min(train), max(train), min(test), max(test)
window_end = t1 + timedelta(days=90)
gap = (s0 - t1).days
assert gap == 98 and (s0 - window_end).days == 8

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral'],
                     'font.size': 9, 'axes.labelsize': 9, 'pdf.fonttype': 42,
                     'ps.fonttype': 42, 'axes.linewidth': .6})
blue, orange, ink, gray = '#315F7D', '#B46A34', '#263238', '#69747B'
fig, (a, b) = plt.subplots(2, 1, figsize=(7.1, 3.65),
                            gridspec_kw={'height_ratios': [1, 1.05]})
fig.subplots_adjust(left=.16, right=.965, top=.88, bottom=.16, hspace=.94)

# A: calendar time is proportional; purchase coverage is shown on separate rows.
a.set_title('A   Purchase coverage', loc='left', fontweight='bold', pad=20, color=ink)
for lo, hi, y, color in [(t0,t1,.66,blue),(s0,s1,.15,orange)]:
    lo_n, hi_n = mdates.date2num(lo), mdates.date2num(hi)
    a.add_patch(Rectangle((lo_n,y-.075), hi_n-lo_n,.15,facecolor=color,edgecolor=color,lw=.6))
    a.vlines([lo_n,hi_n],y-.12,y+.12,color=color,lw=.8)
a.text(t0,.86,t0.strftime('%d %b %Y').lstrip('0'),ha='left',color=gray,fontsize=8)
a.text(t1,.86,t1.strftime('%d %b %Y').lstrip('0'),ha='right',color=gray,fontsize=8)
a.text(s0,.35,s0.strftime('%d %b %Y').lstrip('0'),ha='right',color=gray,fontsize=8)
a.text(s1,-.07,s1.strftime('%d %b %Y').lstrip('0'),ha='right',color=gray,fontsize=8)
a.set_yticks([.66,.15], ['Training\n6,534 purchases','Test\n986 purchases'])
a.tick_params(axis='y',length=0,pad=10,labelsize=8)
a.set_ylim(-.19,1.04)
a.set_xlim(t0-timedelta(days=55),s1+timedelta(days=65))
a.xaxis.set_major_locator(mdates.YearLocator(2))
a.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
a.tick_params(axis='x',length=3,color=gray,labelsize=8,pad=4)
a.grid(axis='x',color='#DDE1E4',lw=.5)
a.set_axisbelow(True)
for side in ['top','left','right']: a.spines[side].set_visible(False)
a.spines['bottom'].set_color(gray)

# B: elapsed days are also proportional, expanding the boundary interval.
b.set_title('B   Training–test boundary (expanded)',loc='left',fontweight='bold',pad=19,color=ink)
b.add_patch(Rectangle((0,.41),90,.30,facecolor='#DCE7EF',edgecolor=blue,lw=.7))
b.add_patch(Rectangle((90,.41),gap-90,.30,facecolor='#F4F4F4',edgecolor=gray,hatch='///',lw=.6))
b.text(45,.56,'Final training purchase: 90-day outcome window',ha='center',va='center',fontsize=8.5,color=ink)
for x,color in [(0,blue),(90,gray),(gap,orange)]:
    b.vlines(x,0,.79,color=color,lw=.7,linestyles='--')
b.text(90,.83,'16 May 2025',ha='right',va='bottom',fontsize=8,color=gray)
b.text(gap,.83,'24 May 2025',ha='left',va='bottom',fontsize=8,color=orange)
b.annotate('8 days',xy=(94,.41),xytext=(105,.20),ha='left',va='center',fontsize=8,
           color=gray,arrowprops={'arrowstyle':'-','color':gray,'lw':.6,'connectionstyle':'angle,angleA=0,angleB=90,rad=0'})
b.hlines(1.16,0,gap,color=ink,lw=.65)
b.vlines([0,gap],1.10,1.22,color=ink,lw=.65)
b.text(gap/2,1.16,'98-day separation',ha='center',va='center',fontsize=8.5,color=ink,
       bbox={'facecolor':'white','edgecolor':'none','pad':3})
b.set_xlim(-1,116);b.set_ylim(0,1.29)
b.set_xticks([0,30,60,90,98]);b.set_yticks([])
b.tick_params(axis='x',length=3,color=gray,labelsize=8,pad=4)
b.set_xlabel('Days since final training purchase (15 February 2025)',labelpad=7)
for side in ['top','left','right']: b.spines[side].set_visible(False)
b.spines['bottom'].set_color(gray)
out=ROOT/'Report'/'Graphics'/'train_test_gap.pdf'
fig.savefig(out,facecolor='white')
preview=Path(tempfile.gettempdir())/'etai-train-test-gap.png'
preview.parent.mkdir(parents=True,exist_ok=True)
fig.savefig(preview,dpi=200,facecolor='white')
print(out)
