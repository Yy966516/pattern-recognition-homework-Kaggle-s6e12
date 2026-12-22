"""Shared semantic colours and paper figure formatting (no data changes)."""
from pathlib import Path
import string
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

MODELS = dict(LogisticRegression='#D15354', GaussianNB='#BFC7E5', SVM='#5E82A2',
              MLP='#5094D5', LightGBM='#E8B86C', CatBoost='#F9AD95', XGBoost='#ABD8E5')
VERSIONS = dict(zip(['v001','v002','v003','v004','v005','v006','v007','v008','v009'],
                    ['#D15354','#7EB6D5','#BDE2ED','#F0FAD9','#FEEAA1','#FCB567','#E6A6C9','#7FC8B8','#B39DDB']))
FEATURES = dict(zip(['raw','raw_plus_stair','raw_plus_stair_plus_TE'],
                    ['#C68DC0','#C2E0EE','#DBC8ED']))
FUSIONS = dict(probability='#5F89B1', percentile='#C5E9E3', normal='#F2DADA')
CLASSES = {0:'#0072B2', 1:'#D55E00'}  # Okabe–Ito categorical colours
GRAY = '#777777'
CORRELATION = LinearSegmentedColormap.from_list('paper_correlation',['#2166AC','#F7F7F7','#B2182B'])
SHAP = LinearSegmentedColormap.from_list('paper_shap',['#2166AC','#F7F7F7','#B2182B'])
SEQUENTIAL = LinearSegmentedColormap.from_list('paper_count',['#F7FBFF','#08306B'])


def model_color(name):
    low=name.lower()
    if low.startswith(('selected','ensemble')):return VERSIONS['v002']
    for prefix,family in [('lgb','LightGBM'),('cat','CatBoost'),('xgb','XGBoost'),
                          ('spline','LogisticRegression'),('glm','LogisticRegression'),
                          ('net','MLP'),('raw_stair','LightGBM'),('value_te','LightGBM')]:
        if low.startswith(prefix):return MODELS[family]
    if 'svm' in low:return MODELS['SVM']
    return MODELS.get(name,GRAY)


def setup():
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],
        'axes.unicode_minus':False,'font.size':10,'axes.labelsize':10,
        'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.9,
        'xtick.direction':'in','ytick.direction':'in','lines.linewidth':2,
        'lines.markersize':5,'figure.facecolor':'white','savefig.facecolor':'white',
        'svg.fonttype':'none','pdf.fonttype':42})


def finish(fig, path, formats=('png','svg','pdf')):
    """Move panel titles underneath, use inward ticks and butt-capped spines."""
    setup()
    axes=[a for a in fig.axes if a.get_label()!='<colorbar>' and a.get_visible()]
    if getattr(fig,'_suptitle',None):fig._suptitle.set_visible(False)
    captions=[]
    for i,ax in enumerate(axes):
        title=ax.get_title()
        ax.set_title('')
        if title:
            ax.set_xlabel(ax.get_xlabel(),fontsize=10)
            # Caption location is measured after tick labels and axis labels exist.
        ax.tick_params(axis='both',which='both',direction='in',labelsize=9)
        ax.xaxis.label.set_fontsize(10);ax.yaxis.label.set_fontsize(10)
        for side in ['bottom','left']:
            ax.spines[side].set_capstyle('butt')
            ax.spines[side].set_position(('outward',0))
        ax.spines[['top','right']].set_visible(False)
        ax._paper_title=title
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    rows={}
    for ax in axes:
        key=round(ax.get_position().y0,3)
        rows[key]=min(rows.get(key,float('inf')),ax.get_tightbbox(renderer).y0)
    for i,ax in enumerate(axes):
        if not ax._paper_title:continue
        box=ax.get_tightbbox(renderer)
        y=ax.transAxes.inverted().transform((box.x0,rows[round(ax.get_position().y0,3)]))[1]
        caption=ax.text(.5,y-.065,f'({string.ascii_lowercase[i]}) {ax._paper_title}',
            transform=ax.transAxes,ha='center',va='top',fontsize=12,fontweight='bold',
            clip_on=False)
        captions.append((ax,caption))
    if fig.get_layout_engine() is not None:fig.set_layout_engine(None)
    fig.tight_layout(h_pad=3.4,w_pad=2.5,pad=1.4)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    row_bottom={}
    for ax,caption in captions:
        spec=ax.get_subplotspec()
        row=spec.rowspan.start if spec is not None else round(ax.get_position().y0,2)
        top=caption.get_window_extent(renderer).y1
        row_bottom[row]=min(row_bottom.get(row,float('inf')),top)
    for ax,caption in captions:
        spec=ax.get_subplotspec()
        row=spec.rowspan.start if spec is not None else round(ax.get_position().y0,2)
        x=fig.transFigure.inverted().transform(ax.transAxes.transform((.5,0)))[0]
        y=fig.transFigure.inverted().transform((0,row_bottom[row]))[1]
        caption.set_transform(fig.transFigure);caption.set_position((x,y))
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    for ext in formats:fig.savefig(path.with_suffix('.'+ext),dpi=300,bbox_inches='tight',pad_inches=.16)
    plt.close(fig)


setup()
