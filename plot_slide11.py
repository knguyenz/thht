"""Render slide 11 BER and BLER from a completed single-case simulation CSV."""
import argparse
import csv
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from scipy.special import erfc

SCHEMES=('LDPC','LTE Turbo','Uncoded')
COLORS=('#17658a','#c26925','#33865b')
MARKERS=('o','s','^')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=Path(__file__).parent/'results'/'demo1'/'demo1_summary.csv')
    parser.add_argument('--output',type=Path,default=None)
    args=parser.parse_args()
    args.output = args.output or args.source.parent
    with args.source.open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    config=json.loads(args.source.with_name('demo1_config.json').read_text(encoding='utf-8'))
    for row in rows:
        row['payload_bits']=config['A']
        row['target_rate']=config['target_rate']
        for key in ('payload_bits','blocks','block_errors','bit_errors'):
            row[key]=int(row[key])
        for key in ('target_rate','ebn0_db','ber','bler','bler_ci95_low','bler_ci95_high'):
            row[key]=float(row[key])
        row['zero_error_upper95']=float(row['zero_error_upper95']) if row['zero_error_upper95'] else None
    assert len(rows)==27
    assert all(row['blocks']==200 for row in rows)
    assert {row['ebn0_db'] for row in rows}=={i/4 for i in range(9)}
    args.output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],
        'mathtext.fontset':'stix','font.size':12.5,'axes.titlesize':13,
        'axes.labelsize':13,'xtick.labelsize':11,'ytick.labelsize':11,
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.8,
        'svg.fonttype':'none','savefig.facecolor':'white'})
    figures=[]
    def select(A,R,scheme):
        chosen=sorted([r for r in rows if r['payload_bits']==A
                       and r['target_rate']==R and r['scheme']==scheme],key=lambda r:r['ebn0_db'])
        assert len(chosen)==9
        return chosen
    def draw(ax,chosen,metric,color,marker):
        x=np.array([r['ebn0_db'] for r in chosen])
        y=np.array([r[metric] for r in chosen])
        measured=y>0
        ax.plot(x,np.where(measured,y,np.nan),color=color,marker=marker,
                ms=4.5,lw=1.6,mew=.8)
        if metric=='bler':
            lo=np.array([r['bler_ci95_low'] for r in chosen])
            hi=np.array([r['bler_ci95_high'] for r in chosen])
            ax.fill_between(x,lo,hi,where=measured,color=color,alpha=.10,lw=0)
            if np.any(~measured):
                ax.scatter(x[~measured],[r['zero_error_upper95'] for r in chosen if r['bler']==0],
                           marker='v',facecolors='none',edgecolors=color,
                           s={'o':95,'s':53,'^':22}[marker],lw=1.3,zorder=4)
        elif np.any(~measured):
            ax.scatter(x[~measured],np.full(np.count_nonzero(~measured),1.5e-6),
                       marker='x',color=color,s={'o':70,'s':25,'^':12}[marker],lw=1.3,zorder=4)
    def setup(ax,title,metric):
        ax.set_title(title,pad=10)
        ax.set(xlabel=r'$E_b/N_0$ (dB, per payload bit)',ylabel='Payload '+metric.upper(),
               yscale='log',xlim=(-.04,2.04),ylim=(8e-7,.24) if metric=='ber' else (.002,1.15))
        ax.set_xticks(np.arange(9)/4)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value,pos:f'{value:g}'))
        ax.grid(which='major',color='#d9dfe3',alpha=.8,lw=.55)
        ax.tick_params(which='both',direction='out')
    def save(fig,stem,title,labels,colors,markers,note):
        fig.suptitle(title,fontsize=15,y=.98)
        handles=[Line2D([0],[0],color=c,marker=m,lw=1.6,ms=4.5,label=label)
                 for label,c,m in zip(labels,colors,markers)]
        fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.064),
                   ncol=3,frameon=False,fontsize=11.5,handlelength=2.2,columnspacing=2)
        fig.text(.5,.018,note,ha='center',va='bottom',fontsize=9.5)
        fig.subplots_adjust(left=.09,right=.985,bottom=.27,top=.84,wspace=.28)
        for extension in ('png','svg'):
            fig.savefig(args.output/(stem+'.'+extension),dpi=300)
        figures.append(dict(file=stem,panel_limits=[list(a.get_ylim()) for a in fig.axes]))
        plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(9.6,4.6))
    colors=(COLORS[0],COLORS[1],'#737a80')
    for ax,metric,title in zip(axes,('ber','bler'),('(a) Bit error rate','(b) Block error rate')):
        for name,color,marker in zip(SCHEMES,colors,MARKERS):
            draw(ax,select(2048,.5,name),metric,color,marker)
        setup(ax,title,metric)
    grid=np.linspace(0,2,200)
    axes[0].plot(grid,.5*erfc(np.sqrt(10**(grid/10))),':',color='#40464a',lw=1.1)
    # Baseline's BER at low Eb/N0 is allowed to exceed 0.2; no clipping.
    peak=max(r['ber'] for r in rows if r['payload_bits']==2048 and r['target_rate']==.5)
    assert peak < axes[0].get_ylim()[1]
    save(fig,'slide11_BER_BLER','Coding performance: A = 2048 bits, coded R = 1/2',
         SCHEMES,colors,MARKERS,
         '200 blocks/point. Dotted: uncoded BER theory. x: zero observed BER. Open v: zero-block-error 95% upper bound.')

    provenance={'source_csv':str(args.source.resolve()),'source_csv_sha256':hashlib.sha256(args.source.read_bytes()).hexdigest(),'blocks_per_point':200,'payload_bits':config['A'],'target_rate':config['target_rate'],'zero_ber_marker':'x at plotting floor 1.5e-6','zero_bler_marker':'open downward triangle at one-sided 95% upper confidence bound'}
    (args.output/'slide11_figure_provenance.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    print('Saved:',args.output/'slide11_BER_BLER.png')

if __name__=='__main__':
    main()
