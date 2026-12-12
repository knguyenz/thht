"""Scientific figures from saved per-configuration simulation measurements."""
from pathlib import Path
from fractions import Fraction
import numpy as np
from scipy.special import erfc

COLORS = {'LDPC':'#17658a','LTE Turbo':'#c36a25','Uncoded':'#6d747b'}


def plot_sweep(output, records, payloads, rates, blocks):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    output = Path(output)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'svg.fonttype':'none'})
    for metric in ('bler','ber'):
        bler_points=[float(r['bler']) if r['bler'] else float(r['zero_error_upper95'])
                     for r in records]
        bler_floor=min(.002,min(bler_points)*.4)
        positive_ber=[float(r['ber']) for r in records if r['ber']>0]
        ber_floor=min(7e-7,min(positive_ber)*.4) if positive_ber else 7e-7
        ber_ceiling=min(1.05,max(.2,max(positive_ber,default=0.)*1.15))
        fig, axes = plt.subplots(len(payloads),len(rates),squeeze=False,
                                  figsize=(5*len(rates),3.45*len(payloads)),
                                  sharex=True,sharey=True)
        for i,A in enumerate(payloads):
            for j,rate in enumerate(rates):
                ax=axes[i,j]
                selected=[r for r in records if r['payload_bits']==A and r['target_rate']==rate]
                for name,color in COLORS.items():
                    rows=sorted((r for r in selected if r['scheme']==name),key=lambda r:r['ebn0_db'])
                    x=np.array([r['ebn0_db'] for r in rows])
                    y=np.array([r[metric] for r in rows])
                    measured=y>0
                    ax.plot(x,np.where(measured,y,np.nan),'o-',color=color,ms=4,lw=1.5,label=name)
                    if metric=='bler':
                        low=np.array([r['bler_ci95_low'] for r in rows])
                        high=np.array([r['bler_ci95_high'] for r in rows])
                        ax.fill_between(x,low,high,where=measured,color=color,alpha=.12)
                        if np.any(~measured):
                            ax.scatter(x[~measured],[r['zero_error_upper95'] for r in rows if r['bler']==0],
                                       marker='v',facecolors='none',edgecolors=color,s=45,zorder=4)
                    elif np.any(~measured):
                        # Zero observed BER is a count, not a bit-independent confidence bound.
                        ax.scatter(x[~measured],np.full(np.count_nonzero(~measured),ber_floor*1.5),
                                   marker='x',color=color,s=22,zorder=4)
                if len(x):
                    grid=np.linspace(float(min(x)),float(max(x)),100) if len(x)>1 else x
                    pb=.5*erfc(np.sqrt(10**(grid/10)))
                    theoretical=pb if metric=='ber' else -np.expm1(A*np.log1p(-pb))
                    ax.plot(grid,theoretical,':',color='#222222',lw=1.5,label='Uncoded theory')
                ax.set_title(f'A = {A:,} bits  |  coded target R = {Fraction(rate).limit_denominator(1000)}',
                             loc='left',fontsize=10,fontweight='bold')
                ax.set_yscale('log')
                ax.set_ylim((bler_floor,1.2) if metric=='bler' else (ber_floor,ber_ceiling))
                ax.set_xticks([0,.5,1,1.5,2])
                ax.grid(which='major',alpha=.22)
                if i==len(payloads)-1:
                    ax.set_xlabel(r'$E_b/N_0$ (dB, per payload bit)')
                if j==0:
                    ax.set_ylabel('Payload '+metric.upper())
        handles=[Line2D([0],[0],marker='o',color=c,label=n) for n,c in COLORS.items()]
        handles.append(Line2D([0],[0],ls=':',color='#222222',label='Uncoded AWGN theory'))
        if metric=='bler':
            handles.append(Line2D([0],[0],marker='v',ls='',mfc='none',color='#555555',
                                  label='0 block errors: one-sided 95% upper bound'))
        else:
            handles.append(Line2D([0],[0],marker='x',ls='',color='#555555',
                                  label='0 bit errors observed (shown at plot floor)'))
        fig.legend(handles=handles,loc='lower center',ncol=3,frameon=False,fontsize=9)
        fig.suptitle(f'NR LDPC vs LTE Turbo vs uncoded QPSK | {metric.upper()}\n'
                     f'Fixed-sample pilot: AWGN, RV0, {blocks} blocks/point; LDPC: NMS (20 max), Turbo: max-log-MAP (6)',
                     fontsize=14,y=.99)
        fig.tight_layout(rect=(0,.075,1,.94))
        for extension in ('png','svg'):
            fig.savefig(output/f'demo1_sweep_{metric}.{extension}',dpi=190)
        plt.close(fig)
