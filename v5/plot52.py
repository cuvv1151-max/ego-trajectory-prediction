"""Plot the full error histories with a common Y axis for both variants."""
import csv
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from v5.paired52 import ROOT, SCENES, ATE


def plot():
    with (ROOT/'paired.csv').open() as f:
        rows={(r['scene'],r['arm']):r for r in csv.DictReader(f)}
    decision=json.loads((ROOT/'decision.json').read_text())
    fig,axes=plt.subplots(2,2,figsize=(12,7),sharey=True)
    fig.subplots_adjust(top=.79,bottom=.11,left=.075,right=.98,hspace=.46,wspace=.12)
    fig.text(.075,.92,'V5.2    /    LiDAR odometry drift',fontsize=19,weight='bold',color='#132941')
    fig.text(.075,.865,'First-pose alignment    •    3D position error in metres    •    nuScenes part 01',color='#4c6476',fontsize=11)
    titles=['Parking exit','Left turn','Following a bus','Wait and turn right']
    for ax,s,title in zip(axes.flat,SCENES,titles):
        times,base,wide=np.loadtxt(ROOT/s/'errors.csv',skiprows=1,delimiter=',').T
        for arm,values,color,style in [('base',base,'#166493','-'),('wide',wide,'#cc5419','--')]:
            ax.plot(times,values,color=color,ls=style,lw=2,label=f"{arm.title()}   {float(rows[s,arm][ATE]):.3f} m")
        ax.set_title(s+'    /    '+title,loc='left',weight='bold',fontsize=11)
        ax.set_xlim(0,20)
        ax.set_xticks(range(0,21,5))
        ax.grid(axis='y',alpha=.18)
        ax.spines[['top','right']].set_visible(False)
        ax.legend(loc='upper left',title='ATE RMSE',frameon=False,fontsize=9,title_fontsize=9)
    axes[0,0].set_ylim(bottom=0)
    fig.supxlabel('Time (s)',fontsize=10,y=.025)
    fig.supylabel('3D error (m)',fontsize=10,x=.015,y=.45)
    fig.text(.97,.92,'Lower ATE with wide anchors    '+str(decision['ate_wins'])+' / 4',ha='right',fontsize=11)
    fig.savefig(ROOT/'drift.png',dpi=125)
    plt.close(fig)


if __name__=='__main__':
    plot()
