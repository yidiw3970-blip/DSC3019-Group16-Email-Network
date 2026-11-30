"""Reproduce RQ1 statistics, plotting data and figures from the bundled SNAP files.

Run from any directory: python reproduce_rq1.py
Requires numpy, pandas, matplotlib and networkx. No network access is used.
"""
from pathlib import Path
import csv, gzip, json, random, platform
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx

ROOT = Path(__file__).resolve().parents[2]
RAW, CLEAN, OUT, FIG = [ROOT/p for p in
 ['data/raw','data/processed','results/rq1','figures/rq1']]
for p in [CLEAN, OUT, FIG]: p.mkdir(parents=True, exist_ok=True)

def read_pairs(filename):
    with gzip.open(RAW/filename, 'rt') as stream:
        return [tuple(map(int,line.split())) for line in stream
                if line.strip() and not line.startswith('#')]

raw = read_pairs('email-Eu-core.txt.gz')
nodes = pd.DataFrame(read_pairs('email-Eu-core-department-labels.txt.gz'),
                     columns=['node','department']).sort_values('node')
clean = sorted({(u,v) for u,v in raw if u != v})
edges = pd.DataFrame(clean,columns=['source','target'])
nodes.to_csv(CLEAN/'nodes.csv',index=False)
edges.to_csv(CLEAN/'edges.csv',index=False)
assert nodes.node.tolist() == list(range(len(nodes)))
assert set(edges.source).union(edges.target).issubset(set(nodes.node))
labels = nodes.department.to_numpy(); src=edges.source.to_numpy(); dst=edges.target.to_numpy()
D=int(nodes.department.nunique()); M=len(edges)

def mixing(lab):
    return np.bincount(lab[src]*D+lab[dst],minlength=D*D).reshape(D,D)

def assortativity(lab):
    e=mixing(lab)/M
    q=e.sum(0)@e.sum(1)
    return (np.trace(e)-q)/(1-q)

counts=mixing(labels); within=int(np.trace(counts)); observed=float(assortativity(labels))
rng=random.Random(3019); null=[]
for _ in range(1000):
    shuffled=labels.tolist()  # Restart from the original label vector each time.
    rng.shuffle(shuffled)
    null.append(float(assortativity(np.asarray(shuffled))))
null=np.asarray(null); k=int((null>=observed).sum()); lo,hi=np.quantile(null,[.025,.975])
isolates=sorted(set(nodes.node)-set(src)-set(dst))
stats={
 'raw_edges':len(raw),'removed_self_loops':sum(u==v for u,v in raw),
 'nodes':len(nodes),'departments':D,'isolates':len(isolates),'edges':M,
 'within':within,'between':M-within,'within_fraction':within/M,
 'between_fraction':1-within/M,'observed_r':observed,
 'edge_end_expected_fraction':float((counts/M).sum(0)@(counts/M).sum(1)),
 'null_mean':float(null.mean()),'null_sd':float(null.std(ddof=1)),
 'null_q025':float(lo),'null_q975':float(hi),'null_min':float(null.min()),
 'null_max':float(null.max()),'exceedances':k,'permutations':len(null),
 'seed':3019,'p_upper':(k+1)/(len(null)+1)}
cross=counts.copy(); np.fill_diagonal(cross,0)
cut=float(np.quantile(cross[cross>0],.90)); sizes=np.bincount(labels,minlength=D)
stats.update(display_threshold=cut,displayed_dept_pairs=int((cross>=cut).sum()),
             all_cross_dept_pairs=int((cross>0).sum()))
expected=json.loads((OUT/'verified_statistics.json').read_text())
for key in ['nodes','departments','edges','within','between','exceedances','permutations']:
    assert stats[key]==expected[key],(key,stats[key],expected[key])
for key in ['observed_r','null_mean','null_sd','null_q025','null_q975','p_upper']:
    assert abs(stats[key]-expected[key])<1e-12,(key,stats[key],expected[key])
(OUT/'recomputed_statistics.json').write_text(json.dumps(stats,indent=2))
pd.DataFrame({'permutation':np.arange(1,1001),'assortativity_r':null}).to_csv(OUT/'permutation_values.csv',index=False)
pd.DataFrame({'department':range(D),'members':sizes}).to_csv(OUT/'department_sizes.csv',index=False)
pd.DataFrame(counts,index=range(D),columns=range(D)).rename_axis('source_department').to_csv(OUT/'department_mixing_counts.csv')
pd.DataFrame([{'source_department':i,'target_department':j,'member_ties':int(cross[i,j]),
 'displayed_in_network_figure':bool(cross[i,j]>=cut)} for i in range(D) for j in range(D)
 if cross[i,j]>0]).to_csv(OUT/'department_pairs.csv',index=False)
pd.DataFrame({'category':['Within department','Across departments'],
 'ties':[within,M-within],'fraction':[within/M,1-within/M]}).to_csv(OUT/'tie_composition.csv',index=False)
pd.DataFrame({'member_id':isolates}).to_csv(OUT/'isolated_members.csv',index=False)

BG='#F8F6F3'; INK='#262117'; TEAL='#28655F'; GREY='#81959B'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':INK,'axes.labelcolor':INK,
                     'xtick.color':INK,'ytick.color':INK,'font.size':18,'savefig.facecolor':BG,
                     'svg.fonttype':'none'})
G=nx.DiGraph(); G.add_nodes_from(range(D))
for i,j in zip(*np.where(cross>=cut)):G.add_edge(int(i),int(j),weight=int(cross[i,j]))
pos=nx.circular_layout(G)
pd.DataFrame([{'department':i,'x':float(pos[i][0]),'y':float(pos[i][1])} for i in range(D)]).to_csv(OUT/'network_layout.csv',index=False)
fig,ax=plt.subplots(figsize=(9.2,8.1),dpi=165,facecolor=BG);ax.set_facecolor(BG)
nx.draw_networkx_edges(G,pos,ax=ax,edge_color='#798D8F',alpha=.30,
 width=[.35+1.7*G[u][v]['weight']/cross.max() for u,v in G.edges],
 arrows=True,arrowsize=9,connectionstyle='arc3,rad=0.05',node_size=sizes*21,
 min_source_margin=2,min_target_margin=2)
nx.draw_networkx_nodes(G,pos,ax=ax,node_size=sizes*21,node_color=TEAL,alpha=.94,edgecolors=BG,linewidths=1.7)
ax.margins(.13);ax.axis('off');fig.subplots_adjust(0,0,1,1)
for ext in ['png','svg']: fig.savefig(FIG/f'department_network.{ext}',dpi=165)
plt.close(fig)

fig,ax=plt.subplots(figsize=(16,5),dpi=150,facecolor=BG);ax.set_facecolor(BG)
f=within/M
ax.barh(.5,f,left=0,height=.28,color=TEAL)
ax.barh(.5,1-f,left=f,height=.28,color=GREY)
ax.text(0,.84,'Within department',fontsize=23,color=TEAL,weight='bold')
ax.text(f+.04,.84,'Across departments',fontsize=23,color=GREY,weight='bold')
for x,pct,count in [(f/2,100*f,within),(f+(1-f)/2,100*(1-f),M-within)]:
    ax.text(x,.5,f'{pct:.1f}%',ha='center',va='center',color='white',fontsize=32,weight='bold')
    ax.text(x,.2,f'{count:,} ties',ha='center',fontsize=23)
ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
fig.subplots_adjust(left=.03,right=.97,bottom=.02,top=.96)
for ext in ['png','svg']:fig.savefig(FIG/f'tie_composition.{ext}')
plt.close(fig)

fig,ax=plt.subplots(figsize=(16.9,4.1),dpi=145,facecolor=BG);ax.set_facecolor(BG)
ax.plot([lo,hi],[.42,.42],color='#9AA6AA',lw=20,solid_capstyle='round',zorder=2)
ax.scatter([null.mean()],[.42],s=140,color='#61757D',zorder=3)
ax.scatter([observed],[.42],s=400,color=TEAL,zorder=3)
ax.annotate('Observed  0.314',xy=(observed,.42),xytext=(observed,.75),ha='right',fontsize=25,
 fontweight='bold',color=TEAL,arrowprops=dict(arrowstyle='-',color=TEAL,lw=1.5))
ax.annotate(f'Shuffled labels\nMean {null.mean():.4f}'.replace('-','−'),xy=(null.mean(),.42),
 xytext=(.050,.79),ha='left',fontsize=21,arrowprops=dict(arrowstyle='-',color='#61757D',lw=1.5))
ax.axvline(0,color='#C2C0B9',lw=1.2,ls=(0,(4,4)),zorder=0)
ax.set_xlim(-.015,.335);ax.set_ylim(0,1.02)
ax.set_xticks([0,.1,.2,.3]);ax.set_xticklabels(['0','0.10','0.20','0.30'],fontsize=21)
ax.set_yticks([]);ax.set_xlabel('Department assortativity, r',fontsize=22,labelpad=17)
for spine in ['left','right','top']:ax.spines[spine].set_visible(False)
ax.spines['bottom'].set_color('#7C7A73');ax.tick_params(axis='x',length=7,pad=11)
fig.subplots_adjust(left=.045,right=.97,bottom=.31,top=.95)
for ext in ['png','svg']:fig.savefig(FIG/f'assortativity_comparison.{ext}')
plt.close(fig)
(OUT/'runtime_versions.json').write_text(json.dumps({'python':platform.python_version(),
 'numpy':np.__version__,'pandas':pd.__version__,'matplotlib':matplotlib.__version__,'networkx':nx.__version__},indent=2))
print(json.dumps(stats,indent=2))
