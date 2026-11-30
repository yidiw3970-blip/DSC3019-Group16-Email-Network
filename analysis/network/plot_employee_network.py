"""DSC3019 / Network Atlas — GitHub-inspired employee-level network figure.

Requirements: pip install pandas numpy networkx matplotlib scipy
Input: nodes.csv [node, department] and edges.csv [source, target],
       placed in the same directory as this script.

Output:
  email_network_constellation.png       — original constellation layout on white background
  email_network_constellation.svg       — vector version
  email_network_atlas_poster.png        — original poster layout on white background

Every visual node corresponds to a real employee. Layout is a hierarchical
force layout of topology-derived groups (Louvain communities used ONLY to
reduce visual crowding; groups are not administrative departments). Node
COLORS indicate the six largest *formal departments*, others muted gray-blue.
The displayed edges are genuine original contacts and are a visual subset;
no link direction is implied by the drawn lines. All cleaned directed edges
are retained for analysis; graph layout uses the FULL undirected projection.

Graph layout is not inferential evidence for departmental assortativity.
"""
from pathlib import Path
import math
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.patches import Circle

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT.parent.parent / 'figures' / 'network'
OUTPUT.mkdir(parents=True, exist_ok=True)
SEED = 3019
BG = '#FFFFFF'
WHITE = '#1E2933'
MUTED = '#53616E'
SIX = ['#6AE8D0','#F7BD6F','#FE8D7A','#84B9FF','#CF9AF4','#A7D76A']

nodes = pd.read_csv(ROOT.parent.parent/'data/processed/nodes.csv')
edges = pd.read_csv(ROOT.parent.parent/'data/processed/edges.csv')
assert set(nodes.columns) == {'node','department'}
assert set(edges.columns) == {'source','target'}
nodes = nodes.astype(int)
edges = edges.astype(int)
edges = edges[edges.source!=edges.target].drop_duplicates(['source','target'])
assert len(nodes)==1005 and nodes.department.nunique()==42 and len(edges)==24929
G = nx.DiGraph()
G.add_nodes_from(nodes.node)
G.add_edges_from(edges[['source','target']].itertuples(index=False, name=None))
U=G.to_undirected()
full_comp = max(nx.connected_components(U),key=len)
core=U.subgraph(full_comp).copy()
isolates=sorted(set(G)-full_comp)
assert len(full_comp)==986 and len(isolates)==19
node_dept=dict(zip(nodes.node,nodes.department))
counts=nodes.department.value_counts()
highlights=list(counts.head(6).index)
colors=dict(zip(highlights,SIX))

# GROUPING IS ONLY A LAYOUT TECHNIQUE — TOPOLOGY, NOT DEPARTMENT MEMBERSHIP.
clist=sorted(nx.community.louvain_communities(core,seed=SEED,weight=None,resolution=1.33),key=len,reverse=True)
# Merge very tiny groups into their strongest neighbor so the figure remains legible.
while min(map(len,clist)) < 16 and len(clist)>8:
    small=min(range(len(clist)),key=lambda i:len(clist[i]))
    candidate=clist[small]
    best=max([i for i in range(len(clist)) if i != small],
             key=lambda i:sum(1 for u in candidate for v in core[u] if v in clist[i]))
    clist[best] = clist[best] | candidate
    del clist[small]
clist=sorted(clist,key=len,reverse=True)
K=len(clist)
node_group={u:i for i,c in enumerate(clist) for u in c}
print('Layout groups:',K,'sizes:',[len(c) for c in clist])

# Group-level topology: connection strengths, normalized for community size.
community_graph=nx.Graph()
community_graph.add_nodes_from(range(K))
cn=np.zeros((K,K),int)
for u,v in core.edges():
    a,b=node_group[u],node_group[v]
    if a != b:
        cn[a,b]+=1; cn[b,a]+=1
for i in range(K):
    for j in range(i+1,K):
        w=cn[i,j]/math.sqrt(len(clist[i])*len(clist[j]))
        if w>0:community_graph.add_edge(i,j,weight=w)
base=nx.spring_layout(community_graph,seed=SEED,k=1.35,iterations=550,weight='weight',scale=1.0)
centers=np.array([base[i] for i in range(K)],float)
centers-=np.mean(centers,axis=0)
radii=np.array([.32+.24*math.sqrt(len(c)/max(map(len,clist))) for c in clist])
# Minimize overlapping node-clouds while maintaining the structure-informed
# order of graph-derived group centers. This is a visualization-only transformation.
for t in range(240):
    force=np.zeros_like(centers)
    for i in range(K):
        for j in range(i+1,K):
            d=centers[i]-centers[j];r=np.linalg.norm(d)
            if r<1e-7:d=np.array([1.,.2]);r=np.linalg.norm(d)
            target=radii[i]+radii[j]+.26
            if r<target:
                push=(target-r)/r*d*.045
                force[i]+=push;force[j]-=push
    centers += force
centers -= centers.mean(axis=0)
centers *= 1.16

# Individual force layouts are run on ALL WITHIN-GROUP edges; all 986 nodes
# are retained. The inter-group positions reflect the actual supergraph.
pos={}
for i,com in enumerate(clist):
    sub=core.subgraph(com).copy()
    xy=nx.spring_layout(sub,seed=SEED+i*11,iterations=180,k=None,weight=None)
    uv=np.array([xy[u] for u in sub.nodes()],float)
    uv-=np.mean(uv,axis=0)
    scale=np.percentile(np.linalg.norm(uv,axis=1),92)
    uv/=max(scale,1e-6)
    # Compress outliers without collapsing the interior.
    uv=.93*np.tanh(uv/1.12)
    uv*=radii[i]
    theta=((i*17)%47)/47*2*math.pi
    co,si=math.cos(theta),math.sin(theta)
    uv=uv@np.array([[co,-si],[si,co]]).T
    for u,p in zip(sub.nodes(),uv):pos[u]=centers[i]+p

# Isolates in a separate understated row (not edges, naturally).
limx=np.max(np.abs(centers[:,0])+radii)
limy=np.max(np.abs(centers[:,1])+radii)
for i,u in enumerate(isolates):
    pos[u]=np.array([-limx*.74+(1.48*limx)*(i/18),-limy-1.20])

rng=np.random.default_rng(SEED)
# Use genuine ties that form a backbone inside each topological group.
selected=set()
for i,c in enumerate(clist):
    H=core.subgraph(c)
    for u,v in nx.minimum_spanning_tree(H).edges():selected.add(tuple(sorted((u,v))))
# Cross-group connectivity skeleton: sample real links for the strongest group pairs
# and a limited number of individual bridges.
cross={}
for u,v in core.edges():
    a,b=node_group[u],node_group[v]
    if a!=b:cross.setdefault(tuple(sorted((a,b))),[]).append((u,v))
for pair, links in cross.items():
    quota=min(4,max(1,int(2+np.log1p(len(links))/3)))
    for j in rng.choice(len(links),size=min(quota,len(links)),replace=False):
        selected.add(tuple(sorted(links[j])))
# Add a limited number of genuine internal edges, stratified across groups.
for i,c in enumerate(clist):
    candidates=[tuple(sorted((u,v))) for u,v in core.subgraph(c).edges()
                if tuple(sorted((u,v))) not in selected]
    quota=min(len(candidates),int(1.0*len(c)))
    if quota:
        for j in rng.choice(len(candidates),size=quota,replace=False):selected.add(candidates[j])
selected=list(selected)
within=[(u,v) for u,v in selected if node_group[u]==node_group[v]]
between=[(u,v) for u,v in selected if node_group[u]!=node_group[v]]
print('Displayed links:',len(within),'within topology layout groups;',len(between),'across topology layout groups')

# Keep exactly the original node layout, selected edges, sizes, and department colors.
# Only adapt the background and neutral strokes for white-paper visibility.
segments_inner=np.array([(pos[u],pos[v]) for u,v in within])
segments_bridge=np.array([(pos[u],pos[v]) for u,v in between])
deg=dict(U.degree())

def draw_atlas(ax):
    ax.set_facecolor(BG)
    for i,c in enumerate(clist):
        # Soft background pinwheel groups; same neutral hue for all so it is not
        # mistaken for department membership.
        r=radii[i]
        ax.add_patch(Circle(centers[i],r*1.53,facecolor='#A3B1BF',alpha=.045,zorder=0,lw=0))
        ax.add_patch(Circle(centers[i],r*1.16,facecolor='#A3B1BF',alpha=.035,zorder=0,lw=0))
    ax.add_collection(LineCollection(segments_bridge,colors='#65727F',linewidths=.52,alpha=.21,zorder=1))
    ax.add_collection(LineCollection(segments_inner,colors='#536473',linewidths=.58,alpha=.28,zorder=2))
    neutral=[u for u in core if node_dept[u] not in highlights]
    nsz=[4.5+0.23*deg[u]**.62 for u in neutral]
    ax.scatter([pos[u][0] for u in neutral],[pos[u][1] for u in neutral],s=nsz,
               color='#51616D',alpha=.66,linewidths=0,zorder=3)
    for d in highlights:
        us=[u for u in core if node_dept[u]==d]
        sizes=[8+0.90*deg[u]**.63 for u in us]
        ax.scatter([pos[u][0] for u in us],[pos[u][1] for u in us],s=sizes,
                   c=colors[d],edgecolors='#354451',linewidths=.20,alpha=.98,zorder=4)
    ax.scatter([pos[u][0] for u in isolates],[pos[u][1] for u in isolates],
               s=9,c='#596A77',alpha=.8,zorder=3)
    allxy=np.array(list(pos.values()))
    lo,hi=allxy.min(axis=0),allxy.max(axis=0)
    cx,cy=(lo+hi)/2; wx,wy=(hi-lo)/2
    ax.set_xlim(cx-1.14*wx,cx+1.14*wx)
    ax.set_ylim(cy-1.08*wy,cy+1.16*wy)
    ax.set_aspect('equal');ax.axis('off')

plt.rcParams['font.family']='DejaVu Sans'
# Large single network, no labels on top of the figure.
fig=plt.figure(figsize=(14.5,9.3),facecolor=BG,dpi=170)
ax=fig.add_axes([0.02,0.02,.96,.96]);draw_atlas(ax)
fig.savefig(OUTPUT/'email_network_constellation.png',dpi=235,facecolor=BG)
fig.savefig(OUTPUT/'email_network_constellation.svg',facecolor=BG)
fig.savefig(OUTPUT/'email_network_constellation.pdf',facecolor=BG)
plt.close(fig)

# Presentation poster, 16:9. Layout aligned with a left-side editorial strip.
fig=plt.figure(figsize=(16,9),facecolor=BG,dpi=175)
ax=fig.add_axes([.23,.035,.75,.93]);draw_atlas(ax)
fig.text(.042,.915,'NETWORK ATLAS  /  DSC3019',color='#526271',fontsize=10,weight='bold')
fig.text(.042,.824,'INSIDE THE',color=WHITE,fontsize=28,weight='bold')
fig.text(.042,.755,'EMAIL',color=WHITE,fontsize=28,weight='bold')
fig.text(.042,.685,'NETWORK',color=WHITE,fontsize=28,weight='bold')
fig.text(.042,.63,'EMPLOYEE-LEVEL OVERVIEW',color=SIX[0],fontsize=10,weight='bold')
fig.text(.042,.57,'1,005',color=WHITE,fontsize=27,weight='bold')
fig.text(.042,.538,'employees',color=MUTED,fontsize=10)
fig.text(.042,.47,'42',color=WHITE,fontsize=27,weight='bold')
fig.text(.042,.438,'departments',color=MUTED,fontsize=10)
fig.text(.042,.37,'24,929',color=WHITE,fontsize=27,weight='bold')
fig.text(.042,.338,'directed email ties',color=MUTED,fontsize=10)
fig.text(.042,.235,'NODE COLOR  /  DEPARTMENT',color='#526271',fontsize=8,weight='bold')
for i,d in enumerate(highlights):
    row=i//2;col=i%2
    x=.042+col*.09;y=.206-row*.034
    fig.text(x,y,'●',color=colors[d],fontsize=13)
    fig.text(x+.015,y+.001,f'Dept {d}',color='#344451',fontsize=9)
fig.text(.26,.044,f'Display: {len(selected):,} actual undirected ties (subset)  •  All 1,005 employees shown  •  19 isolates retained',
         fontsize=8.5,color='#53616E')
fig.text(.26,.024,'Topology-informed display groups for spacing only; colors show formal departments. Not an assortativity test.',
         fontsize=8.0,color='#53616E')
fig.savefig(OUTPUT/'email_network_atlas_poster.png',dpi=200,facecolor=BG)
plt.close(fig)
print('Saved white-background constellation PNG / SVG / PDF and atlas poster.')
