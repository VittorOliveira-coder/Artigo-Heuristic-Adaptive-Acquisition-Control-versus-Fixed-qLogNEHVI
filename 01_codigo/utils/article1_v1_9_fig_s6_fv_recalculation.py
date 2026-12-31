import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, sys
base=sys.argv[1]; out=sys.argv[2]
r=pd.read_csv(base+'/resultado_por_corrida.csv')
plt.rcParams.update({'font.family':'serif','font.size':9})
fig,ax=plt.subplots(1,3,figsize=(10,3.0))
ls={'FV1':'-','FV2':'--','FV3':'-.','FV4':':'}
cols={1:'0.0',2:'0.55'}
for _,row in r.iterrows():
    d=f"{base}/{row.fv}_rep{row.rep}"
    e=pd.read_csv(d+'/entropia_k_por_lote.csv'); t=pd.read_csv(d+'/tallies_por_statepoint.csv')
    lab=f"{row.fv} rep {row.rep}"
    ax[0].plot(e.batch,e.entropia,ls[row.fv],color=cols[row.rep],lw=0.8,label=lab)
    for j,det in enumerate(['radial','axial']):
        m=(t[f'{det}_n_sum']+t[f'{det}_p_sum'])/t.active
        F=6.875e17/1e9  # dose score scale
        ax[j+1].plot(t.active,m/(t[f'{det}_n_mean']+t[f'{det}_p_mean']).iloc[-1]*0+m*F/1/row[f'producao_D_{det}'] if False else m/m.iloc[-1]*row[f'D_{det}_300']/row[f'producao_D_{det}'],ls[row.fv],color=cols[row.rep],lw=0.9)
ax[0].axvline(100,color='0.3',lw=0.6,ls=':'); ax[0].set_xlabel('batch'); ax[0].set_ylabel('Shannon entropy of the fission source'); ax[0].set_title('(a) source entropy',fontsize=9)
ax[0].legend(fontsize=6,ncol=2,frameon=False)
for j,det in enumerate(['radial','axial']):
    a=ax[j+1]; a.axhline(1,color='0.3',lw=0.6); a.axvline(80,color='0.3',lw=0.6,ls=':')
    a.set_xlabel('active batches'); a.set_ylabel('running mean / production value'); a.set_title(f'({"bc"[j]}) {det} dose score',fontsize=9)
fig.tight_layout(); fig.savefig(out,dpi=300)
