import matplotlib.pyplot as plt
import numpy as np

base = "scan_OMNI_0/"

names = ["_fromhidden_fewshot", "_sum_fewshot", "_detailed_fewshot", "_fewshot", "_finetune", "_fromscratch" ]
fews = ["_fromhidden_fewshot", "_sum_fewshot", "_detailed_fewshot", "_fewshot"]
sparse_plt = [0, 1]
tasks = [ (5,1), (5,5), (20,1), (20,5) ]
symbol = [ 'o', 'o', 'o', 's', 'd', '^' ]
clr = [  "C2", "C3", "C4", "C5", "C6", "C7"]
all_res = []
vali = []
fstacc = []   # fromscratch training accuracy
for i in range(100):
    res = []
    for name in names:
        fname = base+"J0_"+str(i)+name+"_results.txt"
        d= np.loadtxt(fname)
        if name in fews:
            res.append(d[:,[0,1,2,3]])
        else:
            res.append(d)
    fname = base+"J0_"+str(i)+"_fromscratch_trainresults.txt"
    d = np.loadtxt(fname)
    fstacc.append(np.mean(d[199::200,-1]))
    fname = base+"J0_"+str(i)+"_results.txt"
    d = np.loadtxt(fname)
    vali.append(np.max(d[:,-1]))
    all_res.append(res)

d = np.asarray(all_res)
v = np.asarray(vali)
dbase = np.loadtxt("scan_OMNI_0/frominput_fewshot_results.txt")

all_best = [ [], [] ]
best_id = [ 0, 0]
best_id[0] = np.argmax(v[:50]) # no rotation augmentation
best_id[1] = np.argmax(v[50:])+50 # with rotation augmentation
print(f"Best training validation without rot aug: {best_id[0]} and with rot aug: {best_id[1]}")
all_d = [ [], [] ]
for aug in range(2):
    fig, ax = plt.subplots(2,2,sharex=True,sharey=True, figsize=(6.9,3.88), layout="constrained")
    for tsk in range(4):
        x = tsk % 2
        y = tsk // 2
        best = [ [ dbase[tsk][2], dbase[tsk][3] ], [ v[best_id[aug]], 0 ] ]
        data = []
        for meth in range(len(names)):
            td = np.zeros((50,2))
            for ii in range(50):
                i = ii+aug*50
                j = np.where(np.logical_and(d[i,meth,:,0] == tasks[tsk][0], d[i,meth,:,1] == tasks[tsk][1]))
                td[ii,:] = d[i,meth,j,2:]
            data.append(td)
            best.append(td[best_id[aug]-aug*50,:])
            ax[y,x].scatter(v[aug*50:aug*50+50], td[:,0], marker=symbol[meth], s=4, color=clr[meth])
        #ax[y,x].scatter(v[aug*50:aug*50+50], fstacc[aug*50:aug*50+50], marker=symbol[5], s=4)
        ax[y,x].set_title(f"{tasks[tsk][0]}-way, {tasks[tsk][1]}-shot",fontsize=8)
        all_best[aug].append(best)
        all_d[aug].append(data)
        ax[y,x].spines['top'].set_visible(False)
        ax[y,x].spines['right'].set_visible(False)
        ax[y,x].set_xlim([ 0.47, 0.88 ])
        ax[y,x].tick_params(axis="y", which="major", labelsize=7)
        ax[y,x].tick_params(axis="x", which="major", labelsize=7)
    fig.savefig(f"fewshot_scatter_{aug}.pdf")

print(all_best)
for tsk in range(4):
    for aug in range(2):
        print(f"{all_best[aug][tsk][3][0]*100:.2f} $\pm$ {all_best[aug][tsk][3][1]*100:.2f} & ")
    
for aug in range(2):
    fig, ax = plt.subplots(1,4,sharex=True,figsize=(6.9,1.8),layout="constrained")
    for tsk in range(4):
        x = tsk % 2
        y = tsk // 2
        for meth in range(len(names)+2):
            ax[tsk].bar(meth,all_best[aug][tsk][meth][0],width= 0.6)
            ax[tsk].errorbar(meth,all_best[aug][tsk][meth][0],all_best[aug][tsk][meth][1],color='k')
            print(f"aug: {aug}, task: {tasks[tsk]}, mean: {all_best[aug][tsk][meth][0]}, std: {all_best[aug][tsk][meth][1]}")
            ypos = all_best[aug][tsk][meth][0]+ all_best[aug][tsk][meth][1] + 0.03
            ax[tsk].text(meth-0.4, ypos, f"{all_best[aug][tsk][meth][0]:.2f}",fontsize=5)
        ax[tsk].set_title(f"{tasks[tsk][0]}-way, {tasks[tsk][1]}-shot",fontsize=7)
        ax[tsk].set_ylim([ 0 , 1.14 ])
        ax[tsk].spines['top'].set_visible(False)
        ax[tsk].spines['right'].set_visible(False)
        ax[tsk].spines['bottom'].set_visible(False)
        if tsk > 0:
            ax[tsk].spines['left'].set_visible(False)
            ax[tsk].set_yticks([])
    ax[0].set_xticks([])
    ax[0].set_xticklabels([])
    ax[0].tick_params(axis="y", which="major", labelsize=7)
    fig.savefig(f"fewshot_bars_{aug}.pdf")

# This analysis for the non-rotation augmented trials only
t_best_val = []
t_sparse = []
ts_sparse = []
for n in range(50):
    fname = base+"J0_"+str(n)+"_results.txt"
    d = np.loadtxt(fname)
    t_best_val.append(np.max(d[:,-1]))
    idx = np.argmax(d[:,-1])
    t_sparse.append(np.mean(d[idx,:-2:4]))
    ts_sparse.append(np.mean(d[idx,1:-2:4]))



fig, ax = plt.subplots(2,2,sharex=True, figsize=(6.9,3.88), layout="constrained")
all_d= np.asarray(all_d)
mrk= [ 'x', '+' ]
sz = [ 8, 10 ]
for tsk in range(4):
    x = tsk % 2
    y = tsk // 2
    for meth in sparse_plt:
        ax[y,x].scatter(t_sparse, all_d[0,tsk,meth,:,0],s=4,color=clr[meth])
        ax[y,x].plot(t_sparse[best_id[0]],all_d[0,tsk,meth,best_id[0],0],mrk[meth],color='k',markersize=sz[meth])
    ax[y,x].set_title(f"{tasks[tsk][0]}-way, {tasks[tsk][1]}-shot",fontsize=8)
    ax[y,x].spines['top'].set_visible(False)
    ax[y,x].spines['right'].set_visible(False)
    #ax[y,x].set_xlim([ 0.47, 0.88 ])
    ax[y,x].tick_params(axis="y", which="major", labelsize=7)
    ax[y,x].tick_params(axis="x", which="major", labelsize=7)
print(f"num_spk at best valid: {t_sparse[best_id[0]]}, mean std: {ts_sparse[best_id[0]]}")
ax[0,0].set_ylim([0.7,0.96])
ax[0,1].set_ylim([0.849,1.0])
ax[1,0].set_ylim([0.45,0.88])
ax[1,1].set_ylim([0.69,1.0])
ax[1,1].set_xscale("log")
fig.savefig(f"fewshot_sparseness.pdf")

plt.show()
