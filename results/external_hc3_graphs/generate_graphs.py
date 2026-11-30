"""Render the verified, frozen HC3 sample results; no model training or tuning."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
data = json.loads((HERE / 'results.json').read_text(encoding='utf-8'))
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.facecolor': '#f7f9fc', 'axes.facecolor': '#f7f9fc',
                     'text.color': '#18283d', 'axes.labelcolor': '#18283d'})
BLUE, ORANGE = '#2367ac', '#d56a27'
FOOT = 'HC3 English sample: 1,000 answers • 500 human / 500 AI • Five equally weighted domains\nFrozen four-model ensemble • Threshold 0.5 • Evaluation: Yash Koli (@CryptZ7)'

def finish(fig, name):
    fig.text(.06, .025, FOOT, fontsize=9, color='#536479', va='bottom')
    fig.subplots_adjust(left=.18, right=.95, top=.82, bottom=.20)
    fig.savefig(HERE / name, dpi=180)
    plt.close(fig)

m = data['overall']
fig, ax = plt.subplots(figsize=(11, 6.5))
labels = ['Accuracy', 'Balanced accuracy', 'AI precision', 'AI recall', 'AI F1', 'ROC-AUC']
values = [m[k] for k in ['accuracy','balanced_accuracy','precision_ai','recall_ai','f1_ai','roc_auc']]
bars = ax.barh(labels, values, color=[BLUE,BLUE,BLUE,ORANGE,BLUE,BLUE], height=.64)
ax.invert_yaxis()
ax.set_xlim(0, 1.12)
ax.set_xticks(np.linspace(0,1,6))
ax.set_xlabel('Score (0–1)')
ax.bar_label(bars, labels=[f'{v:.4f}' for v in values], padding=7)
ax.set_axisbelow(True)
ax.grid(axis='x', alpha=.18)
fig.suptitle('Final ensemble on external HC3 text', x=.06, ha='left', fontsize=21, fontweight='bold')
fig.text(.06,.88,'100% AI recall comes with an 84.4% false-positive rate on human answers.',fontsize=12)
finish(fig, '01_overall_metrics.png')

cm = np.asarray(m['confusion_matrix'])
assert cm.sum() == 1000 and cm.tolist() == [[78,422],[0,500]]
fig, ax = plt.subplots(figsize=(9,7.5))
ax.imshow(cm, cmap='Blues', vmin=0, vmax=500)
names = [['Correct human','Human flagged as AI'],['AI missed','Correct AI']]
for row in range(2):
    for col in range(2):
        ax.text(col,row,f'{cm[row,col]}\n{names[row][col]}\n{cm[row,col]/cm[row].sum():.1%} of true class',ha='center',va='center',fontsize=13,color='white' if cm[row,col]>250 else '#18283d')
ax.set_xticks([0,1],['Human','AI-generated'])
ax.set_yticks([0,1],['Human','AI-generated'])
ax.set_xlabel('Predicted label')
ax.set_ylabel('True label')
fig.suptitle('Where the classifier makes mistakes', x=.06, ha='left', fontsize=21,fontweight='bold')
fig.text(.06,.88,'422 of 500 human answers were incorrectly classified as AI.',fontsize=12)
finish(fig, '02_confusion_matrix.png')

domains = list(data['per_domain'])
names = {'finance':'Finance','medicine':'Medicine','open_qa':'General questions','reddit_eli5':'Reddit ELI5','wiki_csai':'CS / AI Wikipedia'}
fig, ax = plt.subplots(figsize=(11,7))
y = np.arange(len(domains))
for offset,key,label,color in [(-.19,'accuracy','Accuracy at saved threshold',BLUE),(.19,'roc_auc','ROC-AUC (ranking)',ORANGE)]:
    values = [data['per_domain'][d][key] for d in domains]
    bars = ax.barh(y+offset,values,height=.33,label=label,color=color)
    ax.bar_label(bars,labels=[f'{v:.3f}' for v in values],padding=5,fontsize=10)
ax.set_yticks(y,[names[d] for d in domains])
ax.invert_yaxis()
ax.set_xlim(0,1.12)
ax.set_xticks(np.linspace(0,1,6))
ax.set_xlabel('Score (0–1)')
ax.grid(axis='x',alpha=.18)
ax.set_axisbelow(True)
fig.legend(loc='lower center',bbox_to_anchor=(.57,.075),ncol=2,frameon=False,fontsize=10)
fig.suptitle('Performance across five domains',x=.06,ha='left',fontsize=21,fontweight='bold')
fig.text(.06,.88,'Each domain: 200 answers (100 human, 100 AI). Ranking and accuracy measure different things.',fontsize=11)
finish(fig,'03_domain_comparison.png')
print('Generated three graphs from verified results.json')
