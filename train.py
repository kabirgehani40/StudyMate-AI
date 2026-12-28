from router import *
from safetensors.torch import save_file
import json
torch.manual_seed(42)
tok,model=load()
pairs=[]
for line in open('intents.txt'):
    label,*qs=line.strip().split('|')
    pairs.extend((q,TOOLS.index(label)) for q in qs)
n=len(pairs)
tests=['Explain database indexes','What is message passing?','Summarize these slides','Make lecture notes','Test me on processes','Generate multiple choice questions','Make a 6 day timetable','Create my study schedule','My final exam is in 4 days','Prepare me for the exam in 7 days']
pairs+=list(zip(tests,[0,0,1,1,2,2,3,3,4,4]))
xs,ys=zip(*pairs)
batches=[features(tok,model,list(xs[i:i+8])) for i in range(0,len(xs),8)]
h,base=[torch.cat(t) for t in zip(*batches)]
y=torch.tensor(ys)
# W_eff = W_frozen + A @ B for the five allowed output tokens.
A=torch.nn.Parameter(torch.randn(h.shape[1],4)*0.005)
B=torch.nn.Parameter(torch.zeros(4,5))
opt=torch.optim.AdamW([A,B],lr=.012)
for step in range(100):
    opt.zero_grad()
    loss=torch.nn.functional.cross_entropy(base[:n]+h[:n]@A@B,y[:n])
    loss.backward()
    opt.step()
save_file({'A':A.detach(),'B':B.detach()},'router.safetensors')
pred=(base+h@A@B).argmax(1)
out=dict(training=n,rank=4,parameters=A.numel()+B.numel(),held_out=len(tests),
         before=int((base[n:].argmax(1)==y[n:]).sum()),after=int((pred[n:]==y[n:]).sum()),
         checks=[dict(prompt=q,expected=TOOLS[j],actual=TOOLS[k]) for q,j,k in zip(tests,y[n:],pred[n:])])
print(out)
json.dump(out,open('metrics.json','w'),indent=2)
