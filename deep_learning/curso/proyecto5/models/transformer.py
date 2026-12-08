import torch
from torch import le, nn 
class MiniTransformer(nn.Module):
    def __init__(self,vocab_size,d_model=8):
        super(MiniTransformer,self).__init__()
        self.token_embedding = nn.Embedding(vocab_size,d_model)
        self.pos_embedding=nn.Embedding(16,d_model)
        self.attention=nn.MultiheadAttention(embed_dim=d_model,num_heads=1,batch_first=True)
        self.norm1= nn.LayerNorm(d_model)
        self.norm2= nn.LayerNorm(d_model)
        self.fnn=nn.Sequential(nn.Linear(d_model,16),nn.ReLU(),nn.Linear(16,d_model))
        self.output=nn.Linear(d_model,vocab_size)
    def forward(self,tokens):
        batch,length=tokens.shape
        positions=torch.arange(length,device=tokens.device)
        x=(self.token_embedding(tokens)+self.pos_embedding(positions))
        mask= torch.triu(torch.ones(length,length,dtype=torch.bool,device=tokens.device),diagonal=1)
        attended,weights=self.attention(x,x,x,attn_mask=mask)
        x=self.norm1(x+attended)
        x=self.norm2(x+self.fnn(x))
        return self.output(x),weights
words=["el","gato","come","pescado"]
word_to_id={word: i for i,word in enumerate(words)}
id_to_word = {i: word for word, i in word_to_id.items()}
x=torch.tensor([word_to_id[w] for w in words[:-1]])
y=torch.tensor([word_to_id[w] for w in words[1:]])

x = x.unsqueeze(0)
y = y.unsqueeze(0)
model=MiniTransformer(vocab_size=len(words))
optimizer=torch.optim.AdamW(model.parameters(),lr=0.02)
criterion= nn.CrossEntropyLoss()
for epoch in range(201):
    model.train()
    logits,_=model(x)
    loss=criterion(
        logits.reshape(-1,len(words)),
        y.reshape(-1)
    )
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if epoch %10 ==0:
        print(f"Epoch {epoch},{loss.item():.4f}")
model.eval()
with torch.inference_mode():
    logits,weights=model(x)
    next_id=logits[0,-1].argmax().item()
    print("Entrada:"," ".join(words[:-1]))
    print(id_to_word[next_id])
    print(f"logits:",logits.shape)
    print(f"Attention wegits:",weights.shape)
    print(weights[0].round(decimals=2))
