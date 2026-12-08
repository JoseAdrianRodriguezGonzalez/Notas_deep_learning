import torch 
X= torch.tensor([
    [1.0,0.0],
    [0.0,1.0]
])
W_Q=torch.eye(2)
W_K=torch.eye(2)
W_V=torch.tensor([
    [2.0,0.0],
    [0.0,1.0]
])

Q=X@W_Q 
K=X@W_K 
V=X@W_V
print(Q)
score=Q@K.T/(K.shape[-1]**0.5)
print(f"Sccores:{score}")
weights=torch.softmax(score,dim=-1)
print(f"Attention weigts {weights}")
attencion=weights@V
print(f"salida: {attencion}")
