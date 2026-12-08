import torch 
import torch.nn as nn 
class RNNForecaster(nn.Module):
    def __init__(self,input_size=1,hidden_size=32,output_size=1):
        super(RNNForecaster,self).__init__()
        self.rnn=nn.RNN(input_size,hidden_size,batch_first=True)
        self.output=nn.Linear(hidden_size,output_size)
    def forward(self,x):
        output,hidden=self.rnn(x)
        #Output: h1,h2,...,ht 
        #Aqui esta el [batch,sequence_length,hidden_size]
        last_hidden=output[:,-1,:]
        return self.output(last_hidden)

