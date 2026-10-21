import torch
import tiktoken
from torch.nn import functional as F

from model import GPT

#7 
# loading hf gpt2 (124M) weights into our model and validating against GPT2LMHeadModel.from_pretrained('gpt2')
num_return_sequences = 5
max_length = 30

model = GPT.from_pretrained('gpt2')
model.eval() #set to evaluation mode, only using without training. So far may be no different. 
#e.g. dropout and batchnorm have different modes but they are not used in any of above modules. 
#But PyTorch internals may do some clever things depending on the eval modes.
#model.to('cuda') #moving the all tensors to GPU
device = "mps" if torch.backends.mps.is_available() else "cpu" #mps is actually not available
model.to(device)

# prefix tokens
import tiktoken #from oai
enc = tiktoken.get_encoding('gpt2')
tokens = enc.encode("Hello, I'm") #list of integers
tokens = torch.tensor(tokens, dtype = torch.long) #(T,) , wrapped as torch tensor, T = 4
tokens = tokens.unsqueeze(0).repeat(num_return_sequences,1) #(B,T)# 5 identical copies in a batch
x = tokens.to(device) #input idx to be forward

# Generation. size of x is (B,T) = (5,4)
torch.manual_seed(42) # set the seed to 42
torch.cuda.manual_seed(42)
while x.size(1) < max_length:
    #forward to through model to get logits
    with torch.no_grad(): #context manager, telling we will not call .backward()
        # since GPT inherit from nn.Module, 
        # and model.__call__(x) invokes model.forward(x).
        logits = model(x) # (B,T,vocab_size)
        #"The"      → prediction after "The"
        #"cat"      → prediction after "The cat"
        #"sat"      → prediction after "The cat sat"
        #only the last predicetion is relavent
        #very inefficient way of sampling
        next_logits = logits[:,-1,:] #(B,vocab_size)
        probs = F.softmax(next_logits,dim = 1) #(B,vocab_size)
        topk_probs, topk_indices = torch.topk(probs, 50, dim = 1) #(B,topkvoc)avoid sampling rare tokens by clipping 
        ix = torch.multinomial(topk_probs, num_samples=1) #(B,1), auto normalization
        #send back to actual token indices
        next_token = torch.gather(topk_indices, dim = 1, index = ix)  #(B,1)
        x = torch.cat((x,next_token), dim = 1) #(B,T+1)
        
# print the generation result
for i in range(num_return_sequences):
    tokens = x[i, :max_length].tolist()
    decoded = enc.decode(tokens)
    print(">", decoded)
    
    