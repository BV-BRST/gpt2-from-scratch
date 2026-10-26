import torch
import tiktoken
from torch.nn import functional as F

from model import GPT, GPTConfig

from data_loader import DataLoaderLite

#8 traning phase

# autodetect the device
device = "cpu"
if torch.cuda.is_available():
    divice = "cuda"
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = "mps"
print(f"using device: {device}")

# fix a seed for reproducibility
torch.manual_seed(1337)
if torch.cuda.is_available():
    torch.cuda.manual_seed(1337)

#9: get data loader
train_loader = DataLoaderLite(
    file="input.txt",
    B=4,
    T=32,
)

# get logits
config = GPTConfig()
model = GPT(config) # use random initialization
model.to(device)
#logits, loss = model(x, y) #(B,T,vocab_size)

# optimizer
optimizer = torch.optim.AdamW(model.parameters(),lr=3e-4)
for i in range(10):
    optimizer.zero_grad()
    x, y = train_loader.next_batch() # from batch
    x, y = x.to(device), y.to(device) # shift to device
    logits, loss = model(x, y)
    loss.backward() # always += gradients
    optimizer.step() # update model parameters 
    print(f"step {i}, loss = {loss.item()}") # loss is a scalar tensor in device, loss.item() gets it back to float and lives in cpu.
    # first learn to set logits of rare tokens in data to -\infty


print(f"The loss of randomly initialized neural network is {loss}")
# sanity check of a reasonable loss: -ln(1/vocab_size) \approx 10.82
import sys; sys.exit(0)






# prefix tokens as prompt
model.eval()
num_return_sequences = 5
max_length = 30
tokens = enc.encode("Hello, I'm") #list of integers
tokens = torch.tensor(tokens, dtype = torch.long) #(T,) , wrapped as torch tensor, T = 4
tokens = tokens.unsqueeze(0).repeat(num_return_sequences,1) #(B,T)# 5 identical copies in a batch
x = tokens.to(device) #input idx to be forward

# generate! size of x is (B,T) = (5,4)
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
    
    