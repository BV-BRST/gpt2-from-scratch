from dataclasses import dataclass
import math
import torch
import torch.nn as nn
from torch.nn import functional as F


#--------------------------------------

class CausalSelfAttention(nn.Module): #5
    """Not using built-in nn.MultiheadAttention(C, H, batch_first=True)"""
    """
    transformer.h.0.attn.c_attn.weight torch.Size([768, 2304])
    transformer.h.0.attn.c_attn.bias torch.Size([2304])
    transformer.h.0.attn.c_proj.weight torch.Size([768, 768])
    transformer.h.0.attn.c_proj.bias torch.Size([768])
    """        

    def __init__(self, conf):
        super().__init__()
        #guarantee integral headsize
        assert conf.n_emb % conf.n_head == 0
        #store qkv before splitting into heads
        self.c_attn  =  nn.Linear(conf.n_emb, 3 * conf.n_emb)
        #output projection
        self.c_proj  =  nn.Linear(conf.n_emb, conf.n_emb)
        # in GPT-2(124M), C = n_emd = 768, nh = 12, hs = 64
        self.n_emb = conf.n_emb 
        self.nh = conf.n_head
        self.hs = conf.n_emb // conf.n_head
        #move to GPU as nn.Parameter
        self.register_buffer("bias",
                  torch.tril(
                      torch.ones(
                          conf.block_size, conf.block_size
                      ).view(1, 1, conf.block_size, conf.block_size)
                  )               
        )
        
        
    def forward(self, x):
        B, T, C = x.size() #batch size, sequence length, channels
        #input inflation
        qkv = self.c_attn(x) #nn.Linear always acts on the last component
        q, k, v = qkv.split(self.n_emb, dim = -1)
        #split into multiple non-interacting heads
        q = q.view(B, T, self.nh, self.hs).transpose(1,2) #(B, T, C)--> (B, nh, T, hs)
        k = k.view(B, T, self.nh, self.hs).transpose(1,2)
        v = v.view(B, T, self.nh, self.hs).transpose(1,2)
        
        #normalized qk pairing
        aff = q @ k.transpose(-2,-1) * (1.0 / math.sqrt(k.size(-1)))
        #add causal mask
        masked_aff = aff.masked_fill(
            self.bias[:, :, :T, :T] == 0,
            float("-inf")
        )
        att = F.softmax(masked_aff, dim = -1)
        #@ acts on last component/index by default
        y = att @ v #(B, nh, T, T) @ (B, nh, T, hs)--> (B, nh, T, hs)
        #y = F.scaled_dot_product_attention(q, k, v, is_causal=True) # flash attention
        
        #concatenate heads
        y = y.transpose(1,2).contiguous().view(B, T, C)
        #output projection
        y = self.c_proj(y)
        return y


class MLP(nn.Module): #4
    
    def __init__(self, conf):
        super().__init__()
        #convolutional fully-connected
        self.c_fc       = nn.Linear(conf.n_emb, 4 * conf.n_emb)
        #just historical quirk, changing overtime
        self.gelu       = nn.GELU(approximate = 'tanh') 
        self.c_proj     = nn.Linear(4 * conf.n_emb, conf.n_emb)

    def forward(self, x):
        #sandwich
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        return x
    

class Block(nn.Module): #3
    
    def __init__(self,conf):
        super().__init__()
        self.ln_1 = nn.LayerNorm(conf.n_emb)
        self.attn = CausalSelfAttention(conf) #communication operation between tokens
        self.ln_2 = nn.LayerNorm(conf.n_emb)
        self.mlp = MLP(conf) #Happens for each token individually, 'thinking'
        
    def forward(self, x):
        #Normalization inside brach. Keep the residula pathway clean
        #pre-normalization
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


#@dataclass is a Python decorator that automatically generates common methods for a class, such as __init__, __repr__, and __eq__.
#It is particularly useful when a class primarily stores data.
@dataclass 
class GPTConfig: #1
    """
        #To be aligned with 124M model
        block_size: int = 256 # max context length 1024
        vocab_size: int = 65 # number of tokens 50257 = 50000 BPE merges + 256 bytes tokens (leaves of the BPE tree) + 1 <|endoftext|>  (delimit documents or start generation)
        n_layer: int = 6 # number of layers 12
        n_head: int = 6 # number of heads 12
        n_emb: int = 384 # embedding dimension 768  
    """
    block_size: int = 1024
    vocab_size: int = 50257
    n_layer: int = 12
    n_head: int = 12
    n_emb: int = 768  
    
class GPT(nn.Module): #2
    
    def __init__(self, conf):
        super().__init__()
        self.conf = conf
        
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(conf.vocab_size, conf.n_emb),
            wpe = nn.Embedding(conf.block_size, conf.n_emb),
            h = nn.ModuleList([Block(conf) for _ in range(conf.n_layer)]),
            #finial layer norm added before the output linear layer 
            ln_f = nn.LayerNorm(conf.n_emb), 
        ))
        #finial linear classifier, output logits
        self.lm_head = nn.Linear(conf.n_emb, conf.vocab_size, bias = False) 
        
        
    def forward(self, idx):
        #connecting the above architechtures
        #idx: (B, T) taking values in [1,conf.vocab_size], T \leq block_size
        B, T = idx.size()
        tok_emb = self.transformer.wte(idx) # (B,T,C)
        #pos: (T) taking values in [1, T], to train on the GPU
        pos = torch.arange(T, dtype = torch.long, device = idx.device)
        pos_emb = self.transformer.wpe(pos) # (T,C)
        x = tok_emb + pos_emb # (B,T,C) boardcasting
        
        for block in self.transformer.h:
            x = block(x) # (B,T,C) attention block
            
        x = self.transformer.ln_f(x) # (B,T,C) final layernorm

        logits = self.lm_head(x)  # (B,T,vocab_size) classifier output logits at T+1 for all b \in B
        return logits

        
        
        
    @classmethod #6
    def from_pretrained(cls, model_type):
        """
        Loads pretrained GPT-2 model weights from huggingface
        Due to my laziness, we copy and paste its implementation details
        """
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        from transformers import GPT2LMHeadModel
        print("loading weights from pretrained gpt: %s" % model_type)

        # n_layer, n_head and n_emb are determined from model_type
        config_args = {
            'gpt2':         dict(n_layer=12, n_head=12, n_emb=768),  # 124M params
            'gpt2-medium':  dict(n_layer=24, n_head=16, n_emb=1024), # 350M params
            'gpt2-large':   dict(n_layer=36, n_head=20, n_emb=1280), # 774M params
            'gpt2-xl':      dict(n_layer=48, n_head=25, n_emb=1600), # 1558M params
        }[model_type]
        config_args['vocab_size'] = 50257 # always 50257 for GPT model checkpoints
        config_args['block_size'] = 1024 # always 1024 for GPT model checkpoints
        # create a from-scratch initialized minGPT model
        conf = GPTConfig(**config_args)
        model = GPT(conf)
        sd = model.state_dict()
        sd_keys = sd.keys()
        sd_keys = [k for k in sd_keys if not k.endswith('.attn.bias')] # discard this mask / buffer, not a param

        # init a huggingface/transformers model
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        # copy while ensuring all of the parameters are aligned and match in names and shapes
        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.masked_bias')] # ignore these, just a buffer
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')] # same, just the mask (buffer)
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']
        # basically the openai checkpoints use a "Conv1D" module, but we only want to use a vanilla Linear
        # this means that we have to transpose these weights when we import them
        assert len(sd_keys_hf) == len(sd_keys), f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                # special treatment for the Conv1D weights we need to transpose
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                # vanilla copy over the other parameters
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        return model

#-------------------------------------------------
"""
    testing if hf model weights load successfully
    model = GPT.from_pretrained('gpt2')
    print("didn't crash yay!")
"""
#-------------------------------------------------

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
    
    
        
