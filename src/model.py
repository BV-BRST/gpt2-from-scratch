from dataclasses import dataclass
import math
import torch
import torch.nn as nn
from torch.nn import function as F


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
        aff = q @ k.tanspose(-2,-1) * (1.0 / math.sqrt(k.size(-1)))
        #add causal mask
        masked_aff = aff.masked_fill(
            self.bias[:, :, :T, :T] == 0,
            float("-inf")
        )
        att = F.solfmax(masked_aff, dim = -1)
        #@ acts on last component/index by default
        y = att @ v #(B, nh, T, T) @ (B, nh, T, hs)--> (B, nh, T, hs)
        #concatenate heads
        y = y.transpose(1,2).contiguous().view(B, T, C)
        #output projection
        y = self.c_proj(y)
        return y


class MLP(nn.module): #4
    
    def __init__(self, conf):
        super().__init__()
        #convolutional fully-connected
        self.c_fc       = nn.Linear(conf.n_emb, 4 * conf.n_emb)
        #just historical quirk, changing overtime
        self.gelu       = nn.GeLU(approximate = 'tanh') 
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
        self.ln_2 = nn.LayerNorm(conf.emb)
        self.mlp = nn.MLP(conf.emb) #Happens for each token individually, 'thinking'
        
    def forward(self, x):
        #Normalization inside brach. Keep the residula pathway clean
        #pre-normalization
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x



@dataclass 
#@dataclass is a Python decorator that automatically generates common methods for a class, such as __init__, __repr__, and __eq__.
#It is particularly useful when a class primarily stores data.
class GPTConfig: #1
    #To be aligned with 124M model
    block_size: int = 256 #context length 1024
    vocab_size: int = 65 #50257
    n_layer: int = 6 #12
    n_head: int = 6 #12
    n_emb: int = 384 #768
    
class GPT(nn.module): #2
    
    def __init__(self, conf):
        super().__init__()
        self.conf = conf
        
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(conf.vocab_size, conf.n_emb),
            wpe = nn.Embedding(conf.block_size, conf.n_emb),
            h = nn.ModuleList([Block(conf)] for _ in range(conf.n_layer)),
            #finial layer norm added before the output linear layer 
            ln_f = nn.LayerNorm(conf.n_emb), 
        ))
        #finial linear classifier, output logits
        self.lm_head = nn.Linear(conf.n_emb, conf.vocab_size, bais = False) 
        
        