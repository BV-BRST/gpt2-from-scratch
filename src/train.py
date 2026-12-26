import torch
import tiktoken
from torch.nn import functional as F

from model import GPT, GPTConfig

from data_loader import DataLoaderLite

import time

import math

#8 traning phase

# -----------------------------------------------
# simple launch:
# python train.py
# DDP launch for e.g. 8 GPUs in 1 node:
# torchrun --standalone -- nproc_per_node=8 train.py

# each gpu run the following codes in completely parallel fasion


#13: set up ddp
import os
from torch.distributed import init_process_group, destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist

# torchrun command sets the env variables RANK,LOCAL_RANK, and WORLD_SIZE
ddp = int(os.environ.get('RANK',-1)) != -1 # ddp runing flag # -1 the default value
if ddp:
    # demands CUDA
    assert torch.cuda.is_available(), "for now i think we need CUDA for DDP"
    init_process_group(backend = 'nccl')
    ddp_rank = int(os.environ['RANK'])
    ddp_local_rank = int(os.environ['LOCAL_RANK'])
    ddp_world_size = int(os.environ['WORLD_SIZE'])
    device = f'cuda:{ddp_local_rank}'
    torch.cuda.set_device(device)
    master_process = (ddp_rank == 0) # boolean flag for master process, which will do logging, checkpointing, etc.
else:
    # vanilla, non-DDP run
    ddp_rank = 0
    ddp_local_rank = 0
    ddp_world_size = 1
    master_process = True
    # autodetect the device
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    print(f"using device: {device}")
        
    
# fix a seed for reproducibility
torch.manual_seed(1337)
if torch.cuda.is_available():
    torch.cuda.manual_seed(1337)

#12: gradient accumulation to simulate large batch size
total_batch_size = 524288 # = 2**19, ~0.5M, in number of tokens
B = 16 # micro batch size, limited by the gpu capacity 
# if B=64 say on 8xA100, 64*1024*8=2**19, no grad accum needed
T = 1024 # sequence length
assert total_batch_size % (B * T) == 0 
grad_accum_steps = total_batch_size // (B * T * ddp_world_size) # 32/8 = 4
if master_process:
    print(f"total desired batch size: {total_batch_size}")
    print(f"=> calculated gradient accumulation steps: {grad_accum_steps}")

# debug GPUs
#print("I am GPU ", ddp_rank)
#print("Bye")
#import sys; sys.exit(0)


#9: get data loader
train_loader = DataLoaderLite(
    file="input.txt",
    B=B, # set B = 488 = 0.5e6/1024 gpu will explode. 
          # To fit, use gradient accumulation to simulate any batch size
    T=T, # maximal seq len in gpt2
    process_rank = ddp_rank,
    num_processes = ddp_world_size,
    split = 'train'
    )


# set lower precision
torch.set_float32_matmul_precision('high') # TF32 precision for matrix multiplication for newer gpu running on tensor cores kernel

# load model
config = GPTConfig(vocab_size=50304) # override to have a nice number # adding fake tokens to have large exponent of 2
model = GPT(config) # use random initialization
model.to(device)
model = torch.compile(model) # enable kernel fusion on gpu # 'compiler of nn' # always use unless debugging # 2.6X 
if ddp:
    # wrap the model for ddp features, only changes backward passes, e.g. call all_reduce to get average of grad across devices
    model = DDP(model, device_ids=[ddp_local_rank])
raw_model = model.module if ddp else model # always contains the unwrapped model

max_lr = 6e-4 # gpt-3 Small
min_lr = max_lr * 0.1
warmup_steps = 715 # 375e6 / 2**19 
max_steps = 19073 # 10e9 / 2**19 for 1 epoch of finweb-edu10B
# if 330ms, will run 19073*0.33/60/60 ~1.7h
# lr scheduler
def get_lr(it):
    # 1) linear warmup for warmup_steps steps
    if it < warmup_steps:
        return max_lr * (it+1) / warmup_steps
    # 2) if it > lr_decay_iters, returm minimal lr
    if it > max_steps:
        return min_lr
    # 3) cosine decay in between
    decay_ratio = (it - warmup_steps) / (max_steps - warmup_steps)
    assert 0 <= decay_ratio <= 1
    decay_rate = 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) # starts at 1 and goes to 0
    return min_lr + decay_rate * (max_lr - min_lr)

# optimize!
optimizer = raw_model.configure_optimizers(weight_decay=0.1, learning_rate=6e-4, device=device) # gpt-3 hparas
# optimizer = torch.optim.AdamW(model.parameters(),lr=3e-4, betas = (0.9, 0.95), eps = 1e-8)



device_type = torch.device(device).type

# training loop
for step in range(max_steps):
    t0 = time.time() # timing the code
    optimizer.zero_grad() # clear previous gradients
    loss_accum = 0.0
    for micro_step in range(grad_accum_steps):
        x, y = train_loader.next_batch() # from batch
        x, y = x.to(device), y.to(device) # shift to device
        
        if ddp:
            # only synchronize gradients at the last micro step, beforhand just accumulating grads individually
            model.require_backward_grad_sync = (micro_step == grad_accum_steps - 1)
            
        with torch.autocast(device_type = device_type, dtype = torch.bfloat16):
            # only works for Ampere where BF16 is available) # 3X
            # enables automatic mixed precision
            
            logits, loss = model(x, y)  # forward pass, the computational graph associated with \calL and certain intermediate values obtained during the forward pass are prepared for backward gradient computation
            loss = loss / grad_accum_steps # noramlized microbatch loss
            loss_accum += loss.detach() # accumulated loss for the ~0.5M batch # detach from computation graph
            # import code; code.interact(local=locals()) # truncate here to inspect variables
            loss.backward() # always += gradients 
            
        if ddp:
            # average loss_accum across divices and deposit the same result on each devices since it's not tracked by DDP() automatically
            dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)
            
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.0) # global norm clipping, return the originial norm to be visualized. If it is climbing or get a spike, issue in stability
    
    # set learning rate decay and step forward
    lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    optimizer.step() # update model parameters
    
    if device_type == "cuda":
        torch.cuda.synchronize() # wait for work scheduled to gpu done
    t1 = time.time()
    dt =  t1 - t0  # time difference in seconds
    token_processed = train_loader.B * train_loader.T * grad_accum_steps * ddp_world_size
    tokens_per_sec = token_processed / dt # training throughput
    if master_process:
        print(f"step {step:4d} | loss = {loss_accum.item():.6f} | lr = {lr:.4e} | norm = {norm:.4f} | dt = {dt * 1000:.2f}ms") # loss is a scalar tensor in device, loss.item() gets it back to float and lives in cpu.
        # first learn to set logits of rare tokens in data to -\infty
    
if ddp:
    destroy_process_group()

import sys; sys.exit(0)

# print(f"The loss of randomly initialized neural network is {loss}")
# sanity check of a reasonable loss: -ln(1/vocab_size) \approx 10.82




#--------------------------------------------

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
        logits, _ = model(x) # (B,T,vocab_size)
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
    
    