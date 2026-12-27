import torch
import tiktoken
from torch.nn import functional as F

from model import GPT, GPTConfig

from data_loader import DataLoaderLite

import time

import math

from hellaswag import render_example, iterate_examples

#8 traning phase

# -----------------------------------------------
# simple launch:
# python train.py
# DDP launch for e.g. 8 GPUs in 1 node:
# torchrun --standalone -- nproc_per_node=8 train.py

# each gpu run the following codes in completely parallel fasion


# -----------------------------------------------------------------------------
# helper function for HellaSwag eval
# takes tokens, mask, and logits, returns the index of the completion with the lowest loss

def get_most_likely_row(tokens, mask, logits):
    # evaluate the autoregressive loss at all positions
    shift_logits = (logits[..., :-1, :]).contiguous()
    shift_tokens = (tokens[..., 1:]).contiguous()
    flat_shift_logits = shift_logits.view(-1, shift_logits.size(-1))
    flat_shift_tokens = shift_tokens.view(-1)
    shift_losses = F.cross_entropy(flat_shift_logits, flat_shift_tokens, reduction='none')
    shift_losses = shift_losses.view(tokens.size(0), -1)
    # now get the average loss just for the completion region (where mask == 1), in each row
    shift_mask = (mask[..., 1:]).contiguous() # we must shift mask, so we start at the last prompt token
    masked_shift_losses = shift_losses * shift_mask
    # sum and divide by the number of 1s in the mask
    sum_loss = masked_shift_losses.sum(dim=1)
    avg_loss = sum_loss / shift_mask.sum(dim=1)
    # now we have a loss for each of the 4 completions
    # the one with the lowest loss should be the most likely
    pred_norm = avg_loss.argmin().item()
    return pred_norm

# -----------------------------------------------------------------------------
# simple launch:
# python train_gpt2.py
# DDP launch for e.g. 8 GPUs:
# torchrun --standalone --nproc_per_node=8 train_gpt2.py


#13: set up ddp
import os
from torch.distributed import init_process_group, destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP # to wrap the model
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

enc = tiktoken.get_encoding("gpt2") # get gpt-2 bpe encoder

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


#9: get data loaders
train_loader = DataLoaderLite(
    file="input.txt",
    B=B, # set B = 488 = 0.5e6/1024 gpu will explode. 
          # To fit, use gradient accumulation to simulate any batch size
    T=T, # maximal seq len in gpt2
    process_rank = ddp_rank,
    num_processes = ddp_world_size,
    split = 'train'
    )

val_loader = DataLoaderLite(
    file="input.txt",
    B=B, # set B = 488 = 0.5e6/1024 gpu will explode. 
          # To fit, use gradient accumulation to simulate any batch size
    T=T, # maximal seq len in gpt2
    process_rank = ddp_rank,
    num_processes = ddp_world_size,
    split = 'val'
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
# model and raw_model share the same underlying parameters

max_lr = 6e-4 # used by gpt-3 Small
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


# create the log directory we will write checkpoints to and log to 
# log: train loss, val loss and HellaSwag accuracy
log_dir = "log"
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, f"log.txt") # This line only constructs a string.
with open(log_file, "w") as f:
    # If the file does not exist, it creates it.
    # If the file already exists, it clears its contents.
    pass
    

device_type = torch.device(device).type


# ---------------------------------------------------------------------------

# training loop
for step in range(max_steps):
    t0 = time.time() # timing the code
    last_step = (step == max_steps - 1) # flag for the last step
    
    # once in a while evaluate our validation loss to prevent overfitting
    if step % 250 == 0 or last_step:
        model.eval()
        val_loader.reset()
        with torch.no_grad(): # no backward pass
            val_loss_accum = 0.0
            val_loss_steps = 20
            for _ in range(val_loss_steps):
                x, y = val_loader.next_batch()
                x, y = x.to(device), y.to(device)
                with torch.autocast(device_type = device_type, dtype = torch.bfloat16):
                    logits, loss = model(x, y)  
                loss = loss / val_loss_steps
                val_loss_accum += loss.detach() 
        if ddp:
            dist.all_reduce(val_loss_accum, op=dist.ReduceOp.AVG)
        if master_process:
            print(f"validation loss:{val_loss_accum.item():.4f}")
            with open(log_file, "a") as f:
                f.write(f"{step} val {val_loss_accum.item():.4f}\n")
                
            if step > 0 and (step % 5000 == 0 or last_step):
                # optionally write model checkpoints
                checkpoint_path = os.path.join(log_dir, f"model_{step:05d}.pt")
                checkpoint = {
                    'model': raw_model.state_dict(), # collects the model's weights and other parameters into a dictionary, ~500MB for our 124M model
                    'config': raw_model.config,
                    'step': step,
                    'val_loss': val_loss_accum.item()
                }
                # if you wanted to more exactly resume training
                # you might also want to add optimizer.state_dict() ~1GB [costing x3 disk memory for AdamW] and rng seeds etc..
                # Saving the optimizer state is standard practice for long-running training jobs, despite the additional storage cost.
                # e.g. for evalutaing checkpoints more thoroughly through eleuther harness
                torch.save(checkpoint, checkpoint_path)
                
                
    # once in a while evaluate hellaswag
    # work badly with torch.compile()
    if step % 250 == 0 or last_step:
        num_correct_norm = 0
        num_total = 0
        for i, example in enumerate(iterate_examples("val")):
            # only process examples where i % ddp_world_size == ddp_rank
            # get all GPUs to collaborate on HellaSwag eval
            if i % ddp_world_size != ddp_rank:
                continue
            # render the example into tokens and labels
            _, tokens, mask, label = render_example(example)
            tokens = tokens.to(device)
            mask = mask.to(device)
            # get the logits
            with torch.no_grad():
                with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                    logits, loss = model(tokens)
                pred_norm = get_most_likely_row(tokens, mask, logits)
            num_total += 1
            num_correct_norm += int(pred_norm == label)
        # reduce the stats across all processes
        if ddp:
            num_total = torch.tensor(num_total, dtype=torch.long, device=device)
            num_correct_norm = torch.tensor(num_correct_norm, dtype=torch.long, device=device)
            dist.all_reduce(num_total, op=dist.ReduceOp.SUM)
            dist.all_reduce(num_correct_norm, op=dist.ReduceOp.SUM)
            num_total = num_total.item()
            num_correct_norm = num_correct_norm.item()
        acc_norm = num_correct_norm / num_total
        if master_process:
            print(f"HellaSwag accuracy: {num_correct_norm}/{num_total}={acc_norm:.4f}")
            with open(log_file, "a") as f:
                f.write(f"{step} hella {acc_norm:.4f}\n")


    # once in a while generate from the model (except noisy step 0)
    # disabled due to incompatiblity with torch.compile
    # if disable torch.compile, this code works
    # gpt-6.3 astra says: Training uses fixed input dimensions, whereas autoregressive generation continually changes the sequence length. 
    # Changing shapes can trigger recompilation, introducing significant overhead. PyTorch supports dynamic shapes, although recompilation can still occur.
    # one possible fix is to generate without torch.compile
    if (step > 0 and step % 250 == 0) or last_step:
        model.eval()
        num_return_sequences = 4
        max_length = 30
        tokens = enc.encode("Hello, I'm a language model,") #list of integers
        tokens = torch.tensor(tokens, dtype = torch.long) #(T,) , wrapped as torch tensor, T = 4
        tokens = tokens.unsqueeze(0).repeat(num_return_sequences,1) #(B,T)# 5 identical copies in a batch
        xgen = tokens.to(device) # input idx to be forward
        

        # set up sampling rng independent from the one used for training to avoid mixing
        sample_rng = torch.Generator(device=device_type) 
        sample_rng.manual_seed(42 + ddp_rank)
        # generate!
        while xgen.size(1) < max_length:
            # forward to through model to get logits
            with torch.no_grad(): # context manager, telling we will not call .backward()
                # since GPT inherit from nn.Module, 
                # and model.__call__(x) invokes model.forward(x).
                with torch.autocast(device_type = device_type, dtype = torch.bfloat16): 
                    logits, _ = model(xgen) # (B,T,V)
                # "The"      → prediction after "The"
                # "cat"      → prediction after "The cat"
                # "sat"      → prediction after "The cat sat"
                # only the last predicetion is relavent
                # very inefficient way of sampling
                next_logits = logits[:,-1,:] # (B,V)
                probs = F.softmax(next_logits,dim = 1) # (B,V)
                topk_probs, topk_indices = torch.topk(probs, 50, dim = 1) # (B,V_topk) avoid sampling rare tokens by clipping 
                ix = torch.multinomial(topk_probs, num_samples=1,generator=sample_rng) # (B,1), auto normalization
                # Without an explicit generator argument, torch.multinomial() automatically uses the global RNG seed 1337 used for training.
                # send back to actual token indices
                next_token = torch.gather(topk_indices, dim = 1, index = ix)  # (B,1)
                xgen = torch.cat((xgen,next_token), dim = 1) # (B,T+1)
                
        # print the generation result
        for i in range(num_return_sequences):
            tokens = xgen[i, :max_length].tolist()
            decoded = enc.decode(tokens)
            #print(">", decoded)
            print(f"rank {ddp_rank} sample {i}: {decoded}")
        
    
    
    # train for each step (do one step of the optimization)
    model.train()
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
            
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.0) # global norm clipping, return the originial norm to be visualized. If it is climbing or get a spike, stability issues occur
    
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
        with open(log_file, "a") as f:
            f.write(f"{step} train {loss_accum.item():.6f}\n")
if ddp:
    destroy_process_group()
    
    