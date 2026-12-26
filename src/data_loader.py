import tiktoken
import torch
import numpy as np
import os

ddp = int(os.environ.get('RANK',-1)) != -1
if ddp:
    ddp_rank = int(os.environ['RANK'])
    master_process = (ddp_rank == 0)
else:
    master_process = True


def load_tokens(filename):
    # shards consist of np arrays, convert to pytorch arrays
    npt = np.load(filename) # uint16 2**16-1 = 65535 > 50256 # NumPy tokens
    npt = npt.astype(np.int32) # intermediate type for compatibility.
    ptt = torch.tensor(npt, dtype=torch.long) # PyTorch tokens
    return ptt


#9: data loader, class on cpu
class DataLoaderLite:
    def __init__(self, file, B, T, process_rank, num_processes, split):
        self.file = file 
        self.B = B
        self.T = T 
        self.process_rank = process_rank
        self.num_processes = num_processes
        assert split in {'train','val'}
        
        # get the shard filenames
        data_root = "edu_fineweb10B"
        shards = os.listdir(data_root)
        shards = [s for s in shards if split in s]
        shards = sorted(shards)
        shards = [os.path.join(data_root, s) for s in shards]
        self.shards = shards # record the shard filenames
        assert len(shards) > 0, f"no shards found for split {split}"
        if master_process:
            print(f"found {len(shards)} shards for split {split}")
        self.reset()

    def reset(self):
        # state, init at shard zero
        self.current_shard = 0
        self.tokens = load_tokens(self.shards[self.current_shard]) # len = 100MT
        self.current_position = self.B * self.T * self.process_rank

        """
        # at init load tokens from disk and store into memory
        # loading shakespeare 
        with open(self.file, 'r') as f:
            text = f.read()
            #text = text[:1000]
        enc = tiktoken.get_encoding('gpt2')
        tokens = enc.encode(text)
        self.tokens = torch.tensor(tokens) # on cpu to save gpu memory
        print(f"loaded {len(self.tokens)} tokens")
        print(f"1 epoch = {len(self.tokens) // (B*T)} batches")
        
        # state 
        self.current_position = self.B * self.T * self.process_rank
        """
        

    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.current_position : self.current_position + B*T + 1]
        x = buf[:B*T].view(B, T)
        y = buf[1:B*T+1].view(B, T)
        # advance to next batch
        self.current_position += B*T*self.num_processes
        # reset if next batch out of bound
        if self.current_position + (B*T*self.num_processes + 1) > len(self.tokens):
            # if finish one shard, advance to next shard or turn back to shard 0
            self.current_shard = (self.current_shard + 1) % len(self.shards)
            self.tokens = load_tokens(self.shards[self.current_shard])
            # boundary effect manifests if total_batch_size is too large
            self.current_position = self.B * self.T * self.process_rank
        return x, y
        
           