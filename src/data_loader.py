import tiktoken
import torch

#9: data loader, class on cpu
class DataLoaderLite:
    def __init__(self, file, B, T, process_rank, num_processes):
        self.file = file 
        self.B = B
        self.T = T 
        self.process_rank = process_rank
        self.num_processes = num_processes

        # at init load tokens from disk and store into memory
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
        

    def next_batch(self):
        B, T = self.B, self.T
        buf = self.tokens[self.current_position : self.current_position + B*T + 1]
        x = buf[:B*T].view(B, T)
        y = buf[1:B*T+1].view(B, T)
        # advance to next batch
        self.current_position += B*T*self.num_processes
        # reset if next batch out of bound
        if self.current_position + (B*T*self.num_processes + 1) > len(self.tokens):
            # finish one epoch, turn back
            # boundary effect manifests if total_batch_size is too large
            self.current_position = self.B * self.T * self.process_rank
        return x, y
        
           